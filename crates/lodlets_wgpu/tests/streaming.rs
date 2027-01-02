//! Draws the example's tree while its voxels are still loading.
//! These tests require a GPU. Run them with `--ignored`.
#[allow(dead_code)]
#[path = "../examples/lodlets_renderer/app.rs"]
mod app;
#[allow(dead_code)]
#[path = "native/file.rs"]
mod file;
#[path = "native/mod.rs"]
mod native;
#[path = "../examples/lodlets_renderer/screen.rs"]
mod screen;
#[allow(dead_code)]
#[path = "../examples/lodlets_renderer/tree.rs"]
mod tree;

use app::{App, Scene, programs, settings};
use file::{File, Mode};
use glam::{
    DVec3, Mat4, UVec2, Vec3, camera::rh::proj::directx::perspective_infinite_reverse,
    dcamera::rh::view::look_at_mat4,
};
use lodlets::{ModelFile, ViewQuality};
use lodlets_wgpu::{
    ModelBaker,
    draw::{
        Camera, Combine, FrameSettings, HandoffMode, JoinedCopy, Residency, Source, StreamStats,
        Totals, VoxelProgram,
    },
};
use native::{open, read};
use std::{
    cell::Cell,
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};
use wgpu as w;

const SIZE: UVec2 = UVec2::new(1024, 576);
/// Distances at which the leaves are triangles, partly voxels, and voxels.
const NEAR: f64 = 4.;
const BETWEEN: f64 = 16.;
const FAR: f64 = 24.;
/// Frames after which voxels that nobody wants are certainly gone.
const FORGOTTEN: usize = 150;

/// Draws no voxels.
const NOTHING: &str = "
struct Output { @location(0) color: vec4f, @location(1) normal: vec4f, @location(2) motion: vec2f }
@vertex fn vertex() -> @builtin(position) vec4f { return vec4f(0., 0., 0., 1.); }
@fragment fn camera() -> Output { return Output(vec4f(), vec4f(), vec2f()); }
@fragment fn shadow() {}
";

/// The tree in a `.lodlets` file.
fn saved(device: &w::Device, queue: &w::Queue) -> Vec<u8> {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    let bytes = BYTES.get_or_init(|| save(device, queue, None));
    bytes.clone()
}

/// Bakes the tree with up to `twigs` twigs in each part.
fn save(device: &w::Device, queue: &w::Queue, twigs: Option<u32>) -> Vec<u8> {
    let Source::Gpu(model) = tree::bake_split((device, queue), twigs).unwrap() else {
        panic!("the bake should stay on the GPU");
    };
    let baker = ModelBaker::new(device, queue).unwrap();
    // These tests count voxel reads and compare the triangles while those reads are
    // blocked. Hold geometry fixed. Mixed streaming is covered separately below.
    let mut bytes = vec![];
    baker
        .read(&model, [9; 16])
        .unwrap()
        .write_with_page_bytes(&mut bytes, usize::MAX)
        .unwrap();
    bytes
}

struct Bed {
    device: w::Device,
    queue: w::Queue,
    app: App,
    distance: f64,
    mode: HandoffMode,
    trees: Vec<Mat4>,
    shadow_reach: f32,
    store_shadows: bool,
    /// Distance from the tree for the optional second camera, which looks from behind.
    second: Option<f64>,
}

/// Colour, surface normals, lit image and shadow depth for one camera, in that order.
type Picture = [Vec<[u8; 4]>; 4];

impl Bed {
    /// Opens the tree and doesn't draw it yet. `voxels` is false to leave out the voxels
    /// without changing anything else.
    fn new(voxels: bool) -> (Self, Arc<File>) {
        let (device, queue) = open();
        let bytes = saved(&device, &queue);
        Self::with((device, queue), bytes, voxels)
    }

    fn with(
        (device, queue): (w::Device, w::Queue),
        bytes: Vec<u8>,
        voxels: bool,
    ) -> (Self, Arc<File>) {
        let file = File::new(bytes);
        let source = ModelFile::open(file.clone());
        let source = Source::File(pollster::block_on(source).unwrap());
        let mut shaders = programs(&device).unwrap();
        for program in [&shaders.programs.meshlets, &shaders.programs.far] {
            let source_code = &program.source;
            let module = naga::front::wgsl::parse_str(source_code)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source_code)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source_code)));
        }
        if !voxels {
            shaders.programs.voxels = VoxelProgram {
                source: NOTHING.into(),
                vertex: "vertex",
                early_depth: None,
                clipped: "camera",
                camera: "camera",
                shadow: "shadow",
                resources: None,
            };
        }
        let own = Self {
            app: App::new((&device, &queue), shaders, &source, SIZE).unwrap(),
            device,
            queue,
            distance: NEAR,
            mode: HandoffMode::Auto,
            trees: vec![Mat4::IDENTITY],
            shadow_reach: 5.5,
            store_shadows: false,
            second: None,
        };
        own.app
            .loader
            .set_residency(&own.app.model, Residency::Stream);
        (own, file)
    }

    /// Draws both cameras and returns their images in camera order. Requires two reports with no
    /// missed meshlets.
    fn pictures(&mut self) -> [Picture; 2] {
        let pictures = [0, 1].map(|camera| {
            self.draw(camera);
            self.picture()
        });
        assert_eq!(self.app.reports.len(), 2);
        for report in &self.app.reports {
            assert_eq!(report.meshlets.missed, 0);
        }
        pictures
    }

    fn picture(&self) -> Picture {
        let screen = &self.app.screen;
        let [color, normal, _] = &screen.colors;
        let textures = [color, normal, &screen.image, &screen.shadow];
        textures.map(|texture| read(&self.device, &self.queue, texture))
    }

    /// Draws all cameras for one frame and returns the first camera's totals.
    fn frame(&mut self) -> Totals {
        self.draw(0);
        if self.second.is_some() {
            self.draw(1);
        }
        *self.app.reports.first().expect("a report")
    }

    /// Draws one camera. Call with index 0 first, then 1 if the second camera is enabled.
    fn draw(&mut self, camera: u64) {
        let (distance, direction) = if camera == 0 {
            (self.distance, DVec3::new(0.3, 0.2, 0.9))
        } else {
            let distance = self.second.expect("there is a second camera");
            (distance, DVec3::new(-0.7, 0.4, -0.6))
        };
        self.app.cameras = 1 + u64::from(self.second.is_some());
        self.app.camera = camera;
        let from = distance * direction.normalize();
        let target = DVec3::new(0., 2.6, 0.);
        let eye = target + from;
        let shape = SIZE.x as f32 / SIZE.y as f32;
        let lens = perspective_infinite_reverse(0.8, shape, 0.1);
        let scene = Scene {
            camera: Camera::new(look_at_mat4(eye, target, DVec3::Y), lens, SIZE),
            sun: Vec3::new(0.5, 0.7, 0.35).normalize(),
            shadow_reach: self.shadow_reach,
            shadow_center: DVec3::ZERO,
            trees: &self.trees,
            sway: 0.,
            wind: 0.,
            time: 0.,
            mode: self.mode,
            settings: FrameSettings {
                store_shadows: self.store_shadows,
                ..settings(ViewQuality::MAX)
            },
            far: None,
            combine: None,
        };
        self.app.draw(&scene).unwrap();
    }

    /// Draws until everything that is wanted has been loaded.
    fn settle(&mut self) -> StreamStats {
        // The first two frames make sure that the wishes belong to the current distance.
        self.frame();
        self.frame();
        let end = Instant::now() + Duration::from_secs(20);
        loop {
            self.frame();
            let stats = self.app.streamed;
            let loaded = stats.jobs == 0 && stats.coarse_parts == 0 && stats.pending == 0;
            if loaded && stats.temporary_bytes == 0 {
                return stats;
            }
            assert!(Instant::now() < end, "timed out: {stats:?}");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// The colours and normals of the frame. The normals say which pixels show a leaf.
    fn image(&self) -> [Vec<[u8; 4]>; 2] {
        [0, 1].map(|i| read(&self.device, &self.queue, &self.app.screen.colors[i]))
    }
}

/// How many pixels show a leaf. Only leaves let light through.
fn leaves(image: &[Vec<[u8; 4]>; 2]) -> usize {
    image[1].iter().filter(|p| p[3] > 0).count()
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn loading_does_not_move_the_switch_to_voxels() {
    let (mut bed, file) = Bed::new(false);
    file.set(Mode::Hold);
    // Only the triangles' share is visible, so it must not depend on which voxels are loaded.
    let distances = [12., BETWEEN, 20.];
    let shoot = |bed: &mut Bed| {
        distances.map(|distance| {
            bed.distance = distance;
            bed.frame();
            bed.image()
        })
    };
    let held = shoot(&mut bed);
    assert_eq!(bed.app.streamed.loaded, 0);
    file.set(Mode::Open);
    bed.settle();
    assert!(bed.app.streamed.loaded > 0);
    assert!(shoot(&mut bed) == held);

    // The triangles really do lose pixels here.
    let shown = held.each_ref().map(leaves);
    bed.mode = HandoffMode::Mesh;
    let all = shoot(&mut bed).each_ref().map(leaves);
    eprintln!("{shown:?} of {all:?} pixels");
    assert!(0 < shown[1] && 4 * shown[1] < 3 * all[1]);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn there_are_no_holes_while_voxels_load() {
    let distances = || (0..=30).map(|i| NEAR + f64::from(i) * (FAR - NEAR) / 30.);
    let (mut bed, _) = Bed::new(true);
    let covers = |bed: &mut Bed, settle: bool| {
        let covers = distances().map(|distance| {
            bed.distance = distance;
            if settle {
                bed.settle();
            }
            bed.frame();
            leaves(&bed.image())
        });
        covers.collect::<Vec<_>>()
    };
    let loaded = covers(&mut bed, true);
    let last = bed.image();

    // Move away while no voxels arrive, and back once they do.
    let (mut bed, file) = Bed::new(true);
    file.set(Mode::Hold);
    let held = covers(&mut bed, false);
    let least = held.iter().zip(&loaded).map(|(a, b)| *a as f64 / *b as f64);
    let least = least.fold(f64::INFINITY, f64::min);
    eprintln!("coarse voxels cover at least {least} of the pixels");
    assert!(least > 0.9);
    assert_eq!(bed.app.streamed.loaded, 0);
    assert!(bed.image() != last);
    file.set(Mode::Open);
    bed.settle();
    assert!(bed.image() == last);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn voxels_are_ready_before_they_are_needed() {
    let (mut bed, file) = Bed::new(true);
    let reads = file.reads();
    // Close up, none are needed for a while.
    assert_eq!(bed.settle().loaded, 0);
    assert_eq!(file.reads(), reads);

    // Move away until the tree wants some.
    let step = |bed: &mut Bed| {
        bed.distance *= 1.02;
        assert_eq!(bed.frame().voxels[0], 0, "voxels are drawn too early");
    };
    while bed.app.streamed.jobs == 0 {
        step(&mut bed);
    }
    let first = bed.distance;
    let stats = bed.settle();
    assert!(stats.loaded > 0);

    // They stay the right ones until the leaves start to turn into them.
    while bed.frame().voxels[0] == 0 {
        assert!(bed.distance < BETWEEN);
        bed.distance *= 1.02;
    }
    eprintln!("wanted from {first}, drawn from {}", bed.distance);
    assert!(bed.distance > 1.3 * first);
    for _ in 0..3 {
        bed.frame();
        assert_eq!(bed.app.streamed.coarse_parts, 0);
    }
}

/// The requested detail should be ready before either switch between merged and separate voxels.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn merged_voxels_are_ready_before_they_are_needed() {
    let (device, queue) = open();
    let bytes = save(&device, &queue, Some(16));
    let (mut bed, file) = Bed::with((device, queue), bytes, true);
    let mut changes = [0; 2];
    // Move away until the entire tree uses voxels, then return.
    for (direction, (from, to)) in [(14f64, 24f64), (24., 14.)].into_iter().enumerate() {
        bed.distance = from;
        bed.settle();
        let mut last = bed.frame().voxels[0];
        for i in 1..=40 {
            bed.settle();
            file.set(Mode::Hold);
            bed.distance = from * (to / from).powf(f64::from(i) / 40.);
            bed.frame();
            let drawn = bed.frame().voxels[0];
            if (last == 1) != (drawn == 1) {
                changes[direction] += 1;
                for _ in 0..3 {
                    bed.frame();
                    let coarse = bed.app.streamed.coarse_parts;
                    assert_eq!(coarse, 0, "at a distance of {}", bed.distance);
                }
            }
            last = drawn;
            file.set(Mode::Open);
        }
    }
    assert_eq!(changes, [1, 1]);
}

/// A camera jump shouldn't replace detailed pieces with blurry merged voxels.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn merged_voxels_wait_until_they_are_fine_enough() {
    let (device, queue) = open();
    let bytes = save(&device, &queue, Some(16));
    let (mut bed, file) = Bed::with((device, queue), bytes, true);
    // Load fine voxels for the individual pieces first.
    bed.distance = 11.;
    assert!(bed.settle().loaded > 0);

    for crowd in [false, true] {
        if crowd {
            bed.trees = vec![Mat4::IDENTITY; 9];
        }
        let trees = bed.trees.len() as u64;
        // Pause loading. The renderer should keep drawing the individual pieces.
        file.set(Mode::Hold);
        bed.distance = FAR;
        for _ in 0..5 {
            bed.frame();
            assert!(bed.frame().voxels[0] > trees);
        }
        assert_eq!(bed.app.counts.crowds > 0, crowd);
        // At this distance even the coarsest merged voxels are fine enough.
        bed.distance = 2000.;
        bed.frame();
        assert_eq!(bed.frame().voxels[0], trees);
        bed.distance = FAR;
        bed.frame();
        assert!(bed.frame().voxels[0] > trees);
        if !crowd {
            continue;
        }

        // Resume loading so the merged part can take over.
        file.set(Mode::Open);
        bed.settle();
        assert_eq!(bed.frame().voxels[0], trees);
    }
}

/// Nothing draws the voxels of a stored shadow map. They must count as wanted anyway, or they are
/// dropped, and then the shadows change and have to be drawn again.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn stored_shadows_keep_their_voxels() {
    let (mut bed, file) = Bed::new(true);
    // From here, only the shadows need finer voxels.
    const WIDE: f32 = 2000.;
    bed.distance = 300.;
    bed.mode = HandoffMode::Voxels;
    bed.shadow_reach = WIDE;
    let camera_only = bed.settle().loaded;
    bed.trees = (0..100)
        .map(|i| {
            let place = Vec3::new((i % 10) as f32 - 4.5, 0., (i / 10) as f32 - 4.5);
            Mat4::from_translation(6. * place)
        })
        .collect();
    (bed.shadow_reach, bed.store_shadows) = (40., true);
    let stats = bed.settle();
    assert!(stats.loaded > camera_only);
    for _ in 0..3 {
        bed.frame();
    }
    assert!(bed.app.stored && bed.app.counts.crowds > 0);

    // Voxels that nobody wants stay for a while, so wait for longer than that.
    let reads = file.reads();
    for i in 0..FORGOTTEN {
        bed.frame();
        assert!(bed.app.stored, "the shadows are drawn again in frame {i}");
        assert_eq!(bed.app.streamed, stats, "frame {i}");
    }
    assert_eq!(file.reads(), reads);

    // Once the shadow map is coarse again, the same voxels do get dropped.
    bed.shadow_reach = WIDE;
    for _ in 0..FORGOTTEN {
        bed.frame();
    }
    assert!(bed.app.streamed.dropped > stats.dropped);
}

/// Loading finer voxels for the camera should redraw only shadow maps that need the extra detail.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn stored_shadows_ignore_voxels_that_they_dont_need() {
    for (reach, redrawn) in [(2000., false), (40., true)] {
        let (mut bed, file) = Bed::new(true);
        // Start far enough away for the camera to use the coarsest voxels.
        (bed.distance, bed.mode) = (300., HandoffMode::Voxels);
        (bed.shadow_reach, bed.store_shadows) = (reach, true);
        file.set(Mode::Hold);
        for _ in 0..5 {
            bed.frame();
        }
        assert!(bed.app.stored && bed.app.streamed.loaded == 0);

        // Count shadow redraws while finer voxels load.
        bed.distance = FAR;
        file.set(Mode::Open);
        let end = Instant::now() + Duration::from_secs(20);
        let (mut count, mut still) = (0, 0);
        while still < 10 {
            bed.frame();
            count += u32::from(!bed.app.stored);
            let stats = bed.app.streamed;
            let done = stats.jobs == 0 && stats.coarse_parts == 0;
            still = if done { still + 1 } else { 0 };
            assert!(Instant::now() < end, "timed out: {stats:?}");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(bed.app.streamed.loaded > 0);
        assert_eq!(count > 0, redrawn, "{count} times for {reach}");
    }
}

/// The camera draws the tree as triangles and the coarse map uses merged voxels. Neither view needs
/// to load voxels for individual pieces.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn coarse_shadow_maps_load_no_pieces() {
    let (device, queue) = open();
    let bytes = save(&device, &queue, Some(16));
    let (mut bed, _) = Bed::with((device, queue), bytes, true);
    bed.shadow_reach = 100.;
    for (trees, crowds) in [(1, 0), (9, 1)] {
        bed.trees = vec![Mat4::IDENTITY; trees];
        let stats = bed.settle();
        let totals = bed.frame();
        assert_eq!(bed.app.counts.crowds, crowds);
        assert_eq!(totals.voxels, [0, trees as u64]);
        assert!(totals.meshlets.drawn[0] > totals.meshlets.drawn[1]);
        // Of the tree's five detail levels, the coarsest always stays loaded.
        assert!((1..=4).contains(&stats.loaded), "{stats:?}");
    }
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn plain_voxels_can_be_drawn_alone() {
    let (device, queue) = open();
    let file = ModelFile::from_bytes(&saved(&device, &queue)).unwrap();
    let index = file.voxels().iter().position(Option::is_some).unwrap();
    let voxels = file.voxels()[index].as_ref().unwrap();
    let palette = &file.layout().parts[index].palette;
    let model = ModelFile::from_voxels_with_palette(voxels.clone(), palette.clone()).unwrap();
    assert_eq!(model.layout().parts[0].palette[0].diffuse_transmission, 0.6);
    let bytes = model.to_bytes().unwrap();
    let start = Instant::now();
    let (mut bed, _) = Bed::with((device, queue), bytes, true);
    let startup = start.elapsed();
    let stats = bed.settle();
    assert_eq!(stats.loaded, voxels.levels().len() as u64 - 1);
    let totals = bed.frame();
    assert_eq!((totals.voxels[0], totals.meshlets.drawn), (1, [0, 0]));

    // The voxels are counted at one of the saved sizes, and there are fewer from farther away.
    let sizes: Vec<_> = voxels
        .levels()
        .iter()
        .map(|own| own.entry.occupied)
        .collect();
    let near = totals.cells;
    assert!(sizes.contains(&(near as u32)), "{near} of {sizes:?}");
    bed.distance *= 8.;
    bed.settle();
    let far = bed.frame().cells;
    assert!(
        sizes.contains(&(far as u32)) && far < near,
        "{far} of {sizes:?}"
    );
    bed.distance /= 8.;
    bed.settle();
    report_costs(&bed, startup, &totals);
    assert!(leaves(&bed.image()) > 10_000);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn plain_meshlets_can_be_drawn_alone() {
    let (device, queue) = open();
    let Source::Gpu(model) = tree::bake_with(
        (&device, &queue),
        &tree::CONFIG.replace("[meshlets, voxlets]", "[meshlets]"),
    )
    .unwrap() else {
        unreachable!()
    };
    let baker = ModelBaker::new(&device, &queue).unwrap();
    let bytes = baker.read(&model, [0; 16]).unwrap().to_bytes().unwrap();
    let start = Instant::now();
    let (mut bed, _) = Bed::with((device, queue), bytes, true);
    let startup = start.elapsed();
    let totals = bed.frame();
    assert!(totals.meshlets.drawn[0] > 0);
    assert_eq!(totals.voxels, [0, 0]);
    assert_eq!(bed.app.counts.passes, 0);
    report_costs(&bed, startup, &totals);
    assert!(leaves(&bed.image()) > 10_000);
}

/// Report measured costs with --nocapture. Exclude baking the fixture and opening the adapter.
fn report_costs(bed: &Bed, startup: Duration, totals: &Totals) {
    let app = &bed.app;
    assert_eq!(totals.meshlets.missed, 0);
    println!(
        "setup {startup:?}, {} list bytes, {} resident bytes, {} bytes uploaded in the final frame",
        app.renderer.list_bytes(),
        app.loader.resident_bytes(),
        app.counts.uploaded,
    );
}

/// A cutout with only triangle LODs exercises texture requests without voxel traffic.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn texture_levels_stream_and_return_to_the_resident_tail() {
    use lodlets::{ModelConfig, ModelPlan, TextureFormat, cpu::CpuBaker};
    let (device, queue) = open();
    let mut tree = tree::tree();
    // Each tiny card needs just a few texels. Magnify a patch so the top
    // levels are actually sampled at this camera distance.
    for mesh in tree.meshes.iter_mut().filter(|mesh| mesh.material == 1) {
        for v in &mut mesh.vertices {
            v.uv = (v.uv - 0.5) * 0.05 + 0.5;
        }
    }
    let leaf = &mut tree.images[0];
    let texel = |x: usize, y: usize| {
        let at = 4 * ((y / 8) * 64 + x / 8);
        let mut rgba: [u8; 4] = leaf.rgba[at..at + 4].try_into().unwrap();
        rgba[0] = if ((x / 3) ^ (y / 3)) & 1 == 0 {
            240
        } else {
            30
        };
        rgba
    };
    let pixels: Vec<u8> = (0..512 * 512)
        .flat_map(|i| texel(i % 512, i / 512))
        .collect();
    leaf.width = 512;
    leaf.height = 512;
    leaf.rgba = pixels;
    let config =
        ModelConfig::from_yaml("parts: { Wood: { lod: [meshlets] }, Leaf: { lod: [meshlets] } }")
            .unwrap();
    let plan = ModelPlan::new(&tree.scene, &config).unwrap();
    let baked = CpuBaker::default()
        .bake(&tree, &plan, &config, [9; 16])
        .unwrap();
    let texture = baked.images()[0].as_ref().unwrap();
    assert_eq!(texture.info().format, TextureFormat::Bc7);
    // A single inline geometry page isolates the texture read counts.
    let mut bytes = vec![];
    baked.write_with_page_bytes(&mut bytes, usize::MAX).unwrap();
    if !device
        .features()
        .contains(w::Features::TEXTURE_COMPRESSION_BC)
    {
        let error = ModelBaker::new(&device, &queue)
            .unwrap()
            .upload(&baked)
            .err()
            .unwrap();
        assert!(error.to_string().contains("TEXTURE_COMPRESSION_BC"));
        return;
    }
    let baker = ModelBaker::new(&device, &queue).unwrap();
    let uploaded = baker.upload(&baked).unwrap().finish().unwrap();
    let again = baker.read(&uploaded, [9; 16]).unwrap();
    assert_eq!(baked.images(), again.images());
    let saved = baker.read_for_storage(&uploaded, [9; 16]).unwrap();
    assert_eq!(baked.images(), saved.images());
    let (mut bed, file) = Bed::with((device, queue), bytes, true);
    let fixed = bed.app.loader.resident_bytes();
    let triangles = baked
        .lods()
        .iter()
        .zip(&baked.layout().lods)
        .map(|(lod, shape)| {
            let vertices = &baked.vertices()[&shape.surface];
            let colors = if baked.colors().contains_key(&shape.surface) {
                vertices.len() + lod.grown.len()
            } else {
                0
            };
            4 * (vertices.words().len() + colors + vertices.format().stride() * lod.grown.len())
                as u64
                + 4 * lod.lengths().iter().sum::<u64>()
                + 88 * lod.hierarchy.meshlets.len() as u64
                + 52 * lod.hierarchy.groups.len() as u64
        })
        .sum::<u64>();
    assert_eq!(fixed, triangles + texture.gpu_bytes(2));
    bed.app.streaming.paused = true;
    bed.frame();
    bed.frame();
    let coarse = bed.image();
    assert!(leaves(&coarse) > 10000);
    let initial = file.reads()[0];
    bed.app.streaming.paused = false;
    bed.app.streaming.jobs = 1;
    let full = bed.settle();
    assert_eq!(full.loaded, 2);
    assert_eq!(file.reads()[0], initial + 2);
    assert_eq!(full.triangle_bytes, triangles);
    assert_eq!(full.loaded_bytes + fixed - triangles, texture.gpu_bytes(0));
    assert_eq!(
        bed.app.loader.resident_bytes(),
        fixed + texture.gpu_bytes(0)
    );
    let detailed = bed.image();
    assert!(detailed != coarse);
    assert!(leaves(&detailed) > 10000);
    bed.app.streaming.memory_bytes = fixed;
    bed.frame();
    assert_eq!(bed.app.streamed.dropped, 2);
    assert_eq!(bed.app.loader.resident_bytes(), fixed);
    assert!(bed.image() == coarse);
    bed.app.streaming.memory_bytes = u64::MAX;
    assert_eq!(bed.settle().loaded, 4);
    assert!(bed.image() == detailed);
}

fn page_tree() -> ModelFile {
    use lodlets::{ModelConfig, ModelPlan, cpu::CpuBaker};
    let tree = tree::tree();
    let mut config =
        ModelConfig::from_yaml("parts: { Wood: { lod: [meshlets] }, Leaf: { lod: [meshlets] } }")
            .unwrap();
    config.meshlets.group_size = 4;
    config.meshlets.max_triangles = 32;
    config.meshlets.max_vertices = 32;
    let plan = ModelPlan::new(&tree.scene, &config).unwrap();
    CpuBaker::default()
        .bake(&tree, &plan, &config, [7; 16])
        .unwrap()
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn triangle_pages_have_a_fallback_and_share_one_allocation() {
    let file = page_tree();
    let (device, queue) = open();
    let bake = |target| {
        let mut bytes = vec![];
        file.write_with_page_bytes(&mut bytes, target).unwrap();
        Bed::with((device.clone(), queue.clone()), bytes, true)
    };
    let (mut reference, _) = bake(usize::MAX);
    reference.frame();
    let expected = reference.image();
    assert!(leaves(&expected) > 10000);
    let (mut bed, source) = bake(8192);
    bed.app.streaming.paused = true;
    bed.frame();
    let before = bed.frame();
    assert_eq!(before.meshlets.missed, 0);
    let coarse = bed.image();
    let fixed = bed.app.loader.resident_bytes();
    let start = bed.app.streamed;
    eprintln!("coarse {start:?} leaves {}", leaves(&coarse));
    assert!(start.pages_loaded > 0 && start.pages_missing > 0);
    assert_eq!(source.reads(), [2, 0]);
    assert!(leaves(&coarse) > 0 && coarse != expected);
    bed.app.streaming.paused = false;
    bed.app.streaming.jobs = 2;
    bed.app.streaming.upload_bytes = 16384;
    for _ in 0..6 {
        assert_eq!(bed.frame().meshlets.missed, 0);
        assert!(leaves(&bed.image()) > 0);
    }
    let detailed = bed.settle();
    assert_eq!(detailed.pages_missing, 0);
    assert!(detailed.pages_loaded > start.pages_loaded);
    assert!(
        bed.image() == expected,
        "on-demand and fully loaded images differ"
    );
    bed.app
        .loader
        .set_residency(&bed.app.model, Residency::Auto);
    bed.settle();
    let single = bed.app.loader.resident_bytes();
    assert!(bed.app.loader.fully_loaded(&bed.app.model));
    bed.trees
        .extend((1..4000).map(|i| Mat4::from_translation(Vec3::X * (100. + i as f32 * 4.))));
    bed.settle();
    assert_eq!(bed.app.loader.resident_bytes(), single);
    bed.trees.truncate(1);
    bed.app.streaming.memory_bytes = fixed;
    for i in 0..10 {
        bed.distance = if i % 2 == 0 { FAR } else { NEAR };
        assert_eq!(bed.frame().meshlets.missed, 0);
        assert_eq!(bed.app.loader.resident_bytes(), fixed);
        assert_eq!(bed.app.streamed.jobs, 0);
    }
    assert!(bed.image() == coarse);
    bed.app
        .loader
        .set_residency(&bed.app.model, Residency::Keep);
    bed.settle();
    assert!(bed.app.loader.fully_loaded(&bed.app.model));
    assert_eq!(bed.app.streamed.pending, 0);
    assert!(bed.image() == expected);
}

/// With loads paused, resizing over several frames must leave both cameras' images and shadow maps
/// unchanged.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn moving_triangle_pages_never_changes_the_image() {
    moving_pages_keep_all_pictures(false);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn moving_triangle_pages_never_changes_stored_shadows() {
    moving_pages_keep_all_pictures(true);
}

fn moving_pages_keep_all_pictures(store_shadows: bool) {
    let mut bytes = vec![];
    page_tree().write_with_page_bytes(&mut bytes, 8192).unwrap();
    let (mut bed, _) = Bed::with(open(), bytes, true);
    bed.mode = HandoffMode::Mesh;
    bed.store_shadows = store_shadows;
    let most = 16384;

    // Use a distant view and a coarse shadow map to reduce the number of requested pages.
    const AWAY: f64 = 120.;
    bed.second = Some(AWAY);
    bed.shadow_reach = 60.;

    // Save reference images after the near and far views have finished loading.
    let distances = [NEAR, AWAY];
    let settled = distances.map(|distance| {
        bed.distance = distance;
        bed.settle();
        for _ in 0..FORGOTTEN {
            bed.frame();
        }
        let pictures = bed.pictures();
        assert_eq!(bed.app.stored, store_shadows);
        pictures
    });
    assert!(settled[0][0] != settled[1][0]);
    assert!(settled[0][0] != settled[0][1]);

    // Let the buffer shrink so moving closer triggers growth.
    let mut frames = 0;
    while bed.app.streamed.buffers_shrunk == 0 {
        bed.frame();
        frames += 1;
        assert!(
            frames < 1000,
            "the buffer never shrinks: {:?}",
            bed.app.streamed
        );
    }

    // Pause new loads as the camera moves closer. The coarse image should stay identical
    // throughout the resize.
    let grown = bed.app.streamed.buffers_grown;
    bed.app.streaming.upload_bytes = most;
    bed.distance = NEAR;
    bed.app.streaming.paused = true;
    bed.frame();
    bed.frame();
    let coarse = bed.pictures();
    let mut last = bed.app.streamed;
    let mut frames = 0;
    while bed.app.streamed.buffers_grown == grown {
        let pictures = bed.pictures();
        let now = bed.app.streamed;
        assert!(now.moved_bytes - last.moved_bytes <= most);
        assert_eq!(now.loaded, last.loaded);
        assert!(pictures == coarse, "an image changed in frame {frames}");
        last = now;
        frames += 1;
        assert!(frames < 1000, "the buffer never grows: {now:?}");
    }
    bed.frame();
    assert!(bed.pictures() == coarse);
    assert!(frames > 2, "the buffer grew at once");

    // Alternate between near and far views while streaming resumes. The tree must remain
    // visible.
    bed.app.streaming.paused = false;
    for i in 0..60 {
        bed.distance = distances[i / 7 % 2];
        for [color, normal, ..] in bed.pictures() {
            assert!(leaves(&[color, normal]) > 0);
        }
        let now = bed.app.streamed;
        assert!(now.moved_bytes - last.moved_bytes <= most);
        last = now;
    }

    // After loading settles, compare both cameras and their shadows with the reference images.
    for (distance, expected) in distances.into_iter().zip(&settled) {
        bed.distance = distance;
        bed.settle();
        for _ in 0..FORGOTTEN {
            bed.frame();
        }
        assert!(bed.pictures() == *expected, "wrong image at {distance}");
    }
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn triangle_pages_survive_failed_and_cancelled_reads() {
    let mut bytes = vec![];
    page_tree().write_with_page_bytes(&mut bytes, 8192).unwrap();
    for mode in [Mode::Damage, Mode::Fail, Mode::Hold] {
        let (mut bed, file) = Bed::with(open(), bytes.clone(), true);
        file.set(mode);
        bed.app.streaming.load_all = true;
        let timeout = Instant::now() + Duration::from_secs(10);
        loop {
            assert_eq!(bed.frame().meshlets.missed, 0);
            let stats = bed.app.streamed;
            assert!(stats.pending > 0);
            if stats.failed + stats.damaged > 0 || (mode == Mode::Hold && file.reads()[1] > 0) {
                assert_eq!(stats.damaged > 0, mode == Mode::Damage);
                assert_eq!(stats.failed > 0, mode == Mode::Fail);
                break;
            }
            assert!(Instant::now() < timeout, "{mode:?} {stats:?}");
        }
        assert!(leaves(&bed.image()) > 0);
        if mode == Mode::Fail {
            file.set(Mode::Open);
            assert_eq!(bed.settle().pending, 0);
            assert!(bed.app.loader.fully_loaded(&bed.app.model));
        }
        drop(bed);
        while file.reads()[1] > 0 {
            assert!(Instant::now() < timeout, "uncancelled read");
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn both_geometry_and_voxels_can_arrive_under_the_same_budget() {
    let (device, queue) = open();
    let baked = ModelFile::from_bytes(&saved(&device, &queue)).unwrap();
    let mut bytes = vec![];
    baked.write_with_page_bytes(&mut bytes, 8192).unwrap();
    let (mut bed, source) = Bed::with((device.clone(), queue.clone()), bytes, true);
    let mut inline = vec![];
    baked
        .write_with_page_bytes(&mut inline, usize::MAX)
        .unwrap();
    let (mut reference, _) = Bed::with((device, queue), inline, true);
    source.set(Mode::Hold);
    bed.distance = BETWEEN;
    for _ in 0..4 {
        assert_eq!(bed.frame().meshlets.missed, 0);
    }
    assert!(bed.app.streamed.pages_missing > 0);
    assert!(bed.app.streamed.coarse_parts > bed.app.streamed.pages_missing);
    assert!(leaves(&bed.image()) > 0);
    source.set(Mode::Open);
    for distance in [BETWEEN, NEAR, FAR] {
        bed.distance = distance;
        reference.distance = distance;
        reference.settle();
        let stats = bed.settle();
        assert_eq!(stats.pages_missing, 0);
        let a = reference.image();
        let b = bed.image();
        assert!(a == b, "{distance}, {stats:?}");
    }
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn cached_shadows_retain_their_triangle_pages_until_replaced() {
    let mut bytes = Vec::new();
    page_tree().write_with_page_bytes(&mut bytes, 8192).unwrap();
    let (mut bed, file) = Bed::with(open(), bytes, true);
    bed.distance = 300.;
    bed.shadow_reach = 2000.;
    bed.store_shadows = true;
    let wide = bed.settle();
    file.set(Mode::Hold);
    bed.shadow_reach = 5.5;
    for _ in 0..6 {
        bed.frame();
    }
    assert!(bed.app.stored && bed.app.streamed.pages_missing > 0);
    file.set(Mode::Open);
    let end = Instant::now() + Duration::from_secs(20);
    let mut refreshed = false;
    loop {
        assert_eq!(bed.frame().meshlets.missed, 0);
        refreshed |= !bed.app.stored;
        let s = bed.app.streamed;
        if s.pages_missing == 0 && s.jobs == 0 && bed.app.stored && refreshed {
            break;
        }
        assert!(Instant::now() < end, "stuck loading shadows {s:?}");
    }
    let detailed = bed.app.streamed;
    assert!(detailed.pages_loaded > wide.pages_loaded);
    let reads = file.reads();
    for _ in 0..40 {
        bed.frame();
        assert!(bed.app.stored);
        assert_eq!(bed.app.streamed.pages_loaded, detailed.pages_loaded);
    }
    assert_eq!(file.reads(), reads);
    bed.shadow_reach = 2000.;
    for _ in 0..40 {
        bed.frame();
    }
    assert_eq!(bed.app.streamed.pages_loaded, wide.pages_loaded);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn camera_pages_do_not_redraw_shadows_using_only_roots() {
    let mut bytes = Vec::new();
    page_tree().write_with_page_bytes(&mut bytes, 8192).unwrap();
    let (mut bed, _) = Bed::with(open(), bytes, true);
    bed.shadow_reach = 2000.;
    bed.store_shadows = true;
    bed.app.streaming.paused = true;
    for _ in 0..8 {
        bed.frame();
    }
    assert!(bed.app.stored);
    assert!(bed.app.streamed.pages_missing > 0);
    bed.app.streaming.paused = false;
    let end = Instant::now() + Duration::from_secs(20);
    while bed.app.streamed.pages_missing > 0 {
        bed.frame();
        assert!(
            bed.app.stored,
            "reloaded a distant shadow for a camera page"
        );
        assert!(Instant::now() < end, "stuck waiting for geometry");
    }
    assert!(bed.app.streamed.loaded > 0);
}

/// Checks that an app can report errors in user-supplied shaders and keep running.
#[test]
#[ignore = "requires a GPU"]
fn models_report_shaders_that_do_not_compile() {
    use lodlets_wgpu::draw::{Formats, Loader, Programs};
    let (d, q) = open();
    let card = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../lodlets/tests/fixtures/card.lodlets"
    );
    let source = Source::File(ModelFile::read(card).unwrap());
    let start = |programs: Programs, tries: usize| {
        let formats = Formats {
            colors: screen::COLORS.to_vec(),
            depth: screen::DEPTH,
            words: [0; 2],
        };
        let loader = Loader::new(formats, programs, None);
        let errors = (0..tries).map(|_| {
            let error = loader.start(&source, (&d, &q)).err();
            error.map(|error| format!("{error:#}"))
        });
        let errors: Vec<_> = errors.collect();
        assert_eq!(loader.pipelines().is_some(), errors[0].is_none());
        errors
    };
    let good = programs(&d).unwrap().programs;
    assert_eq!(start(good.clone(), 1), [None]);

    // Test a syntax error and a return type mismatch.
    for broken in [
        "fn app_broken( {",
        "fn app_broken() -> vec3f { return 1u; }",
    ] {
        let [mut voxels, mut far] = [good.clone(), good.clone()];
        voxels.voxels.source = format!("{}\n{broken}", good.voxels.source).into();
        voxels.voxels.early_depth = None;
        far.far.source = format!("{}\n{broken}", good.far.source).into();
        for programs in [voxels, far] {
            // Each model that uses the faulty shader should report the error.
            for error in start(programs, 2) {
                let error = error.expect("the model loaded with a broken shader");
                assert!(error.contains("app_broken"), "{error}");
            }
        }
    }
}

/// A patch is all-or-nothing across builds, moves and an abrupt budget cut.
#[test]
#[ignore = "requires a GPU"]
fn world_chunks_keep_the_originals_until_ready() {
    use lodlets::{
        Object, ObjectId, StoredVoxels,
        voxels::{Density, Grid, Level, Voxels},
    };
    use lodlets_wgpu::draw::{ChunkSettings, ChunkView, Chunks, Formats, Loader, Look};
    let (d, q) = open();
    let loader = Loader::new(
        Formats {
            colors: screen::COLORS.to_vec(),
            depth: screen::DEPTH,
            words: [0; 2],
        },
        programs(&d).unwrap().programs,
        None,
    );
    let g = Grid {
        lower: Vec3::ZERO,
        edge: 0.1,
        dims: [4; 3].into(),
    };
    let cells = [0, 63].map(|i| {
        (
            i,
            [0x123456, 0x3c00, 0x3c000000, 0x3c000000, 40f32.to_bits(), 0],
        )
    });
    let v = Voxels::new(
        [0; 16],
        vec![Level::pack(g, Density::Uniform, cells).unwrap()],
    )
    .unwrap();
    let file = ModelFile::from_voxels(StoredVoxels::new(&v, false)).unwrap();
    let model = loader
        .start(&Source::File(file), (&d, &q))
        .unwrap()
        .advance()
        .unwrap()
        .unwrap();
    let looks = [Some(model)];
    let views = [ChunkView {
        clip_from_world: perspective_infinite_reverse(1.57, 2., 0.01),
        focal: 48.,
    }];
    let mut scene = lodlets::Scene::default();
    for n in 0..4 {
        let x = if n < 2 { 1. } else { 5. } + (n % 2) as f32 * 0.1;
        scene.insert(Object {
            id: ObjectId(n),
            world: Mat4::from_translation(Vec3::new(x, 1., -15.)),
            look: Some(0),
            shadows: true,
            seed: n as u32,
            error_scale: 1.,
            voxel_scale: 1.,
            reach: 0.,
            strength: 0.,
            mode: HandoffMode::Voxels,
            custom: [0; 4],
        });
    }
    let mut chunks = Chunks::default();
    let mut stable = None;
    let mut tick = |scene: &mut lodlets::Scene, bytes| {
        d.poll(w::PollType::wait_indefinitely()).unwrap();
        scene.advance();
        let settings = ChunkSettings {
            levels: 1,
            edge: 0.25,
            span: 16,
            minimum: 2,
            bytes,
            ..Default::default()
        };
        let objects = (&*scene, &looks[..]);
        let stats = chunks.update((&d, &q), &loader, objects, &views, settings, None);
        let mut list = vec![None];
        let rendered = chunks.prepare(scene, &mut list);
        assert_eq!(stats.failed, 0);
        assert_eq!(rendered.len() + stats.members - stats.ready, scene.len());
        assert_eq!(list.iter().flatten().count(), stats.ready);
        if stats.ready > 0 {
            let kept = rendered.get(rendered.slot(ObjectId(2)).unwrap()).unwrap();
            let id = (kept.born, kept.object.look);
            assert_eq!(
                *stable.get_or_insert(id),
                id,
                "unchanged chunk lost its identity"
            );
        }
        assert!(stats.bytes <= bytes);
        stats
    };
    let room = 1 << 20;
    assert_eq!(tick(&mut scene, room).pending, 2);
    let built = tick(&mut scene, room);
    assert_eq!((built.ready, built.members, built.builds), (2, 4, 2));
    assert!(built.cells >= 4);
    assert_eq!(tick(&mut scene, room).builds, 2);
    scene.edit(ObjectId(0), |o| o.world.w_axis.x += 0.25);
    assert_eq!(tick(&mut scene, room).members, 2);
    assert_eq!(tick(&mut scene, room).pending, 1);
    assert_eq!(tick(&mut scene, room).builds, 3);
    scene.remove(ObjectId(0));
    assert_eq!(tick(&mut scene, room).members, 2);
    let dropped = tick(&mut scene, 1);
    assert_eq!((dropped.ready, dropped.pending, dropped.bytes), (0, 0, 0));

    // Supplying a combining function lets objects with nonzero custom values join chunks.
    for (n, own) in [(1, 7), (2, 3), (3, 5)] {
        scene.edit(ObjectId(n), |object| object.custom = [own, 0, 0, 1]);
    }
    assert_eq!(tick(&mut scene, room).candidates, 0);
    let calls = Cell::new(0);
    let sum = |copies: &[JoinedCopy]| {
        calls.set(calls.get() + 1);
        assert!(
            copies
                .iter()
                .all(|own| own.model == looks[0].as_ref().unwrap().id)
        );
        let all = copies.iter().map(|own| own.custom);
        all.fold([0; 4], |a, b| [0, 1, 2, 3].map(|i| a[i] + b[i]))
    };
    let mut chunks = Chunks::default();
    let mut tick = |scene: &mut lodlets::Scene, version| {
        d.poll(w::PollType::wait_indefinitely()).unwrap();
        scene.advance();
        let settings = ChunkSettings {
            levels: 1,
            edge: 0.25,
            span: 16,
            minimum: 2,
            bytes: room,
            ..Default::default()
        };
        let combine = Combine {
            function: &sum,
            version,
        };
        let objects = (&*scene, &looks[..]);
        let stats = chunks.update((&d, &q), &loader, objects, &views, settings, Some(combine));
        let rendered = chunks.prepare(scene, &mut vec![None]);
        let customs: Vec<_> = rendered.iter().map(|(_, own)| own.object.custom).collect();
        (stats.builds, customs, calls.take())
    };
    let alone: Vec<_> = [7, 3, 5].map(|own| [own, 0, 0, 1]).into();
    let sorted = |mut own: Vec<[u32; 4]>| {
        own.sort_unstable();
        own
    };
    // Allow several frames for the chunk to become visible.
    let mut seen = tick(&mut scene, 0);
    for _ in 0..16 {
        if seen.1.len() == 2 {
            break;
        }
        assert_eq!((sorted(seen.1), seen.2), (sorted(alone.clone()), 0));
        seen = tick(&mut scene, 0);
    }
    assert_eq!(
        (sorted(seen.1), seen.2),
        (vec![[7, 0, 0, 1], [8, 0, 0, 2]], 1)
    );
    assert_eq!(tick(&mut scene, 0).2, 0, "nothing changed");

    // Check that the chunk uses the new values in this frame without a rebuild.
    scene.edit(ObjectId(3), |object| object.custom[0] = 50);
    let (builds, customs, count) = tick(&mut scene, 0);
    assert_eq!((builds, count), (seen.0, 1));
    assert_eq!(sorted(customs), [[7, 0, 0, 1], [53, 0, 0, 2]]);
    assert_eq!(tick(&mut scene, 1).2, 1, "a new version runs it again");

    // Changing an object outside the chunk should leave the cached result intact.
    scene.edit(ObjectId(1), |object| object.custom[0] = 9);
    let (_, customs, count) = tick(&mut scene, 1);
    assert_eq!(count, 0, "another object changed");
    assert_eq!(sorted(customs), [[9, 0, 0, 1], [53, 0, 0, 2]]);

    // The chunk's look version must change when the source look's version changes
    // so the renderer knows when to redraw stored shadows.
    let version = |chunks: &Chunks, version| {
        let source = looks[0].clone().map(|model| Look {
            model,
            materials: vec![],
            version,
        });
        let mut all = vec![source];
        chunks.prepare(&scene, &mut all);
        let chunk = all.iter().skip(1).flatten().next();
        chunk.expect("the chunk is drawn").version
    };
    let old = version(&chunks, 1);
    assert_eq!(version(&chunks, 1), old);
    assert_ne!(version(&chunks, 2), old);
}
