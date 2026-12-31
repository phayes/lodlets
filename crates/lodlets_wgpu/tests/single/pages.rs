//! Checks that triangle data stays intact as pages leave gaps, move and change buffers. Run
//! these GPU tests with `--ignored`.
use super::{file::File, formats, program, programs};
use crate::{
    bake::GpuBaker,
    draw::{
        DrawModel, Loader, Residency, Source, StreamStats,
        pages::{self, Geometry, Work},
    },
    voxels::draw::Memory,
};
use glam::{Mat4, Vec3};
use lodlets::{
    Material, Mesh, ModelConfig, ModelFile, ModelPlan, Placement, SourceModel, Surface, Vertex,
    cpu::CpuBaker,
};
use std::sync::{Arc, OnceLock};
use wgpu as w;

/// Budget for page moves per update, in bytes. Each test page is about 8 KiB.
const MOST: u64 = 32 << 10;
/// Number of updates allowed for the buffer to finish shrinking after demand drops.
const LONG: usize = 400;

/// Builds a rippled square with enough triangles to span many pages.
fn baked() -> Vec<u8> {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    let bake = || {
        const SIDE: u32 = 96;
        let vertices = (0..=SIDE).flat_map(|z| {
            (0..=SIDE).map(move |x| {
                let [x, z] = [x, z].map(|n| n as f32 / SIDE as f32);
                let y = 0.05 * (31. * x).sin() * (23. * z).cos() + 0.02 * (97. * x * z).sin();
                Vertex {
                    normal: Vec3::Y,
                    ..Vertex::at(Vec3::new(x, y, z))
                }
            })
        });
        let faces = (0..SIDE * SIDE).flat_map(|i| {
            let a = i / SIDE * (SIDE + 1) + i % SIDE;
            let b = a + SIDE + 1;
            [[a, b, a + 1], [a + 1, b, b + 1]]
        });
        let mesh = Mesh {
            vertices: vertices.collect(),
            colors: vec![],
            faces: faces.collect(),
            material: 0,
        };
        let mut model = SourceModel::default();
        model.scene.materials = vec![Material {
            part_name: Some("Wood".into()),
            ..Default::default()
        }];
        model.scene.placements = vec![Placement {
            surface: 0,
            transform: Mat4::IDENTITY,
            color: None,
            node: 0,
            node_name: None,
            node_part: None,
        }];
        model.scene.surfaces = vec![Surface {
            name: None,
            part_name: None,
            mesh_part: None,
            material: 0,
            vertex_colors: false,
            triangles: mesh.faces.len() as u32,
            bounds: (Vec3::new(0., -0.1, 0.), Vec3::new(1., 0.1, 1.)),
        }];
        model.meshes = vec![mesh];
        let mut config = ModelConfig::from_yaml("parts: { Wood: { lod: [meshlets] } }").unwrap();
        config.meshlets.group_size = 4;
        config.meshlets.max_triangles = 32;
        config.meshlets.max_vertices = 32;
        let plan = ModelPlan::new(&model.scene, &config).unwrap();
        let baker = CpuBaker::default();
        let file = baker.bake(&model, &plan, &config, [3; 16]).unwrap();
        let mut bytes = vec![];
        file.write_with_page_bytes(&mut bytes, 8192).unwrap();
        bytes
    };
    BYTES.get_or_init(bake).clone()
}

struct Bed {
    device: w::Device,
    model: Arc<DrawModel>,
    _loader: Loader,
    contents: Vec<Vec<u32>>,
    stats: StreamStats,
    moving: Memory,
    held: Memory,
    /// Bytes needed for the directory and all loaded or requested pages, including pinned
    /// pages.
    expected: u64,
}

impl Bed {
    /// Set `most` to cap the size in bytes of a single storage buffer binding. Pass `None` to
    /// use the normal device limit.
    fn new(most: Option<u64>) -> Self {
        let options = w::InstanceDescriptor::new_without_display_handle_from_env();
        let instance = w::Instance::new(options);
        let adapter = w::util::initialize_adapter_from_env_or_default(&instance, None);
        let adapter = pollster::block_on(adapter).unwrap();
        let mut options = GpuBaker::device_options(&adapter, false);
        if let Some(most) = most {
            options.required_limits.max_storage_buffer_binding_size = most;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&options)).unwrap();

        let file = pollster::block_on(ModelFile::open(File::new(baked()))).unwrap();
        let contents = file.pages().iter();
        let contents = contents.map(|page| pollster::block_on(page.read()).unwrap().words);
        let contents = contents.collect();
        let loader = Loader::new(formats(), programs(program().unwrap()).unwrap(), None);
        let source = Source::File(file);
        let mut loading = loader
            .start_with(&source, (&device, &queue), Residency::Stream)
            .unwrap();
        let model = loop {
            if let Some(model) = loading.advance().unwrap() {
                break model;
            }
            device.poll(w::PollType::wait_indefinitely()).unwrap();
        };
        let own = Self {
            device,
            _loader: loader,
            contents,
            stats: StreamStats::default(),
            moving: Memory::default(),
            held: Memory::default(),
            expected: model.geometry.as_ref().unwrap().pinned,
            model,
        };
        own.check();
        own
    }

    fn geometry(&self) -> &Arc<Geometry> {
        self.model.geometry.as_ref().unwrap()
    }

    fn check(&self) {
        self.geometry().check(&self.contents);
    }

    /// Returns the indices of pages the streamer can evict.
    fn pages(&self) -> Vec<usize> {
        let pages = self.geometry().pages.iter().enumerate();
        pages.filter(|(_, p)| !p.pinned).map(|(i, _)| i).collect()
    }

    fn bytes(&self, page: usize) -> u64 {
        self.geometry().pages[page].gpu_bytes()
    }

    fn try_load(&self, page: usize) -> bool {
        let geometry = self.geometry();
        if !geometry.place(page) {
            return false;
        }
        let buffer = pages::read(&self.device, &geometry.pages[page]);
        let buffer = pollster::block_on(buffer).unwrap();
        buffer.unmap();
        geometry.load(page, buffer, self.held.reserve(self.bytes(page)));
        true
    }

    /// Queues a page that has yet to be counted in `expected`. Returns the number of updates
    /// spent waiting for space. Panics if the wait reaches 100 updates.
    fn load(&mut self, page: usize) -> usize {
        self.expected += self.bytes(page);
        let mut waited = 0;
        while !self.try_load(page) {
            self.flush();
            self.check();
            waited += 1;
            assert!(waited < 100, "page {page} never gets a place");
        }
        waited
    }

    /// Counts all missing pages in `expected` before loading any of them. Returns their
    /// indices.
    fn expect_all(&mut self) -> Vec<usize> {
        let loaded = self.geometry().loaded();
        let missing: Vec<_> = self.pages().into_iter().filter(|&p| !loaded[p]).collect();
        self.expected += missing.iter().map(|&page| self.bytes(page)).sum::<u64>();
        missing
    }

    fn evict(&mut self, page: usize) {
        self.expected -= self.bytes(page);
        self.geometry().evict(page);
    }

    /// Runs one update and returns the bytes moved. Panics if the work exceeds `MOST`.
    fn flush(&mut self) -> u64 {
        self.flush_with(MOST)
    }

    fn flush_with(&mut self, most: u64) -> u64 {
        let before = self.stats.moved_bytes;
        let mut work = Work {
            stats: &mut self.stats,
            moving: &self.moving,
            most,
            done: 0,
            peak: 0,
        };
        let geometry = self.model.geometry.as_ref().unwrap();
        geometry.flush(&mut work, self.expected);
        assert!(work.done <= most, "too much work in one update");
        let moved = self.stats.moved_bytes - before;
        assert!(moved <= most);
        self.device.poll(w::PollType::wait_indefinitely()).unwrap();
        moved
    }

    /// Waits for any resize to finish, then checks the page data and temporary memory count.
    fn finish(&mut self) {
        for _ in 0..LONG {
            self.flush();
            if self.geometry().growing().is_none() {
                self.flush();
                assert_eq!(
                    self.moving.bytes(),
                    0,
                    "a temporary buffer is still counted"
                );
                return self.check();
            }
        }
        panic!("the buffer never changed");
    }

    fn load_all(&mut self) {
        for page in self.pages() {
            self.load(page);
        }
        self.finish();
    }
}

/// At the device size limit, moving a few pages should create a gap large enough for a new
/// page.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn a_page_that_fits_no_gap_moves_only_a_few_others() {
    let total: u64 = {
        let bed = Bed::new(None);
        bed.pages().iter().map(|&page| bed.bytes(page)).sum()
    };
    let limit = (total / 2).next_multiple_of(256);
    let mut bed = Bed::new(Some(limit));
    let pages = bed.pages();
    let capacity = bed.geometry().capacity + bed.geometry().pinned;

    // Fill the streaming allowance, then remove every third page to create scattered gaps.
    let mut loaded = vec![];
    for &page in &pages {
        if bed.expected + bed.bytes(page) <= capacity {
            bed.load(page);
            loaded.push(page);
        }
    }
    bed.finish();
    let (dropped, _): (Vec<_>, Vec<_>) = loaded.iter().enumerate().partition(|(i, _)| i % 3 == 0);
    for (_, &page) in dropped {
        bed.evict(page);
    }
    bed.flush();
    bed.check();

    // Try pages in reverse order and measure how much data moves the first time a page needs a
    // larger gap.
    let mut moved = None;
    for &page in pages.iter().rev() {
        if bed.geometry().loaded()[page] || bed.expected + bed.bytes(page) > capacity {
            continue;
        }
        let before = bed.stats;
        bed.load(page);
        if bed.stats.buffers_packed > before.buffers_packed {
            moved.get_or_insert(bed.stats.moved_bytes - before.moved_bytes);
        }
        bed.flush();
        bed.check();
    }
    let moved = moved.expect("every page found a gap");
    eprintln!("moved {moved} of {} bytes", bed.expected);
    assert!(0 < moved && moved < bed.expected / 4);

    // Randomly evict and reload pages to check that each request finds space within the wait
    // limit.
    let mut state = 5u64;
    let mut random = |most: usize| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as usize % most
    };
    let mut longest = 0;
    for _ in 0..300 {
        let page = pages[random(pages.len())];
        if bed.geometry().loaded()[page] {
            bed.evict(page);
        } else if bed.expected + bed.bytes(page) <= capacity {
            longest = longest.max(bed.load(page));
        }
        bed.flush();
        bed.check();
    }
    eprintln!("waited for up to {longest} updates, {:?}", bed.stats);
    assert!(longest > 0);
}

/// Reloading pages that fit the gaps they left should require no moves or resizes.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn pages_that_fit_move_nothing() {
    let mut bed = Bed::new(None);
    bed.load_all();
    let before = bed.stats;
    assert!(before.buffers_grown > 0);
    let pages = bed.pages();
    for round in 0..3 {
        for &page in pages.iter().skip(round).step_by(3) {
            bed.evict(page);
        }
        assert_eq!(bed.flush(), 0);
        bed.check();
        for &page in pages.iter().skip(round).step_by(3) {
            assert_eq!(bed.load(page), 0);
        }
        assert_eq!(bed.flush(), 0);
        bed.check();
    }
    assert_eq!(bed.stats, before);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn a_buffer_shrinks_only_after_a_long_pause() {
    let mut bed = Bed::new(None);
    bed.load_all();
    let grown = bed.stats.buffers_grown;
    let pages = bed.pages();

    // Repeatedly drop below half capacity and restore the pages before shrinking should start.
    let drop = |bed: &mut Bed| {
        for (i, &page) in pages.iter().enumerate() {
            if i % 4 != 3 {
                bed.evict(page);
            }
        }
    };
    let restore = |bed: &mut Bed| {
        for page in &pages {
            if !bed.geometry().loaded()[*page] {
                bed.load(*page);
            }
        }
    };
    let moved = bed.stats.moved_bytes;
    for _ in 0..5 {
        drop(&mut bed);
        for _ in 0..60 {
            bed.flush();
        }
        restore(&mut bed);
        bed.flush();
        bed.check();
    }
    assert_eq!(bed.stats.moved_bytes, moved);
    assert_eq!(
        (bed.stats.buffers_grown, bed.stats.buffers_shrunk),
        (grown, 0)
    );

    // Keep demand low until the first copy into a smaller buffer begins.
    drop(&mut bed);
    let mut updates = 0;
    while bed.geometry().growing() != Some(false) {
        bed.flush();
        bed.check();
        updates += 1;
        assert!(updates < LONG, "the buffer never shrinks");
    }
    assert!(updates > 100);
    // Simulate turning back toward the model. Requesting every page should cancel the shrink.
    let missing = bed.expect_all();
    bed.flush();
    bed.check();
    assert_eq!(bed.geometry().growing(), None);
    let moved = bed.stats.moved_bytes;
    for page in missing {
        assert!(
            bed.try_load(page),
            "the buffer still has room for page {page}"
        );
        bed.flush();
        bed.check();
    }
    assert_eq!(bed.stats.moved_bytes, moved);
    assert_eq!(
        (bed.stats.buffers_grown, bed.stats.buffers_shrunk),
        (grown, 0)
    );

    // Leave demand low long enough for one resize to finish and release temporary memory.
    drop(&mut bed);
    for _ in 0..LONG {
        bed.flush();
        bed.check();
    }
    assert_eq!(
        (bed.stats.buffers_grown, bed.stats.buffers_shrunk),
        (grown, 1)
    );
    assert_eq!(bed.moving.bytes(), 0);
    // A single resize should make room for all requested pages.
    let missing = bed.expect_all();
    bed.finish();
    for page in missing {
        assert!(bed.try_load(page), "page {page} has no room");
    }
    bed.flush();
    bed.check();
    assert_eq!(bed.stats.buffers_grown, grown + 1);
}

/// Loading and evicting pages during a resize must preserve their contents and offsets.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn pages_can_change_while_the_buffer_grows() {
    let mut bed = Bed::new(None);
    let pages = bed.pages();
    let (early, late) = pages.split_at(pages.len() / 3);
    for &page in early {
        bed.load(page);
    }
    bed.finish();

    // Request the remaining pages so growth starts before the first new upload.
    let grown = bed.stats.buffers_grown;
    let ahead: u64 = late.iter().map(|&page| bed.bytes(page)).sum();
    bed.expected += ahead;
    bed.flush();
    bed.check();
    assert_eq!(bed.geometry().growing(), Some(true));
    assert!(bed.moving.bytes() > bed.expected);

    // A zero budget should pause copying and preserve the data already in both buffers.
    assert_eq!(bed.flush_with(0), 0);
    bed.check();

    let (mut changes, mut round) = (0, 0);
    while bed.geometry().growing().is_some() {
        // Evict an early page, try to load a later one, then request the evicted page again.
        let (old, new) = (early[round % early.len()], late[round % late.len()]);
        if bed.geometry().loaded()[old] {
            bed.geometry().evict(old);
        }
        changes += usize::from(!bed.geometry().loaded()[new] && bed.try_load(new));
        bed.flush();
        bed.check();
        if !bed.geometry().loaded()[old] {
            changes += usize::from(bed.try_load(old));
        }
        bed.flush();
        bed.check();
        round += 1;
        assert!(round < LONG);
    }
    assert!(changes > 2, "{changes} changes in {round} rounds");
    assert_eq!(bed.stats.buffers_grown, grown + 1);
    for &page in &pages {
        while !bed.geometry().loaded()[page] && !bed.try_load(page) {
            bed.flush();
        }
    }
    bed.finish();
    assert!(bed.geometry().loaded().iter().all(|&loaded| loaded));
    assert_eq!(bed.stats.buffers_grown, grown + 1);
}
