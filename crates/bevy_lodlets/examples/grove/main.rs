//! A crowd of trees made of voxels, and a repeatable 1080p benchmark without a window.
#[path = "../common/measure.rs"]
pub mod measure;
mod probe;
#[path = "../common/sharpen.rs"]
mod sharpen;
#[path = "../common/sunset.rs"]
mod sunset;
#[path = "../common/sway.rs"]
mod sway;
use anyhow::{Result, ensure};
use bevy::{
    anti_alias::taa::TemporalAntiAliasing,
    app::PluginsState,
    camera::{Hdr, RenderTarget},
    core_pipeline::{
        prepass::{DeferredPrepass, DepthPrepass, MotionVectorPrepass, NormalPrepass},
        tonemapping::Tonemapping,
    },
    light::{CascadeShadowConfigBuilder, DirectionalLightShadowMap},
    pbr::DefaultOpaqueRendererMethod,
    prelude::*,
    render::{
        RenderApp, RenderPlugin,
        pipelined_rendering::PipelinedRenderingPlugin,
        renderer::{RenderDevice, RenderQueue},
    },
    window::ExitCondition,
    winit::WinitPlugin,
};
use bevy_lodlets::*;
use clap::Parser;
use lodlets::voxels::{Density, Grid, Level, Voxels};
use lodlets::{ModelFile, StoredVoxels};
use std::path::PathBuf;
use sway::Sway;

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
#[derive(Clone, Copy, clap::ValueEnum)]
enum Gratings {
    Side,
    Stack,
}

// Sparse industrial grating control with holes. Place the same panels
// four deep or side by side at equal nominal projected size.
fn grating() -> Result<Voxels> {
    let grid = Grid {
        lower: [-0.5, -0.5, -0.0625].into(),
        edge: 1. / 64.,
        dims: [64, 64, 8].into(),
    };
    let cells = (0..grid.cells()).filter_map(|i| {
        let c = grid.coords(i);
        (c.z == 4 && (c.x % 8 < 2 || c.y % 8 < 2)).then_some((
            i,
            [
                0x66aa88,
                0x3c00,
                0x3c000000,
                0x3c000000,
                (4.0 / grid.edge).to_bits(),
                0,
            ],
        ))
    });
    Ok(Voxels::new(
        [2; 16],
        vec![Level::pack(grid, Density::Uniform, cells)?],
    )?)
}

#[derive(Parser)]
struct Args {
    /// Match temporal sampling by starting the final warmup at this frame.
    #[arg(long, requires = "pairs")]
    sample_at: Option<u32>,
    /// Put trees behind one another, up to ten layers deep, at equal projected size.
    #[arg(long,default_value_t=1,value_parser=clap::value_parser!(u32).range(1..=10))]
    layers: u32,
    /// Do not move the camera while measuring a settled cache.
    #[arg(long)]
    fixed: bool,
    /// Append a flight across the landscape in the given folder.
    #[arg(long,requires_all=["forest","capture"])]
    flight: Option<PathBuf>,
    /// Width of the smallest world chunk voxel, in world units.
    #[arg(long)]
    chunks: Option<f32>,
    #[arg(long, default_value_t = 32)]
    span: u32,
    #[arg(long, default_value_t = 2.)]
    chunk_pixels: f32,
    #[arg(long, default_value_t = 24)]
    minimum: usize,
    /// Force sparse patches for comparison with the usual density filter.
    #[arg(long)]
    include_sparse: bool,
    #[arg(long, default_value_t = 64)]
    chunk_mib: u64,
    #[arg(long)]
    show_chunks: bool,
    /// A landscape of fixed trees extending away from the camera.
    #[arg(long,conflicts_with_all=["gratings","study"])]
    forest: bool,
    /// Compare the moving sun in a headless forest replay.
    #[arg(long,value_enum,requires="forest",conflicts_with_all=["no_shadows","backlit"])]
    sunset: Option<sunset::Mode>,
    /// Geometry for the forest's independent lighting copy. Match the supplied tree.
    #[arg(long, default_value = "assets/local/rami/TICO5.glb")]
    light_source: PathBuf,
    /// Headless study only. 1 compares hits, 5 or 9 throw away pixels to measure the best possible saving.
    #[arg(long,requires="pairs",conflicts_with_all=["capture","gratings","occluded"])]
    study: Option<u32>,
    /// GPU milliseconds for model rendering, across all views.
    #[arg(long)]
    target_ms: Option<f32>,
    #[command(flatten)]
    sharpen: sharpen::SharpenArgs,
    /// Shared memory target in MiB.
    #[arg(long)]
    budget_mib: Option<u64>,
    /// One or more .lodlets files with a single voxel part.
    #[arg(required_unless_present = "gratings", conflicts_with = "gratings")]
    files: Vec<PathBuf>,
    /// Built-in non-vegetation control. Use --spacing 1.3 with 64 panels.
    #[arg(long, value_enum)]
    gratings: Option<Gratings>,
    /// Timed frame pairs after warmup. Runs headless.
    #[arg(long, default_value_t = 0)]
    pairs: usize,
    /// Add opaque obstacles in front of the trees in both replays.
    #[arg(long)]
    occluded: bool,
    /// Read back a still to this PNG path after warmup.
    #[arg(long)]
    capture: Option<PathBuf>,
    /// Maximum projected crown extent in pixels at the initial pose.
    #[arg(long, default_value_t = 108.)]
    pixels: f32,
    #[arg(long, default_value_t = 64)]
    count: usize,
    /// Shrink centre spacing to stress interleaved instances.
    #[arg(long, default_value_t = 1.)]
    spacing: f32,
    /// Choose the level of detail for models and shadows (max, high, medium or low).
    #[arg(long, default_value = "max", value_parser = measure::quality)]
    quality: LodQuality,
    /// Put the sun behind the trees to compare light transmitted by leaves.
    #[arg(long)]
    backlit: bool,
    /// Rebuild shadow maps while measuring a still scene.
    #[arg(long)]
    redraw_shadows: bool,
    /// Exclude the trees from the light passes, retaining the same Bevy setup.
    #[arg(long)]
    no_shadows: bool,
    #[arg(long, default_value_t = 1.5)]
    cell_pixels: f32,
    /// Keep every crown still, as in a landscape without wind. The camera still moves.
    #[arg(long, requires = "pairs")]
    still: bool,
    /// Limit how many passes the camera uses to draw voxels (up to 8).
    /// Omit `--passes` for the default of 1 on Metal and 4 elsewhere. Use 1 to draw nearby
    /// voxels first in a single pass. Use 0 to skip sorting by distance, even for shadows.
    #[arg(long)]
    passes: Option<usize>,
}

fn add(world: &mut World, voxels: StoredVoxels) -> Result<Handle<LodModelAsset>> {
    let file = ModelFile::from_voxels(voxels)?;
    Ok(world.resource_mut::<Assets<LodModelAsset>>().add(file))
}

fn stats(app: &App) -> LodModelStats {
    *app.sub_app(RenderApp).world().resource()
}

/// Draws until every visible model has loaded in full detail.
fn wait_for_models(app: &mut App) -> Result<()> {
    for _ in 0..600 {
        app.update();
        let stats = stats(app);
        let loads = stats.streaming;
        ensure!(stats.failed == 0 && loads.failed == 0 && loads.damaged == 0);
        if stats.waiting == 0 && stats.camera_voxels > 0 && loads.jobs + loads.coarse_parts == 0 {
            return Ok(());
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    anyhow::bail!("the models didn't finish loading");
}
#[derive(Component)]
struct Tree(usize);
fn pose(i: usize, t: f32) -> f32 {
    0.022 * (1.7 * t + i as f32 * 0.72).sin()
}
fn update(
    time: Res<Time>,
    mut trees: Query<(&Tree, &mut Sway)>,
    mut cameras: Query<&mut Transform, With<Camera3d>>,
) {
    let t = time.elapsed_secs();
    for (tree, mut sway) in &mut trees {
        sway.0 = pose(tree.0, t);
    }
    for mut camera in &mut cameras {
        camera.translation.x = 1.4 * (t * 0.23).sin();
        camera.translation.z = 4. * (t * 0.29).sin();
    }
}
fn main() -> Result<()> {
    let a = Args::parse();
    ensure!(
        (1..=250_000).contains(&a.count)
            && a.pixels.is_finite()
            && a.pixels > 0.
            && a.spacing.is_finite()
            && a.spacing > 0.
    );
    let headless = a.pairs > 0 || a.capture.is_some();
    if a.sunset.is_some() {
        ensure!(
            headless && a.files.len() == 1,
            "sunset expects one tree and --pairs or --capture"
        );
    }
    let mut app = App::new();
    let mut plugins = DefaultPlugins.set(RenderPlugin {
        synchronous_pipeline_compilation: headless,
        ..default()
    });
    if headless {
        plugins = plugins
            .set(WindowPlugin {
                primary_window: None,
                exit_condition: ExitCondition::DontExit,
                ..default()
            })
            .disable::<WinitPlugin>()
            .disable::<PipelinedRenderingPlugin>();
    } else {
        plugins = plugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "LODlets · independent crowns".into(),
                resolution: bevy::window::WindowResolution::new(WIDTH, HEIGHT)
                    .with_scale_factor_override(1.),
                ..default()
            }),
            ..default()
        });
    }
    app.insert_resource(DefaultOpaqueRendererMethod::deferred())
        .add_plugins(plugins)
        .add_plugins(LodletsPlugin)
        .add_systems(
            PostUpdate,
            sway::apply.before(bevy::transform::TransformSystems::Propagate),
        );
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();
    if let Some(mode) = a.study {
        ensure!(matches!(mode, 1 | 5 | 9), "study must be 1, 5 or 9");
        ray_study(&mut app, mode);
    }
    let w = app.world_mut();
    {
        let mut settings = w.resource_mut::<LodModelSettings>();
        settings.chunks = a.chunks.map(|edge| LodChunks {
            edge,
            span: a.span,
            minimum: a.minimum,
            include_sparse: a.include_sparse,
            pixels: a.chunk_pixels,
            debug: a.show_chunks,
            bytes: a.chunk_mib.saturating_mul(1 << 20),
            builds: 8,
            ..default()
        });
        settings.budget.target_ms = a.target_ms;
        settings.budget.sharpen = a.sharpen.settings();
        settings.budget.memory_bytes = a.budget_mib.map(|m| m.saturating_mul(1 << 20));
    }
    w.insert_resource(a.quality);
    w.insert_resource(ClearColor(if a.sunset.is_some() {
        Color::srgb(0.91, 0.58, 0.33)
    } else {
        Color::srgb(0.77, 0.86, 0.94)
    }));
    w.insert_resource(DirectionalLightShadowMap { size: 1024 });
    w.resource_mut::<LodDrawSettings>().voxel_passes = a.passes;
    if a.redraw_shadows {
        w.resource_mut::<LodDrawSettings>().shadow_cache = ShadowCache::Off;
    }
    let fov = 38f32.to_radians();
    let focal = HEIGHT as f32 * 0.5 / (0.5 * fov).tan();
    let camera = w
        .spawn((
            Camera3d::default(),
            Hdr,
            Msaa::Off,
            Tonemapping::None,
            bevy::core_pipeline::tonemapping::DebandDither::Disabled,
            bevy::camera::Exposure { ev100: 13.0 },
            DepthPrepass,
            NormalPrepass,
            DeferredPrepass,
            MotionVectorPrepass,
            TemporalAntiAliasing::default(),
            Projection::Perspective(PerspectiveProjection {
                fov,
                near: 0.05,
                far: if a.forest { 5000. } else { 110. },
                ..default()
            }),
            if a.forest {
                Transform::from_xyz(0., 22., 15.).looking_at(Vec3::new(0., 12., -52.), Vec3::Y)
            } else {
                Transform::IDENTITY
            },
        ))
        .id();
    if headless {
        let h = w
            .resource_mut::<Assets<Image>>()
            .add(Image::new_target_texture(
                WIDTH,
                HEIGHT,
                wgpu::TextureFormat::Rgba8UnormSrgb,
                None,
            ));
        w.entity_mut(camera).insert(RenderTarget::Image(h.into()));
    }
    w.spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            illuminance: 42000.,
            ..default()
        },
        Transform::from_xyz(0.3, 0.7, if a.backlit { -0.8 } else { 0.8 })
            .looking_at(Vec3::ZERO, Vec3::Y),
        CascadeShadowConfigBuilder {
            num_cascades: 2,
            minimum_distance: 0.05,
            first_cascade_far_bound: 42.,
            maximum_distance: if a.forest { 256. } else { 88. },
            ..default()
        }
        .build(),
    ));
    if a.occluded {
        let material = w
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial {
                base_color: Color::srgb(0.27, 0.25, 0.21),
                ..default()
            });
        // Fixed barriers at different depths. Gaps, edges and moving parallax
        // expose false positives and leave parts of the crowns in view.
        for (x, y, z, width, height) in [
            (-4.2, 0., -18., 6., 12.),
            (3.4, -1.7, -22., 9., 6.),
            (4., 3., -26., 1.5, 4.),
        ] {
            let mesh = w
                .resource_mut::<Assets<Mesh>>()
                .add(Cuboid::new(width, height, 0.5));
            w.spawn((
                Mesh3d(mesh),
                MeshMaterial3d(material.clone()),
                Transform::from_xyz(x, y, z),
            ));
        }
    }
    let mut assets = vec![];
    if a.forest {
        let soil = w
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial {
                base_color: Color::srgb(0.28, 0.31, 0.18),
                perceptual_roughness: 1.,
                ..default()
            });
        let ground = w
            .resource_mut::<Assets<Mesh>>()
            .add(Plane3d::default().mesh().size(6500., 6500.));
        w.spawn((
            Mesh3d(ground),
            MeshMaterial3d(soil),
            Transform::from_xyz(0., 0., -1200.),
        ));
    }
    if a.gratings.is_some() {
        ensure!(
            a.count.is_multiple_of(4),
            "grating count must be divisible by four"
        );
        let voxels = StoredVoxels::new(&grating()?, false);
        assets.push((add(w, voxels)?, Vec3::ZERO, 1.));
    }
    for file in &a.files {
        let model = ModelFile::read(file)?;
        let [Some(voxels)] = model.voxels() else {
            anyhow::bail!("expected one voxel part in {}", file.display());
        };
        let g = voxels.levels()[0].entry.grid;
        if a.chunks.is_some() {
            println!(
                "Source {:?}, coarsest {:?}",
                g,
                voxels.levels().last().unwrap().entry.grid
            );
        }
        let lo = Vec3::from_array(g.lower.to_array());
        let hi = Vec3::from_array(g.upper().to_array());
        let extent = (hi - lo).max_element();
        let handle = w.resource_mut::<Assets<LodModelAsset>>().add(model);
        assets.push((handle, (lo + hi) * 0.5, extent));
    }
    let mut trees = vec![];
    let mut casters = vec![];
    let plane = a.count.div_ceil(a.layers as usize);
    let cols = ((plane as f32 * 2.).sqrt().ceil() as usize).min(plane);
    let rows = plane.div_ceil(cols);
    for i in 0..a.count {
        let (asset, center, extent) = &assets[i % assets.len()];
        let slot = if matches!(a.gratings, Some(Gratings::Stack)) {
            i % (a.count / 4)
        } else {
            i % plane
        };
        let z = if a.layers > 1 {
            36. + (i / plane) as f32 * (a.pixels * 0.33 * 36. / focal)
        } else if a.gratings.is_some() {
            36. + 5. * (i / (a.count / 4)) as f32
        } else {
            36. + (i * 13 % 17) as f32
        };
        let pitch = a.pixels * a.spacing;
        let offset = Vec2::new(
            (slot % cols) as f32 - 0.5 * (cols - 1) as f32,
            0.5 * (rows - 1) as f32 - (slot / cols) as f32,
        );
        let target = (offset * pitch * z / focal).extend(-z);
        let scale = a.pixels * z / (focal * extent);
        let rotation = if a.gratings.is_some() {
            Quat::IDENTITY
        } else {
            Quat::from_rotation_y(i as f32 * 2.39)
        };
        let placement = Transform {
            translation: target - rotation * (*center * scale),
            rotation,
            scale: Vec3::splat(scale),
        };
        let mut model = LodModel::new(asset.clone());
        model.seed = Some(i as u32 + 101);
        model.cast_shadows = !a.no_shadows;
        model.voxel_scale = a.cell_pixels / ViewQuality::MAX.voxel_size;
        if a.forest {
            let x = (offset.x + 0.3 * (i as f32 * 13.7).sin()) * 7.5;
            let z = -((i / cols) as f32) * 7.5 + 1.5 * (i as f32 * 6.7).sin();
            let place = Transform::from_xyz(x, 0., z)
                .with_rotation(rotation)
                .with_scale(Vec3::splat(0.85 + 0.15 * (i as f32 * 2.3).cos()));
            if a.sunset.is_some_and(sunset::Mode::rays) {
                casters.push(place.to_matrix());
            }
            trees.push(w.spawn((model, place)).id());
        } else {
            let (joint, tip) = sway::spawn(w, placement);
            w.entity_mut(joint).insert(Tree(i));
            w.spawn((model, ChildOf(tip)));
            trees.push(joint);
        }
    }
    if !headless {
        if a.gratings.is_none() && !a.forest {
            app.add_systems(Update, update);
        }
        app.run();
        return Ok(());
    }
    let light_scene = if !casters.is_empty() {
        let config = lodlets::ModelConfig::default();
        let source = lodlets::SourceModel::load(&a.light_source, &config)?;
        let mut scene = lodlets_wgpu::lighting::LightScene::default();
        scene.add(
            lodlets::lighting::LightCopy::bake(&source, &config, 0.25, 4)?.into(),
            casters,
        )?;
        Some(std::sync::Arc::new(scene))
    } else {
        None
    };
    let device = app.world().resource::<RenderDevice>().clone();
    if a.study == Some(1) {
        return probe::compare(&mut app, camera, device.wgpu_device());
    }
    let queue = app.world().resource::<RenderQueue>().clone();
    let timer = measure::Timer::install(&mut app, device.wgpu_device(), a.pairs > 0)?;
    let mut results = [vec![], vec![]];
    let mut cpu = [vec![], vec![]];
    let mut steps = vec![];
    // Reset the temporal history when switching scenes. Warm up both replays.
    let rounds = if a.pairs == 0 { 1 } else { 2 };
    for (r, samples) in results.iter_mut().enumerate().take(rounds) {
        let enabled = r + 1 == rounds;
        if let Some(mode) = a.sunset {
            let w = app.world_mut();
            if let Some(scene) = light_scene.as_ref().filter(|_| enabled) {
                let mut settings = LodLighting::new(scene.clone());
                settings.sky = 0.;
                settings.edge = 1.;
                settings.measure = true;
                w.entity_mut(camera).insert(settings);
            }
            sunset::install(
                w,
                camera,
                if !enabled && mode.rays() {
                    sunset::Mode::Near
                } else {
                    mode
                },
                256.,
            );
        }
        let mut shadow_times = vec![];
        for &id in &trees {
            *app.world_mut().get_mut::<Visibility>(id).unwrap() = if enabled {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            };
        }
        app.world_mut()
            .entity_mut(camera)
            .insert(TemporalAntiAliasing::default());
        if enabled {
            wait_for_models(&mut app)?;
            if a.chunks.is_some() {
                let mut idle = 0;
                for i in 1..=1024 {
                    timer.forget_steps();
                    app.update();
                    if a.pairs > 0 {
                        timer.time(device.wgpu_device(), queue.get_timestamp_period())?;
                    }
                    let s = stats(&app);
                    if i % 120 == 0 {
                        println!("Warm {i}: {:?}", s.chunks);
                    }
                    ensure!(
                        s.chunks.failed == 0 && s.missed == 0,
                        "failed chunk update {s:?}"
                    );
                    if s.chunks.pending == 0 && s.chunks.recent_ms == 0. {
                        idle += 1;
                    } else {
                        idle = 0;
                    }
                    if idle >= 3 {
                        println!("Cache settled in {i} frames");
                        break;
                    }
                }
                ensure!(idle >= 3, "chunks did not settle: {:?}", stats(&app).chunks);
            }
            timer.align(
                &mut app,
                device.wgpu_device(),
                queue.get_timestamp_period(),
                a.sample_at,
                0,
            )?;
            app.world_mut()
                .entity_mut(camera)
                .insert(TemporalAntiAliasing::default());
        }
        for i in 0..(48 + a.pairs) {
            let t = i as f32 / 60.;
            // Writing a pose marks the crown as changed, even if it stays the same.
            if !a.still && !a.forest {
                for (j, &id) in trees.iter().enumerate() {
                    app.world_mut().get_mut::<Sway>(id).unwrap().0 =
                        if a.gratings.is_some() { 0. } else { pose(j, t) };
                }
            }
            app.world_mut()
                .get_mut::<Transform>(camera)
                .unwrap()
                .translation
                .x = if a.gratings.is_some() || a.fixed {
                0.
            } else {
                1.4 * (t * 0.23).sin()
            };
            if a.sunset.is_some() {
                sunset::step(app.world_mut(), camera, i as u32 + 20);
            }
            let start = std::time::Instant::now();
            app.update();
            let elapsed = 1e3 * start.elapsed().as_secs_f64();
            let period = queue.get_timestamp_period();
            let own = timer.steps(device.wgpu_device(), period)?;
            if i >= 48 {
                cpu[r].push(elapsed);
                samples.push(timer.time(device.wgpu_device(), period)?);
                if enabled {
                    if a.sunset.is_some_and(sunset::Mode::rays) {
                        let light = app.sub_app(RenderApp).world().resource::<LodLightStats>();
                        ensure!(light.sun_ready, "sun pipeline not ready");
                        if let Some(ms) = light.sun_ms {
                            shadow_times.push(ms);
                        }
                    }
                    steps.push(own);
                }
                // Time only frames that draw every crown in full detail.
                let stats = stats(&app);
                let loads = stats.streaming;
                ensure!(
                    stats.waiting == 0
                        && loads.jobs == 0
                        && loads.coarse_parts == 0
                        && stats.missed == 0
                        && (stats.camera_voxels > 0) == enabled,
                    "frame {i} doesn't draw every crown in full detail: {stats:?}"
                );
            }
        }
        if !shadow_times.is_empty() {
            shadow_times.sort_by(f32::total_cmp);
            let n = shadow_times.len();
            println!(
                "Sun ms (median, p95, max) {:.3} {:.3} {:.3}",
                shadow_times[n / 2],
                shadow_times[n * 95 / 100],
                shadow_times[n - 1]
            );
        }
        let stats = stats(&app);
        println!("{stats:?}");
        ensure!(stats.ready == if enabled { assets.len() } else { 0 });
    }
    if a.pairs > 0 {
        measure::report("GPU", results)?;
        measure::report_steps(&steps);
        measure::report("CPU", cpu)?;
    }
    if let Some(path) = a.capture {
        let size = UVec2::new(WIDTH, HEIGHT);
        timer.capture(&mut app, device.wgpu_device(), size, &path)?;
        if let Some(folder) = a.flight {
            std::fs::create_dir_all(&folder)?;
            for i in 0..72 {
                if a.sunset.is_some() {
                    sunset::step(app.world_mut(), camera, i + 68 + a.pairs as u32);
                }
                let t = i as f32 / 71.;
                let c = Vec3::new(0., 22. - t * 7., 15. - 160. * t);
                *app.world_mut().get_mut::<Transform>(camera).unwrap() =
                    Transform::from_translation(c)
                        .looking_at(c + Vec3::new(0., -10., -67.), Vec3::Y);
                timer.forget_steps();
                timer.capture(
                    &mut app,
                    device.wgpu_device(),
                    size,
                    &folder.join(format!("frame-{i:04}.png")),
                )?;
                let s = stats(&app);
                ensure!(s.missed == 0 && s.chunks.failed == 0, "flight failed {s:?}");
                println!(
                    "Frame {i}: {} members, {} bytes",
                    s.chunks.members, s.chunks.bytes
                );
            }
        }
    }
    Ok(())
}
