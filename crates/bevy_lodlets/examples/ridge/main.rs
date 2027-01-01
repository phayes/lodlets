//! A walk through trees, shrubs, grass and rocks on a ridge. Voxels load as you move.
//! The night scenes include Bevy meshes alongside `LodModel` instances.
//!
//! Prepare the two trees with `docs/test-assets.md`. The first start bakes the models.
//!
//! ```sh
//! cargo run --release --locked --example ridge
//! cargo run --release --locked --example ridge -- --wooded --view overlook
//! ```
mod compare;
mod hud;
#[path = "../common/measure.rs"]
pub mod measure;
mod models;
mod panel;
mod replay;
#[path = "../common/sharpen.rs"]
mod sharpen;
mod sky;
#[path = "../common/stand.rs"]
pub mod stand;
#[path = "../common/sunset.rs"]
mod sunset;
pub mod survey;
#[path = "../common/terrain.rs"]
pub mod terrain;
#[path = "../common/trail.rs"]
mod trail;
mod valley;
mod woods;

use anyhow::{Result, bail, ensure};
use bevy::{
    anti_alias::taa::TemporalAntiAliasing,
    app::PluginsState,
    camera::ScalingMode,
    input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll, MouseScrollUnit},
    pbr::DefaultOpaqueRendererMethod,
    platform::collections::HashMap,
    prelude::*,
    render::{
        RenderApp, RenderPlugin,
        pipelined_rendering::PipelinedRenderingPlugin,
        renderer::{RenderDevice, RenderQueue},
    },
    time::Real,
    window::{ExitCondition, WindowMode, WindowResolution},
    winit::WinitPlugin,
};
use bevy_lodlets::{
    HandoffMode, LodFarGroup, LodFarMember, LodModel, LodModelAsset, LodModelSettings,
    LodModelStats, LodMovement, LodQuality, LodStreaming, LodletsPlugin, ShowRepresentations,
};
use clap::Parser;
use std::{
    path::{Path, PathBuf},
    str::FromStr,
    time::{Duration, Instant},
};
use survey::Survey;

/// How far trees lean to each side, in metres per metre of height.
const LEAN: f32 = 0.012;

/// Side of the squares of trees that share a far mesh, in metres.
const BLOCK: f32 = 32.;

/// Reach of the sun's shadows, in metres.
const SUN_REACH: f32 = 144.;

#[derive(Parser)]
#[command(about = "A walk through the woods on a ridge")]
struct Args {
    /// Append a return flight to the pines or, at night, down into the valley.
    #[arg(long,requires="capture",value_parser=clap::value_parser!(u32).range(2..=3600))]
    flight: Option<u32>,
    /// Aim for this much GPU work on models across all views, in milliseconds.
    #[arg(long)]
    target_ms: Option<f32>,
    #[command(flatten)]
    sharpen: sharpen::SharpenArgs,
    /// Share this many MiB among model data, draw lists, shadows and far meshes.
    #[arg(long)]
    budget_mib: Option<u64>,
    /// Align temporal dithering for comparisons. Reset history on this frame, then every 128 frames.
    #[arg(long, requires="capture", value_parser=clap::value_parser!(u32).range(1..=10000))]
    sample_at: Option<u32>,
    /// Folder with assets/local/rami. Baked models go to bakes/ridge in it.
    #[arg(long, default_value = ".")]
    root: PathBuf,
    /// Cover the whole valley with more than 4,000 trees instead of 155.
    #[arg(long)]
    wooded: bool,
    /// Trace the sky through static densities, including triangle-only parts.
    #[arg(long)]
    sky_occlusion: bool,
    /// One fire in the valley or a town of a hundred lanterns.
    #[arg(long, value_enum)]
    night: Option<valley::Night>,
    /// Keep the night scene and emissive sources, but omit their direct light.
    #[arg(long, requires = "night")]
    no_lamps: bool,
    /// Compare full shadow maps, near maps only and full or half resolution voxel shadows.
    #[arg(long, value_enum, conflicts_with = "night")]
    sunset: Option<sunset::Mode>,
    /// Maximum point shadows at a pixel. Zero shows direct light without shadows.
    #[arg(long,default_value_t=2,value_parser=clap::value_parser!(u32).range(0..=2))]
    point_rays: u32,
    /// Fraction of ambient light affected by the sky, from 0 to 1.
    #[arg(long, default_value_t = 0.68)]
    sky_strength: f32,
    /// Start at 0 to 1 along the trail, overlook, pines, far, valley, slope or fire.
    /// Pass several, separated by commas, to capture them one after the other.
    #[arg(long, value_delimiter = ',', default_value = "0.61")]
    view: Vec<View>,
    /// Pixels to draw, such as 1920x1080. The window can have any size, because the picture is
    /// scaled to fit.
    #[arg(long, default_value = "1600x900", value_parser = size)]
    size: UVec2,
    /// Fill the screen.
    #[arg(long)]
    fullscreen: bool,
    /// Pixels per metre in the middle of the far view.
    #[arg(long, default_value_t = 0.6)]
    ppm: f32,
    /// How steeply the far view looks down, in degrees.
    #[arg(long, default_value_t = 48.)]
    elevation: f32,
    /// Direction of the far view in degrees, measured from +Z.
    #[arg(long, default_value_t = -53., allow_hyphen_values = true)]
    azimuth: f32,
    /// Choose the initial level of detail for models and shadows (max, high, medium or low).
    #[arg(long, default_value = "max", value_parser = measure::quality)]
    quality: LodQuality,
    /// Load every triangle page, mip and voxel size before measuring.
    #[arg(long)]
    load_all: bool,
    /// Read the entire file up front, as for a model baked in memory.
    #[arg(long, conflicts_with = "load_all")]
    resident: bool,
    /// Read each model file into memory at startup and stream detail from that copy.
    #[arg(long, conflicts_with = "resident")]
    in_memory: bool,
    /// After capturing the views, run these comma-separated camera paths and save frame
    /// statistics to one CSV file per path in the capture folder.
    #[arg(long, requires = "capture", value_enum, value_delimiter = ',')]
    replay: Vec<replay::Replay>,
    /// GPU memory for streamed triangles, textures and voxels, in MiB.
    #[arg(long, default_value_t = 256)]
    memory: u64,
    /// Draw shrubs, grass and leaves as voxels at every distance.
    #[arg(long)]
    voxels: bool,
    /// Start paused. In the viewer this also freezes the sun and campfire.
    #[arg(long)]
    paused: bool,
    /// Hide the controls and readout. Press H in the viewer to show them.
    #[arg(long)]
    no_hud: bool,
    /// Bake the models and exit.
    #[arg(long)]
    bake_only: bool,
    /// Save a PNG image of each view in this folder and print GPU times, without a window.
    #[arg(long)]
    capture: Option<PathBuf>,
}

/// Reads a width and a height, such as 1920x1080.
fn size(text: &str) -> Result<UVec2, String> {
    let numbers = text.split_once('x').map(|(x, y)| (x.parse(), y.parse()));
    match numbers {
        Some((Ok(x), Ok(y))) if (1..=8192).contains(&x) && (1..=8192).contains(&y) => {
            Ok(UVec2::new(x, y))
        }
        _ => Err("use a width and a height up to 8192, such as 1920x1080".into()),
    }
}

/// A place to look from.
#[derive(Clone, Copy, Debug, PartialEq)]
enum View {
    /// How far along the trail, from 0 to 1.
    Trail(f32),
    Valley,
    Slope,
    Fire,
    /// Above the trail, looking across the slopes.
    Overlook,
    /// The first row of the pine stand.
    Pines,
    /// The whole ridge from a distance.
    Far,
}

impl FromStr for View {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        match text {
            "valley" => Ok(Self::Valley),
            "slope" => Ok(Self::Slope),
            "fire" => Ok(Self::Fire),
            "overlook" => Ok(Self::Overlook),
            "pines" => Ok(Self::Pines),
            "far" => Ok(Self::Far),
            _ => match text.parse() {
                Ok(at) if (0. ..=1.).contains(&at) => Ok(Self::Trail(at)),
                _ => Err(
                    "use a number from 0 to 1, overlook, pines, far, valley, slope or fire".into(),
                ),
            },
        }
    }
}

impl View {
    /// The name of its image.
    fn name(self) -> String {
        match self {
            Self::Trail(at) => format!("trail-{at}"),
            Self::Valley => "valley".into(),
            Self::Slope => "slope".into(),
            Self::Fire => "fire".into(),
            Self::Overlook => "overlook".into(),
            Self::Pines => "pines".into(),
            Self::Far => "far".into(),
        }
    }
}

fn overlook() -> Transform {
    Transform::from_xyz(18., 27., 13.).looking_at(Vec3::new(-3., 6., -45.), Vec3::Y)
}

/// Looks at the lower branches from a clearing beside the stand.
fn pines() -> Transform {
    let ground = terrain::height(14.4, 83.24);
    Transform::from_xyz(14.6, ground + 9.3, -79.24)
        .looking_at(Vec3::new(15.6, ground + 10.4, -83.24), Vec3::Y)
}

/// Where the camera is and what the visitor chose.
#[derive(Resource)]
struct Walk {
    camera: Entity,
    /// Size of the picture in pixels.
    size: UVec2,
    /// The way there takes from 0 to 1, and the way back from 1 to 2.
    phase: f32,
    paused: bool,
    voxels: bool,
    show_text: bool,
    /// Where the camera flies, away from the trail.
    flight: Option<Transform>,
    /// Orbits the whole ridge instead.
    survey: Option<Survey>,
    preset: Survey,
}

impl Walk {
    /// Position on the trail, from 0 to 1.
    fn position(&self) -> f32 {
        1. - (self.phase - 1.).abs()
    }

    fn go(&mut self, view: View) {
        self.flight = None;
        self.survey = None;
        match view {
            View::Trail(at) => self.phase = at,
            View::Valley => self.flight = Some(valley::approach(0.)),
            View::Slope => self.flight = Some(valley::approach(0.64)),
            View::Fire => self.flight = Some(valley::approach(1.)),
            View::Overlook => self.flight = Some(overlook()),
            View::Pines => self.flight = Some(pines()),
            View::Far => self.survey = Some(self.preset),
        }
    }

    fn pose(&self) -> Transform {
        match (self.survey, self.flight) {
            (Some(survey), _) => survey.pose(self.size.y as f32),
            (None, Some(flight)) => flight,
            (None, None) => trail::view(self.position()),
        }
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        (0. ..=1.).contains(&args.sky_strength),
        "sky strength must be between zero and one"
    );
    let preset = Survey::new(args.ppm, args.elevation, args.azimuth)?;
    let headless = args.capture.is_some() || args.bake_only;

    let window = (!headless).then(|| Window {
        title: "LODlets   ·   Ridge".into(),
        resolution: WindowResolution::new(args.size.x, args.size.y).with_scale_factor_override(1.),
        mode: match args.fullscreen {
            true => WindowMode::BorderlessFullscreen(MonitorSelection::Current),
            false => WindowMode::Windowed,
        },
        ..default()
    });
    let mut app = app(window, args.memory << 20, !headless);
    {
        let mut settings = app.world_mut().resource_mut::<LodModelSettings>();
        settings.budget.target_ms = args.target_ms;
        settings.budget.sharpen = args.sharpen.settings();
        settings.budget.memory_bytes = args.budget_mib.map(|m| m.saturating_mul(1 << 20));
    }
    app.world_mut()
        .resource_mut::<LodModelSettings>()
        .streaming
        .load_all = args.load_all;
    let start = Instant::now();
    let access = match (args.resident, args.in_memory) {
        (true, _) => models::Access::Resident,
        (_, true) => models::Access::Memory,
        _ => models::Access::Disk,
    };
    let library = models::Library::new(&args.root, access)?;
    let models = Models {
        linden: library.tree("linden", "TICO5.glb", Vec3::new(0.105, 0.32, 0.045))?,
        pine: library.tree("pine", "PISY5.glb", Vec3::new(0.062, 0.21, 0.062))?,
        scenery: library.scenery()?,
    };
    let copies = (!headless
        || args.sky_occlusion
        || args.night.is_some()
        || args.sunset.is_some_and(sunset::Mode::rays))
    .then(|| library.lighting(&models, args.bake_only))
    .transpose()?;
    drop(library);
    println!("Models ready in {:.2} s", start.elapsed().as_secs_f32());
    if args.bake_only {
        return Ok(());
    }

    let world = app.world_mut();
    world.insert_resource(args.quality);
    let (camera, picture) = trail::camera(world, args.size);
    sky::add(world, camera, args.sunset.is_some());
    let mut trees = match args.wooded {
        true => woods::layout(),
        false => stand::layout(),
    };
    if let Some(mode) = args.night {
        valley::clear(&mut trees, mode);
    }
    if let Some([linden, pine, scenery]) = copies {
        let mut scene = lodlets_wgpu::lighting::LightScene::default();
        for (is_pine, copy) in [(false, linden), (true, pine)] {
            scene.add(
                copy,
                trees
                    .iter()
                    .filter(|t| t.pine == is_pine)
                    .map(|t| t.transform().to_matrix()),
            )?;
        }
        scene.add(scenery, [Mat4::IDENTITY])?;
        let points = if let Some(mode) = args.night {
            valley::night(world, camera, mode, &mut scene)?
        } else {
            vec![]
        };
        let mut light = bevy_lodlets::LodLighting::new(scene.into());
        if !args.no_lamps {
            light.points = points;
        }
        light.point_rays = args.point_rays;
        light.sky = if args.sky_occlusion {
            args.sky_strength
        } else {
            0.
        };
        light.measure = headless;
        world.entity_mut(camera).insert(light);
    }
    if let Some(mode) = args.sunset {
        sunset::install(world, camera, mode, SUN_REACH);
        world.get_mut::<DistanceFog>(camera).unwrap().color = Color::srgba(0.94, 0.56, 0.32, 0.64);
    }
    plant(world, models, &trees);
    let mut walk = Walk {
        camera,
        size: args.size,
        phase: 0.,
        paused: args.paused,
        voxels: args.voxels,
        show_text: !args.no_hud,
        flight: None,
        survey: None,
        preset,
    };
    let Some(&first) = args.view.first() else {
        bail!("pass at least one view");
    };
    walk.go(first);
    world.insert_resource(walk);
    app.add_systems(PostUpdate, follow.before(TransformSystems::Propagate));
    if args.sunset.is_some() {
        app.add_systems(Update, move_sun);
    }
    if args.night.is_some() {
        app.add_systems(Update, valley::flicker);
    }

    if let Some(folder) = &args.capture {
        return capture(
            app,
            &args.view,
            folder,
            args.sample_at,
            (args.flight, &args.replay),
            args.night.is_some(),
        );
    }
    show(app.world_mut(), picture, args.size);
    let exit = app
        .insert_resource(compare::Controls::new(&args))
        .add_systems(
            Update,
            (switch, travel, compare::tick)
                .chain()
                .before(move_sun)
                .before(valley::flicker),
        )
        .run();
    ensure!(exit.is_success(), "the example stopped because of an error");
    Ok(())
}

fn move_sun(world: &mut World) {
    let camera = world.resource::<Walk>().camera;
    let frame = world.get_resource::<compare::Controls>().map_or_else(
        || world.resource::<bevy::diagnostic::FrameCount>().0,
        |c| c.frame,
    );
    sunset::step(world, camera, frame);
}

/// Fits the picture into the window. Leaves black bars if their shapes differ.
fn show(world: &mut World, picture: Handle<Image>, size: UVec2) -> Entity {
    let size = size.as_vec2();
    world.spawn(Sprite::from_image(picture));
    world
        .spawn((
            Camera2d,
            IsDefaultUiCamera,
            Camera {
                clear_color: Color::BLACK.into(),
                ..default()
            },
            Msaa::Off,
            Projection::Orthographic(OrthographicProjection {
                scaling_mode: ScalingMode::AutoMin {
                    min_width: size.x,
                    min_height: size.y,
                },
                ..OrthographicProjection::default_2d()
            }),
        ))
        .id()
}

/// Starts Bevy far enough to use the GPU. Pass no window to draw only into images.
/// `memory` is the streaming allowance in bytes.
fn app(window: Option<Window>, memory: u64, controls: bool) -> App {
    let headless = window.is_none();
    let mut plugins = DefaultPlugins
        .set(RenderPlugin {
            synchronous_pipeline_compilation: headless,
            ..default()
        })
        .set(WindowPlugin {
            primary_window: window,
            exit_condition: match headless {
                true => ExitCondition::DontExit,
                false => ExitCondition::OnAllClosed,
            },
            ..default()
        });
    if headless {
        plugins = plugins
            .disable::<WinitPlugin>()
            .disable::<PipelinedRenderingPlugin>();
    }

    let mut app = App::new();
    app.insert_resource(DefaultOpaqueRendererMethod::deferred())
        .insert_resource(LodModelSettings {
            streaming: LodStreaming {
                memory_bytes: memory,
                ..default()
            },
            ..default()
        })
        .add_plugins((plugins, LodletsPlugin));
    // Rendering moves to its own thread below, so add everything that runs there first.
    if controls {
        hud::install(&mut app);
        panel::install(&mut app);
    }
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();
    app
}

struct Models {
    linden: LodModelAsset,
    pine: LodModelAsset,
    scenery: LodModelAsset,
}

/// Height of a tree above its root, before scaling.
fn height(model: &LodModelAsset) -> f32 {
    let layout = model.layout();
    let tops = (0..layout.parts.len()).map(|part| layout.part_bounds(part).1.y);
    tops.fold(0., f32::max)
}

/// Spawns the scenery and all trees. Nearby trees share a far mesh.
fn plant(world: &mut World, models: Models, trees: &[stand::Placement]) {
    let tallest = height(&models.linden).max(height(&models.pine));
    let largest = trees.iter().map(|tree| tree.scale).fold(0., f32::max);
    let mut shaders = world.resource_mut::<Assets<Shader>>();
    let wind = format!(
        "const RIDGE_LEAN = {LEAN:?};\n{}",
        include_str!("sway.wgsl")
    );
    let wind = shaders.add(LodMovement::shader_from_wgsl(&wind));
    let wind = LodMovement::new(wind, LEAN * tallest * largest);

    let mut assets = world.resource_mut::<Assets<LodModelAsset>>();
    let [linden, pine, scenery] =
        [models.linden, models.pine, models.scenery].map(|model| assets.add(model));
    world.spawn(LodModel {
        seed: Some(0),
        ..LodModel::new(scenery)
    });

    let mut groups = HashMap::<[i32; 2], Entity>::new();
    for (seed, tree) in (1..).zip(trees) {
        let place = tree.transform();
        let block = [place.translation.x, place.translation.z].map(|at| (at / BLOCK).floor());
        let group = *groups
            .entry(block.map(|at| at as i32))
            .or_insert_with(|| world.spawn(LodFarGroup::new(1.5)).id());
        let asset = if tree.pine { &pine } else { &linden };
        world.spawn((
            LodModel {
                seed: Some(seed),
                ..LodModel::new(asset.clone())
            },
            LodFarMember(group),
            wind.clone(),
            place,
        ));
    }
    println!("{} trees in {} groups", trees.len(), groups.len());
}

/// Moves the camera, and applies the visitor's choices to the scene.
fn follow(
    walk: Res<Walk>,
    camera: Single<(&mut Transform, &mut Projection, &mut DistanceFog)>,
    mut models: Query<(&mut LodModel, Option<&mut LodMovement>)>,
) {
    let (mut pose, mut projection, mut fog) = camera.into_inner();
    pose.set_if_neq(walk.pose());

    // The far view is more than a kilometre away, where the fog of the walk hides everything.
    let distant = walk.survey.is_some();
    let (reach, density) = match distant {
        true => (pose.translation.length() + 512., 0.00012),
        false => (240., 0.0044),
    };
    if let Projection::Perspective(own) = &mut *projection
        && own.far != reach
    {
        own.far = reach;
    }
    fog.falloff = FogFalloff::ExponentialSquared { density };

    let mode = match walk.voxels {
        true => HandoffMode::Voxels,
        false => HandoffMode::Auto,
    };
    let strength = if walk.paused { 0. } else { 1. };
    for (mut model, wind) in &mut models {
        if model.mode != mode {
            model.mode = mode;
        }
        if let Some(mut wind) = wind
            && wind.strength != strength
        {
            wind.strength = strength;
        }
    }
}

/// Handles the keys that change something once, such as jumping to another view.
fn switch(
    keys: Res<ButtonInput<KeyCode>>,
    taken: Res<panel::Taken>,
    mut walk: ResMut<Walk>,
    mut quality: ResMut<LodQuality>,
    mut exit: MessageWriter<AppExit>,
    mut commands: Commands,
    shown: Query<(), With<ShowRepresentations>>,
) {
    use KeyCode::*;
    if taken.typing {
        return;
    }
    if keys.just_pressed(Escape) {
        exit.write(AppExit::Success);
    }
    if keys.just_pressed(Space) && !taken.keys {
        walk.paused = !walk.paused;
    }
    if keys.just_pressed(KeyV) {
        walk.voxels = !walk.voxels;
    }
    if keys.just_pressed(KeyH) {
        walk.show_text = !walk.show_text;
    }
    if keys.just_pressed(KeyC) {
        let mut camera = commands.entity(walk.camera);
        match shown.contains(walk.camera) {
            true => camera.remove::<ShowRepresentations>(),
            false => camera.insert(ShowRepresentations),
        };
    }
    for (key, preset) in [
        (Digit1, LodQuality::MAX),
        (Digit2, LodQuality::HIGH),
        (Digit3, LodQuality::MEDIUM),
        (Digit4, LodQuality::LOW),
    ] {
        if keys.just_pressed(key) {
            *quality = preset;
        }
    }
    for (key, view) in [
        (KeyR, View::Trail(walk.position())),
        (KeyO, View::Overlook),
        (KeyP, View::Pines),
        (KeyF, View::Far),
    ] {
        if keys.just_pressed(key) {
            walk.go(view);
            // Forget the last pictures, or they would smear across the new place.
            commands
                .entity(walk.camera)
                .insert(TemporalAntiAliasing::default());
        }
    }
}

/// Orbits, walks or flies.
fn travel(
    keys: Res<ButtonInput<KeyCode>>,
    buttons: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
    scroll: Res<AccumulatedMouseScroll>,
    time: Res<Time<Real>>,
    taken: Res<panel::Taken>,
    mut walk: ResMut<Walk>,
) {
    use KeyCode::*;
    let seconds = time.delta_secs().min(0.1);
    let axis = |more, less| f32::from(keys.pressed(more)) - f32::from(keys.pressed(less));
    let way = if taken.typing {
        Vec3::ZERO
    } else {
        Vec3::new(axis(KeyD, KeyA), axis(KeyE, KeyQ), axis(KeyW, KeyS))
    };
    let step = match taken.keys {
        true => 0.,
        false => axis(ArrowRight, ArrowLeft),
    };
    let drag = match buttons.pressed(MouseButton::Left) && !taken.drag {
        true => motion.delta,
        false => Vec2::ZERO,
    };

    if let Some(survey) = &mut walk.survey {
        let lines = match scroll.unit {
            _ if taken.scroll => 0.,
            MouseScrollUnit::Line => scroll.delta.y,
            MouseScrollUnit::Pixel => 0.025 * scroll.delta.y,
        };
        survey.navigate(way, drag, lines, seconds);
    } else if step != 0. {
        walk.flight = None;
        walk.phase = (walk.position() + 0.18 * step * seconds).clamp(0., 1.);
        walk.paused = true;
    } else if drag != Vec2::ZERO || way != Vec3::ZERO {
        let speed = if keys.pressed(ShiftLeft) { 18. } else { 4. };
        let from = walk.pose();
        walk.flight = Some(fly(from, speed * seconds * way, drag));
    } else if !walk.paused && walk.flight.is_none() {
        walk.phase = (walk.phase + seconds / 23.) % 2.;
    }
}

/// Turns by a mouse movement in pixels, then moves right, up and forward in metres. Stays above
/// the ground.
fn fly(from: Transform, way: Vec3, drag: Vec2) -> Transform {
    let (yaw, pitch, _) = from.rotation.to_euler(EulerRot::YXZ);
    let pitch = (pitch - 0.003 * drag.y).clamp(-1.5, 1.5);
    let rotation = Quat::from_euler(EulerRot::YXZ, yaw - 0.003 * drag.x, pitch, 0.);
    let ahead = rotation * Vec3::new(way.x, 0., -way.z);
    let mut to = from.translation + ahead + way.y * Vec3::Y;
    to.y = to.y.max(terrain::height(to.x, -to.z) + 0.7);
    Transform {
        translation: to,
        rotation,
        ..from
    }
}

/// Visits the views in turn. At each one, waits until everything is there, then measures and
/// saves a picture.
fn capture(
    mut app: App,
    views: &[View],
    folder: &Path,
    sample_at: Option<u32>,
    (flight, replays): (Option<u32>, &[replay::Replay]),
    night: bool,
) -> Result<()> {
    std::fs::create_dir_all(folder)?;
    let device = app.world().resource::<RenderDevice>().clone();
    let device = device.wgpu_device();
    let queue = app.sub_app(RenderApp).world().resource::<RenderQueue>();
    let period = queue.get_timestamp_period();
    let timer = measure::Timer::install(&mut app, device, true)?;
    let stats = |app: &App| *app.sub_app(RenderApp).world().resource::<LodModelStats>();

    for (index, &view) in views.iter().enumerate() {
        let mut walk = app.world_mut().resource_mut::<Walk>();
        walk.go(view);
        let (camera, size) = (walk.camera, walk.size);
        app.world_mut()
            .entity_mut(camera)
            .insert(TemporalAntiAliasing::default());

        // Under budget pressure a scene can settle at coarser detail.
        let start = Instant::now();
        let (mut calm, mut longest) = (0, 0f64);
        let mut loading = vec![];
        while calm < 12
            || !app
                .world()
                .resource::<bevy::diagnostic::FrameCount>()
                .0
                .is_multiple_of(8)
        {
            let frame = Instant::now();
            app.update();
            loading.push(frame.elapsed().as_secs_f64() * 1e3);
            longest = longest.max(timer.time(device, period)?);
            let now = stats(&app);
            ensure!(
                now.failed + now.far_failed + now.streaming.damaged as usize == 0
                    && start.elapsed() < Duration::from_secs(90),
                "{view:?} never settled: {now:?}"
            );
            let busy = now.loading
                + now.waiting
                + now.far_waiting
                + now.streaming.pending
                + now.streaming.jobs
                > 0;
            calm = if busy { 0 } else { calm + 1 };
        }
        let settled = start.elapsed().as_secs_f32();
        loading.sort_by(f64::total_cmp);
        println!(
            "Loading update ms (median, p95, max) {:.3} {:.3} {:.3}",
            loading[loading.len() / 2],
            loading[loading.len() * 95 / 100],
            loading.last().unwrap()
        );
        timer.align(&mut app, device, period, sample_at, index)?;
        // Reset temporal history on the same sample of the eight-frame jitter cycle.
        app.world_mut()
            .entity_mut(camera)
            .insert(TemporalAntiAliasing::default());
        for _ in 0..16 {
            app.update();
            timer.time(device, period)?;
        }

        let (mut times, mut steps, mut updates) = (vec![], vec![], vec![]);
        let mut light_ms = vec![];
        let mut direct_ms = vec![];
        let mut sun_ms = vec![];
        for _ in 0..32 {
            // Forget the frames before this one.
            timer.forget_steps();
            let update = Instant::now();
            app.update();
            updates.push(update.elapsed().as_secs_f64() * 1000.);
            times.push(timer.time(device, period)?);
            if let Some(ms) = app
                .sub_app(RenderApp)
                .world()
                .resource::<bevy_lodlets::LodLightStats>()
                .milliseconds
            {
                light_ms.push(ms);
            }
            if let Some(ms) = app
                .sub_app(RenderApp)
                .world()
                .resource::<bevy_lodlets::LodLightStats>()
                .direct_ms
            {
                direct_ms.push(ms);
            }
            let ls = app
                .sub_app(RenderApp)
                .world()
                .resource::<bevy_lodlets::LodLightStats>();
            if let Some(ms) = ls.sun_ms {
                sun_ms.push(ms);
            }
            if app
                .world()
                .get::<bevy_lodlets::LodLighting>(camera)
                .is_some_and(|l| !l.points.is_empty())
            {
                ensure!(ls.point_ready, "the point light shader is not ready");
            }
            if app
                .world()
                .get::<bevy_lodlets::LodLighting>(camera)
                .is_some_and(|l| l.sun.is_some())
            {
                ensure!(ls.sun_ready, "the sun shader is not ready");
            }
            steps.push(timer.steps(device, period)?);
        }
        measure::frame_times(&mut times, &mut updates);
        if !light_ms.is_empty() {
            light_ms.sort_by(f32::total_cmp);
            let n = light_ms.len();
            println!(
                "Voxel lighting ms (median, p95, max) {:.3} {:.3} {:.3}",
                light_ms[n / 2],
                light_ms[n * 95 / 100],
                light_ms[n - 1]
            );
        }
        if !sun_ms.is_empty() {
            sun_ms.sort_by(f32::total_cmp);
            let n = sun_ms.len();
            println!(
                "Sun ms (median, p95, max) {:.3} {:.3} {:.3}",
                sun_ms[n / 2],
                sun_ms[n * 95 / 100],
                sun_ms[n - 1]
            );
        }
        if !direct_ms.is_empty() {
            direct_ms.sort_by(f32::total_cmp);
            let n = direct_ms.len();
            let ls = app
                .sub_app(RenderApp)
                .world()
                .resource::<bevy_lodlets::LodLightStats>();
            println!(
                "Direct lighting ms (median, p95, max) {:.3} {:.3} {:.3} pixels {} rays {}",
                direct_ms[n / 2],
                direct_ms[n * 95 / 100],
                direct_ms[n - 1],
                ls.point_pixels,
                ls.point_rays
            );
        }
        let now = stats(&app);
        ensure!(now.missed == 0, "lists overflowed");
        println!(
            "{view:?}: {:.2} ms, settled after {settled:.2} s with at most {longest:.2} ms, {now:?}",
            times[(times.len() - 1) / 2],
        );
        measure::report_steps(&steps);
        let path = folder.join(format!("{}.png", view.name()));
        timer.capture(&mut app, device, size, &path)?;
    }
    for &replay in replays {
        let path = folder.join(format!("replay-{replay:?}.csv").to_lowercase());
        replay::run(&mut app, &timer, (device, period), replay, &path)?;
    }
    if let Some(frames) = flight {
        use std::io::Write;
        let mut file = std::fs::File::create(folder.join("flight.csv"))?;
        writeln!(
            file,
            "frame,whole_ms,model_ms,step,bytes,lists,triangles,voxel_boxes,missed,light_ms_delayed,light_rebuilds,gathering"
        )?;
        let (a, b) = (overlook(), pines());
        let size = app.world().resource::<Walk>().size;
        for frame in 0..frames {
            let t = frame as f32 / (frames - 1) as f32;
            let mix = 0.5 - 0.5 * (std::f32::consts::TAU * t).cos();
            let mut walk = app.world_mut().resource_mut::<Walk>();
            walk.survey = None;
            walk.flight = Some(if night {
                valley::approach(mix)
            } else {
                Transform {
                    translation: a.translation.lerp(b.translation, mix)
                        + Vec3::Y * mix * (1. - mix) * 16.,
                    rotation: a.rotation.slerp(b.rotation, mix),
                    ..default()
                }
            });
            timer.forget_steps();
            timer.capture(
                &mut app,
                device,
                size,
                &folder.join(format!("frame-{frame:04}.png")),
            )?;
            let ms = timer.time(device, period)?;
            let s = stats(&app);
            let ls = app
                .sub_app(RenderApp)
                .world()
                .resource::<bevy_lodlets::LodLightStats>();
            ensure!(
                s.missed == 0 && s.failed == 0,
                "missing geometry at frame {frame}"
            );
            writeln!(
                file,
                "{frame},{ms:.4},{},{},{},{},{},{},{},{},{},{}",
                s.timing
                    .measured_ms
                    .map_or(String::new(), |m| m.to_string()),
                s.timing.step,
                s.memory.total(),
                s.list_bytes,
                s.camera_triangles,
                s.camera_voxels,
                s.missed,
                ls.milliseconds.map_or(String::new(), |t| t.to_string()),
                ls.rebuilt,
                ls.gathering
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[path = "controls.rs"]
    mod controls;

    fn walk() -> Walk {
        Walk {
            camera: Entity::PLACEHOLDER,
            size: UVec2::new(1600, 900),
            phase: 0.5,
            paused: true,
            voxels: false,
            show_text: true,
            flight: None,
            survey: None,
            preset: Survey::new(0.6, 48., -53.).unwrap(),
        }
    }

    /// Runs the controls for a twentieth of a second with these keys newly pressed.
    fn press(world: &mut World, codes: &[KeyCode]) {
        let mut keys = ButtonInput::default();
        codes.iter().for_each(|&code| keys.press(code));
        world.insert_resource(keys);
        world.run_system_cached(switch).unwrap();
        world.run_system_cached(travel).unwrap();
    }

    #[test]
    fn sharpen_defaults_to_off_and_accepts_long_and_instant_ramps() {
        let initial = Args::parse_from(["ridge"]).sharpen.settings();
        assert_eq!(initial, bevy_lodlets::LodSharpen::default());
        assert!(Args::try_parse_from(["ridge", "--sharpen-extra-percent", "101"]).is_err());
        for ramp in ["0", "20000"] {
            let configured = Args::parse_from([
                "ridge",
                "--target-ms",
                "16",
                "--sharpen",
                "--sharpen-extra-percent",
                "25",
                "--sharpen-delay-ms",
                "750",
                "--sharpen-ramp-ms",
                ramp,
            ])
            .sharpen
            .settings();
            assert!(configured.enabled);
            assert_eq!(configured.extra_percent, 25);
            assert_eq!(configured.delay, Duration::from_millis(750));
            assert_eq!(
                configured.ramp,
                Duration::from_millis(ramp.parse().unwrap())
            );
        }
    }

    #[test]
    fn sizes_need_a_width_and_a_height() {
        assert_eq!(size("1920x1080"), Ok(UVec2::new(1920, 1080)));
        for wrong in [
            "1920",
            "0x1080",
            "1920x",
            "9000x1080",
            "-1x5",
            "1920x1080x2",
        ] {
            assert!(size(wrong).is_err(), "{wrong}");
        }
    }

    #[test]
    fn every_view_can_be_reached_and_left_with_the_keyboard() {
        use KeyCode::*;
        let mut world = World::new();
        world.init_resource::<Time<Real>>();
        let mut time = world.resource_mut::<Time<Real>>();
        time.advance_by(Duration::from_millis(50));
        world.init_resource::<ButtonInput<MouseButton>>();
        world.init_resource::<AccumulatedMouseMotion>();
        world.init_resource::<AccumulatedMouseScroll>();
        world.init_resource::<Messages<AppExit>>();
        world.init_resource::<LodQuality>();
        world.init_resource::<panel::Taken>();
        let camera = world.spawn_empty().id();
        world.insert_resource(Walk { camera, ..walk() });
        let pose = |world: &World| world.resource::<Walk>().pose();

        press(&mut world, &[KeyO, KeyV]);
        assert_eq!(pose(&world), overlook());
        assert!(world.resource::<Walk>().voxels);

        press(&mut world, &[KeyW]);
        let ahead = (pose(&world).translation - overlook().translation).normalize();
        assert!(ahead.dot(*overlook().forward()) > 0.999);

        press(&mut world, &[KeyF]);
        let far = world.resource::<Walk>().preset.pose(900.);
        assert!(far.to_matrix().abs_diff_eq(pose(&world).to_matrix(), 1e-3));
        press(&mut world, &[KeyW]);
        assert!(world.resource::<Walk>().survey.unwrap().ppm > 0.6);

        press(&mut world, &[KeyR, KeyV]);
        assert_eq!(pose(&world), trail::view(0.5));
        assert!(!world.resource::<Walk>().voxels);
        press(&mut world, &[ArrowLeft]);
        assert!(world.resource::<Walk>().position() < 0.5);

        // The panel uses the same keys while one of its sliders or buttons has focus.
        world.resource_mut::<panel::Taken>().keys = true;
        let before = (pose(&world), world.resource::<Walk>().paused);
        press(&mut world, &[ArrowLeft, Space]);
        assert_eq!((pose(&world), world.resource::<Walk>().paused), before);

        world.resource_mut::<panel::Taken>().typing = true;
        press(&mut world, &[Digit4, KeyW, KeyH, Escape]);
        assert_eq!(pose(&world), before.0);
        assert!(*world.resource::<LodQuality>() == LodQuality::MAX);
        assert!(world.resource::<Walk>().show_text);
        assert!(world.resource::<Messages<AppExit>>().is_empty());
        world.resource_mut::<panel::Taken>().typing = false;

        // A drag that starts on the panel doesn't turn the camera.
        world.resource_mut::<AccumulatedMouseMotion>().delta = Vec2::new(40., 0.);
        let mut buttons = world.resource_mut::<ButtonInput<MouseButton>>();
        buttons.press(MouseButton::Left);
        world.resource_mut::<panel::Taken>().drag = true;
        press(&mut world, &[]);
        assert_eq!(pose(&world), before.0);
        world.resource_mut::<panel::Taken>().drag = false;
        press(&mut world, &[]);
        assert_ne!(pose(&world), before.0);
    }

    #[test]
    fn the_walk_turns_around_at_the_end() {
        let at = |phase| Walk { phase, ..walk() }.position();
        assert_eq!([at(0.), at(0.25), at(1.), at(1.75)], [0., 0.25, 1., 0.25]);
    }

    #[test]
    fn flying_never_goes_below_the_ground() {
        let down = fly(trail::view(0.5), Vec3::new(0., -50., 0.), Vec2::ZERO).translation;
        assert!(down.y > terrain::height(down.x, -down.z));
    }

    #[test]
    fn views_are_read_from_text() {
        assert_eq!("0.25".parse(), Ok(View::Trail(0.25)));
        assert_eq!("pines".parse(), Ok(View::Pines));
        assert!("1.5".parse::<View>().is_err());
        assert!("NaN".parse::<View>().is_err());
    }
}
