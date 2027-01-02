//! Show three tree species and changing seasons with one tree model.
//!
//! Each copy stores its species and leaf brightness in `LodModel::custom`. The shader in
//! `recolor.wgsl` looks up the autumn tint for that species. Up close, only leaves change colour.
//! At a distance, each far mesh blends leaves and wood, so the tint applies to both.
//!
//! ```sh
//! cargo run --release --example autumn
//! cargo run --release --example autumn -- --capture pictures
//! ```
//!
//! Hold A for autumn, W for snow or S for summer. Use the up arrow to move closer and the down
//! arrow to move away.
#[allow(dead_code)]
#[path = "../common/measure.rs"]
mod measure;

#[path = "../model/grow.rs"]
mod grow;
#[allow(dead_code)]
#[path = "../model/sample.rs"]
mod sample;

use anyhow::{Result, ensure};
use bevy::{
    anti_alias::taa::TemporalAntiAliasing,
    app::PluginsState,
    camera::{Hdr, RenderTarget},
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
use bevy_lodlets::{
    LodColorPlugin, LodColorTable, LodCombinedData, LodCopy, LodFarGroup, LodFarMember, LodModel,
    LodModelAsset, LodModelStats, LodletsPlugin, lodlets_camera,
};
use clap::Parser;
use lodlets::ModelPlan;
use lodlets_wgpu::ModelBaker;
use std::{
    f32::consts::TAU,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

const SIZE: UVec2 = UVec2::new(1920, 1080);
/// Autumn tints for maple, birch and oak. Each scales the red, green and blue channels of the
/// leaves in linear RGB.
const SPECIES: [Vec3; 3] = [
    Vec3::new(7., 0.35, 0.8),
    Vec3::new(8.5, 1.9, 0.6),
    Vec3::new(3.5, 0.6, 0.9),
];
/// Distance between trees.
const SPACING: f32 = 2.4;
/// Trees along one edge of a block. Each species in the block gets a separate far mesh.
const BLOCK: u32 = 8;

#[derive(Parser, Resource, Clone)]
struct Args {
    /// Number of trees per side of the square forest.
    #[arg(long, default_value_t = 48, value_parser = clap::value_parser!(u32).range(1..=256))]
    copies: u32,
    /// Save PNG images in this directory without opening a window.
    #[arg(long)]
    capture: Option<PathBuf>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let colors = LodColorPlugin::new(include_str!("recolor.wgsl")).with_material("Leaf", 1);
    let mut app = App::new();
    app.insert_resource(DefaultOpaqueRendererMethod::deferred())
        .insert_resource(ClearColor(Color::srgb(0.76, 0.84, 0.91)))
        .insert_resource(args.clone())
        .insert_resource(table(1., 0.))
        .insert_resource(LodCombinedData::new(combine))
        .add_systems(Startup, start);
    if let Some(dir) = &args.capture {
        return capture(app, colors, dir);
    }
    let exit = app
        .add_plugins((DefaultPlugins, LodletsPlugin, colors))
        .add_systems(Update, (seasons, zoom))
        .run();
    ensure!(exit.is_success(), "the example stopped because of an error");
    Ok(())
}

/// Stores autumn and snow levels in row zero, followed by one tint per species.
fn table(autumn: f32, snow: f32) -> LodColorTable {
    let season = Vec4::new(autumn, snow, 0., 0.);
    let species = SPECIES.map(|color| color.extend(0.));
    LodColorTable([season].into_iter().chain(species).collect())
}

/// Keeps the species shared by all trees in this far mesh and averages their brightness.
fn combine(copies: &[LodCopy]) -> [u32; 4] {
    let bright = copies.iter().map(|copy| f32::from_bits(copy.custom[1]));
    let bright = bright.sum::<f32>() / copies.len() as f32;
    [copies[0].custom[0], bright.to_bits(), 0, 0]
}

/// Generates repeatable values from 0 up to, but excluding, 1.
fn random(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    (*state >> 8) as f32 / (1 << 24) as f32
}

/// Builds one tree model and places copies throughout the forest.
fn start(
    mut commands: Commands,
    args: Res<Args>,
    (device, queue): (Res<RenderDevice>, Res<RenderQueue>),
    mut models: ResMut<Assets<LodModelAsset>>,
    (mut meshes, mut materials): (ResMut<Assets<Mesh>>, ResMut<Assets<StandardMaterial>>),
) -> Result<(), BevyError> {
    let device = device.wgpu_device();
    let baker = ModelBaker::new(device, &queue)?;
    let source = baker.importer().start(grow::tree(device, &queue)?)?;
    let source = source.finish()?;
    let config = grow::config();
    let plan = ModelPlan::new(&source.scene, &config)?;
    let tree = models.add(baker.bake(&source, &plan, &config)?);

    // Group trees by block and species so each far mesh can use a single autumn tint.
    let blocks = args.copies.div_ceil(BLOCK);
    let groups = (0..blocks * blocks * SPECIES.len() as u32)
        .map(|_| commands.spawn(LodFarGroup::new(0.3)).id());
    let groups: Vec<_> = groups.collect();

    let mut state = 11;
    for i in 0..args.copies * args.copies {
        let (x, z) = (i % args.copies, i / args.copies);
        let species = ((random(&mut state) * SPECIES.len() as f32) as u32).min(2);
        let bright = 0.7 + 0.6 * random(&mut state);
        let mut shift = || 0.8 * (random(&mut state) - 0.5);
        let at = Vec3::new(
            x as f32 - 0.5 * (args.copies - 1) as f32 + shift(),
            0.,
            -(z as f32) + shift(),
        );
        let turn = Quat::from_rotation_y(TAU * random(&mut state));
        let size = 0.8 + 0.4 * random(&mut state);
        let group = (z / BLOCK * blocks + x / BLOCK) * SPECIES.len() as u32 + species;
        commands.spawn((
            LodModel {
                custom: [species, bright.to_bits(), 0, 0],
                ..LodModel::new(tree.clone())
            },
            LodFarMember(groups[group as usize]),
            Transform::from_translation(SPACING * at)
                .with_rotation(turn)
                .with_scale(Vec3::splat(size)),
        ));
    }

    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(2000., 2000.))),
        MeshMaterial3d(materials.add(Color::srgb(0.38, 0.36, 0.24))),
    ));
    commands.spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(-1., 1.5, 1.).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((
        lodlets_camera(),
        Hdr,
        TemporalAntiAliasing::default(),
        view(6.),
    ));
    Ok(())
}

/// Positions the camera `distance` units in front of the first row, raising it as it moves back.
fn view(distance: f32) -> Transform {
    let eye = Vec3::new(0., 1.5 + 0.35 * distance, distance);
    Transform::from_translation(eye).looking_at(Vec3::new(0., 1.2, -12.), Vec3::Y)
}

fn seasons(keys: Res<ButtonInput<KeyCode>>, time: Res<Time>, mut table: ResMut<LodColorTable>) {
    let held = |key| f32::from(keys.pressed(key));
    let [autumn, snow, summer] = [KeyCode::KeyA, KeyCode::KeyW, KeyCode::KeyS].map(held);
    if autumn + snow + summer == 0. {
        return;
    }
    let change = Vec2::new(autumn - summer, snow - summer - autumn) * time.delta_secs();
    let season = &mut table.0[0];
    *season = (*season + change.extend(0.).extend(0.)).clamp(Vec4::ZERO, Vec4::ONE);
}

fn zoom(
    keys: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    mut camera: Single<&mut Transform, With<Camera3d>>,
    mut distance: Local<Option<f32>>,
) {
    let way =
        f32::from(keys.pressed(KeyCode::ArrowDown)) - f32::from(keys.pressed(KeyCode::ArrowUp));
    let distance = distance.get_or_insert(6.);
    *distance = (*distance * (way * time.delta_secs()).exp()).clamp(2., 600.);
    **camera = view(*distance);
}

/// Saves a PNG for each season at each camera distance.
fn capture(mut app: App, colors: LodColorPlugin, dir: &Path) -> Result<()> {
    let plugins = DefaultPlugins
        .set(RenderPlugin {
            synchronous_pipeline_compilation: true,
            ..default()
        })
        .set(WindowPlugin {
            primary_window: None,
            exit_condition: ExitCondition::DontExit,
            ..default()
        })
        .disable::<WinitPlugin>()
        .disable::<PipelinedRenderingPlugin>();
    app.add_plugins((plugins, LodletsPlugin, colors));
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();
    app.update();

    // Draw to an image instead of a window.
    let device = app.world().resource::<RenderDevice>().clone();
    let device = device.wgpu_device();
    let timer = measure::Timer::install(&mut app, device, false)?;
    let world = app.world_mut();
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let target = Image::new_target_texture(SIZE.x, SIZE.y, format, None);
    let target = world.resource_mut::<Assets<Image>>().add(target);
    let mut cameras = world.query_filtered::<Entity, With<Camera3d>>();
    let camera = cameras.single(world)?;
    world
        .entity_mut(camera)
        .insert(RenderTarget::Image(target.into()));
    std::fs::create_dir_all(dir)?;

    for distance in [6., 40., 300.] {
        for (name, autumn, snow) in [("summer", 0., 0.), ("autumn", 1., 0.), ("winter", 1., 1.)] {
            app.insert_resource(table(autumn, snow));
            let history = TemporalAntiAliasing::default();
            let mut own = app.world_mut().entity_mut(camera);
            own.insert((view(distance), history));
            settle(&mut app, device)?;
            let path = dir.join(format!("{name}-{distance}.png"));
            timer.capture(&mut app, device, SIZE, &path)?;
            println!("Saved {}", path.display());
        }
    }
    Ok(())
}

/// Waits for 32 consecutive frames with a ready model and no pending models, far meshes or
/// streaming jobs.
fn settle(app: &mut App, device: &wgpu::Device) -> Result<()> {
    let start = Instant::now();
    let mut calm = 0;
    while calm < 32 {
        app.update();
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let stats = *app.sub_app(RenderApp).world().resource::<LodModelStats>();
        let done = stats.ready > 0
            && stats.waiting == 0
            && stats.far_waiting == 0
            && stats.streaming.jobs == 0;
        calm = if done { calm + 1 } else { 0 };
        ensure!(
            stats.failed == 0
                && stats.far_failed == 0
                && start.elapsed() < Duration::from_secs(120),
            "the forest never appeared {stats:?}"
        );
    }
    Ok(())
}
