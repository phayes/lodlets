//! Checks how lighting and models share the GPU memory budget and verifies that
//! freeing unused lighting data leaves the test image unchanged.
use super::*;
use bevy::{pbr::deferred::SkipDeferredLighting, render::sync_world::RenderEntity};
use bevy_lodlets::{LodBudget, LodLightMemory, LodLightStats, LodLighting, LodPointLight, LodSun};
use lodlets::{
    lighting::{Field, LightCopy, Sample},
    voxels::Grid,
};
use lodlets_wgpu::lighting::LightScene;
use std::sync::Arc;

const MIB: u64 = 1 << 20;

/// Width, height and thickness of the light blocker in grid cells.
const SLAB: UVec3 = UVec3::new(24, 24, 4);

/// Which combination of sky occlusion and sun shadows to test.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Effects {
    sky: bool,
    sun: bool,
}

const NEITHER: Effects = effects(false, false);
const SKY: Effects = effects(true, false);
const SUN: Effects = effects(false, true);
const BOTH: Effects = effects(true, true);

const fn effects(sky: bool, sun: bool) -> Effects {
    Effects { sky, sun }
}

impl Effects {
    /// Sets up the chosen effects for the test camera at (0, 0, 5).
    fn lighting(self, scene: &Arc<LightScene>) -> LodLighting {
        let mut lighting = LodLighting::new(scene.clone());
        lighting.edge = 0.25;
        lighting.sky = if self.sky { 1. } else { 0. };
        lighting.sun = self.sun.then(|| LodSun {
            direction: Vec3::new(0.5, 0.5, 1.),
            near: 2.5,
            far: 12.,
            half_resolution: false,
        });
        lighting
    }

    /// Calculates the expected GPU memory use for one camera from the grid and image formats.
    fn bytes(self, size: UVec2) -> LodLightMemory {
        let pixels = u64::from(size.x) * u64::from(size.y);
        let any = u64::from(self != NEITHER);
        let [sky, sun] = [self.sky, self.sun].map(u64::from);
        LodLightMemory {
            // Each occupied cell stores a four-byte index and a four-byte depth.
            sources: any * u64::from(SLAB.element_product()) * 8,
            // The four grids use four bytes per cell plus 80 bytes total for their positions.
            grids: any * (4 * 96 * 96 * 96 * 4 + 80),
            probes: sky * 40 * 20 * 40 * 32,
            scratch: sky * pixels * 16,
            shadows: sun * pixels * 8,
            unused: 0,
        }
    }
}

fn times(own: LodLightMemory, count: u64) -> LodLightMemory {
    LodLightMemory {
        sources: own.sources * count,
        grids: own.grids * count,
        probes: own.probes * count,
        scratch: own.scratch * count,
        shadows: own.shadows * count,
        unused: own.unused * count,
    }
}

/// Blocks light between the camera and the origin without drawing the slab itself.
fn slab() -> Result<Arc<LightScene>> {
    let grid = Grid {
        lower: Vec3::new(-3., -3., 1.),
        dims: SLAB,
        edge: 0.25,
    };
    let cells = (0..grid.cells())
        .map(|index| Sample { index, depth: 8. })
        .collect();
    let copy = LightCopy::new(vec![Field::new(grid, cells)?])?;
    let mut scene = LightScene::default();
    scene.add(copy.into(), [Mat4::IDENTITY])?;
    Ok(scene.into())
}

/// Allows checks to set GPU memory limits below 256 MiB.
fn limit(check: &mut Check, memory_bytes: Option<u64>) {
    check.app.insert_resource(LodModelSettings {
        budget: LodBudget {
            memory_bytes,
            tiny_memory_for_checks: true,
            ..default()
        },
        ..default()
    });
}

fn run(check: &mut Check, frames: usize) -> Result<()> {
    for _ in 0..frames {
        check.app.update();
    }
    // Read back the image so the GPU finishes this batch before the next one starts.
    check.read()?;
    let errors = Errors::take();
    ensure!(errors.is_empty(), "lighting errors: {errors:?}");
    Ok(())
}

fn camera(check: &mut Check, size: UVec2) -> Entity {
    let world = check.app.world_mut();
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let image = Image::new_target_texture(size.x, size.y, format, None);
    let image = world.resource_mut::<Assets<Image>>().add(image);
    let bundle = (
        Camera3d::default(),
        Hdr,
        Msaa::Off,
        RenderTarget::Image(image.into()),
        (
            DepthPrepass,
            DeferredPrepass,
            MotionVectorPrepass,
            NormalPrepass,
        ),
        Transform::from_xyz(0., 0., 5.),
    );
    world.spawn(bundle).id()
}

fn light(check: &mut Check, cameras: &[Entity], lighting: &LodLighting) {
    for &camera in cameras {
        let mut camera = check.app.world_mut().entity_mut(camera);
        camera.insert(lighting.clone());
    }
}

fn expect(check: &Check, title: &str, expected: LodLightMemory) -> Result<()> {
    let stats = check.stats();
    let own = stats.memory.lighting;
    ensure!(own == expected, "{title}: {own:?}, not {expected:?}");
    Ok(())
}

/// Checks reported memory as cameras switch effects at 1080p and 4K.
fn totals(check: &mut Check, scene: &Arc<LightScene>) -> Result<()> {
    for size in [UVec2::new(1920, 1080), UVec2::new(3840, 2160)] {
        for count in [1, 2] {
            // Compare no limit, a generous limit, a budget 1 MiB short of both effects
            // and a one-byte budget.
            limit(check, None);
            run(check, 3)?;
            let other = check.stats().memory.total();
            let both = times(BOTH.bytes(size), count).total();
            for budget in [None, Some(1 << 40), Some(both + other - MIB), Some(1)] {
                limit(check, budget);
                let cameras: Vec<_> = (0..count).map(|_| camera(check, size)).collect();
                let mut kept = NEITHER;
                for effects in [SKY, SUN, BOTH, NEITHER, BOTH, SKY, NEITHER, SUN].repeat(2) {
                    light(check, &cameras, &effects.lighting(scene));
                    run(check, 3)?;

                    // Expect cached lighting data to stay until the total goes over budget.
                    kept.sky |= effects.sky;
                    kept.sun |= effects.sun;
                    let needed = times(effects.bytes(size), count);
                    let mut expected = times(kept.bytes(size), count);
                    let stats = check.stats();
                    let others = stats.memory.total() - stats.memory.lighting.total();
                    if budget.is_some_and(|limit| expected.total() + others > limit) {
                        (kept, expected) = (effects, needed);
                    }
                    expected.unused = expected.total() - needed.total();
                    let title = format!("{count} at {size}, {budget:?}, {effects:?}");
                    expect(check, &title, expected)?;
                }
                for camera in cameras {
                    check.app.world_mut().despawn(camera);
                }
                run(check, 2)?;
                expect(check, "without cameras", default())?;
            }
            println!(
                "  {count} at {size}: sky {:.1}, sun {:.1}, both {:.1} MiB",
                times(SKY.bytes(size), count).total() as f64 / MIB as f64,
                times(SUN.bytes(size), count).total() as f64 / MIB as f64,
                both as f64 / MIB as f64,
            );
        }
    }
    Ok(())
}

/// Checks that LODlets raises only limits below 256 MiB and leaves `None` unlimited.
fn minimum(check: &mut Check, scene: &Arc<LightScene>) -> Result<()> {
    let least = LodBudget::LEAST_MEMORY;
    let size = UVec2::new(1920, 1080);
    let view = camera(check, size);
    for (asked, used) in [
        (Some(0), Some(least)),
        (Some(least - 1), Some(least)),
        (Some(least), Some(least)),
        (Some(least + 1), Some(least + 1)),
        (None, None),
    ] {
        limit(check, asked);
        let mut settings = check.app.world_mut().resource_mut::<LodModelSettings>();
        settings.budget.tiny_memory_for_checks = false;

        // Both effects fit within 256 MiB, so their data should stay cached when disabled.
        for effects in [BOTH, NEITHER] {
            light(check, &[view], &effects.lighting(scene));
            run(check, 3)?;
        }
        let stats = check.stats();
        ensure!(
            stats.memory_limit == used,
            "{asked:?} became {:?}",
            stats.memory_limit
        );
        let mut kept = BOTH.bytes(size);
        kept.unused = kept.total();
        expect(check, &format!("unused lighting with {asked:?}"), kept)?;
    }
    check.app.world_mut().despawn(view);
    run(check, 2)
}

/// Checks memory use as the camera changes size, lighting settings and activity.
fn changes(check: &mut Check, scene: &Arc<LightScene>) -> Result<()> {
    limit(check, None);
    let (large, small) = (UVec2::new(1920, 1080), UVec2::new(641, 361));
    let view = camera(check, large);
    let resize = |check: &mut Check, size: UVec2| {
        let viewport = bevy::camera::Viewport {
            physical_size: size,
            ..default()
        };
        let mut camera = check.app.world_mut().get_mut::<Camera>(view).unwrap();
        camera.viewport = Some(viewport);
    };
    light(check, &[view], &BOTH.lighting(scene));
    run(check, 3)?;
    expect(check, "before resizing", BOTH.bytes(large))?;
    resize(check, small);
    run(check, 3)?;
    expect(check, "after resizing", BOTH.bytes(small))?;

    // Resizing should discard images that no longer fit, even with both effects off.
    light(check, &[view], &NEITHER.lighting(scene));
    resize(check, large);
    run(check, 3)?;
    let mut idle = BOTH.bytes(small);
    (idle.scratch, idle.shadows) = (0, 0);
    idle.unused = idle.total();
    expect(check, "resized while off", idle)?;

    // At half resolution, 641 × 361 pixels need a 321 × 181 shadow image.
    resize(check, small);
    let mut lighting = SUN.lighting(scene);
    lighting.sun.as_mut().unwrap().half_resolution = true;
    light(check, &[view], &lighting);
    run(check, 3)?;
    let mut half = BOTH.bytes(small);
    half.scratch = 0;
    half.shadows = 321 * 181 * 8;
    half.unused = half.probes;
    expect(check, "half resolution", half)?;

    // With only point lights active, the grid and scene data should be all that remain.
    let mut lighting = NEITHER.lighting(scene);
    lighting.points.push(LodPointLight {
        position: Vec3::Z * 3.,
        power: Vec3::ONE,
        radius: 6.,
    });
    limit(check, Some(1));
    light(check, &[view], &lighting);
    run(check, 3)?;
    let mut points = SUN.bytes(small);
    points.shadows = 0;
    expect(check, "point lights", points)?;

    // Switching scenes should release the previous scene's lighting data.
    light(check, &[view], &SUN.lighting(&slab()?));
    run(check, 3)?;
    expect(check, "new scene", SUN.bytes(small))?;

    // Deactivating the camera or removing its lighting should free all its lighting data.
    limit(check, None);
    let world = check.app.world_mut();
    world.get_mut::<Camera>(view).unwrap().is_active = false;
    run(check, 2)?;
    expect(check, "inactive", default())?;
    let world = check.app.world_mut();
    world.get_mut::<Camera>(view).unwrap().is_active = true;
    run(check, 2)?;
    expect(check, "active", SUN.bytes(small))?;
    let world = check.app.world_mut();
    world.entity_mut(view).remove::<LodLighting>();
    run(check, 2)?;
    expect(check, "without lighting", default())?;
    check.app.world_mut().despawn(view);
    Ok(())
}

/// Checks that skipping Bevy's deferred lighting disables sun shadows while sky lighting and point
/// lights still work.
fn custom_lighting(check: &mut Check, scene: &Arc<LightScene>) -> Result<()> {
    limit(check, None);
    let size = UVec2::new(641, 361);
    let view = camera(check, size);
    let skip = |check: &mut Check, skip: bool| {
        let camera = check.app.world().get::<RenderEntity>(view).unwrap().id();
        let render = check.app.sub_app_mut(RenderApp).world_mut();
        let mut camera = render.entity_mut(camera);
        if skip {
            camera.insert(SkipDeferredLighting);
        } else {
            camera.remove::<SkipDeferredLighting>();
        }
    };
    // Report which effects ran last frame, in order of sky lighting, point lights and sun shadows.
    let passes = |check: &Check| {
        let render = check.app.sub_app(RenderApp).world();
        let stats = render.resource::<LodLightStats>();
        [stats.gathering, stats.point_ready, stats.sun_ready]
    };
    let mut all = BOTH.lighting(scene);
    all.points.push(LodPointLight {
        position: Vec3::Z * 3.,
        power: Vec3::ONE,
        radius: 6.,
    });
    light(check, &[view], &all);
    run(check, 3)?;
    expect(check, "Bevy's lighting", BOTH.bytes(size))?;
    ensure!(passes(check) == [true; 3], "{:?}", passes(check));

    // Keep the unused shadow image for reuse while it fits in the budget.
    skip(check, true);
    run(check, 3)?;
    let mut idle = BOTH.bytes(size);
    idle.unused = idle.shadows;
    expect(check, "custom lighting", idle)?;
    ensure!(passes(check) == [true, true, false], "{:?}", passes(check));

    // Tighten the budget to check that only active effects keep their data.
    limit(check, Some(1));
    run(check, 2)?;
    expect(check, "custom lighting, no room", SKY.bytes(size))?;
    all.sky = 0.;
    light(check, &[view], &all);
    run(check, 2)?;
    let mut points = SKY.bytes(size);
    (points.probes, points.scratch) = (0, 0);
    expect(check, "custom lighting, point lights", points)?;
    ensure!(passes(check) == [false, true, false], "{:?}", passes(check));
    light(check, &[view], &SUN.lighting(scene));
    run(check, 2)?;
    expect(check, "custom lighting, only the sun", default())?;

    // Restoring Bevy's lighting pass should bring back sun shadows.
    skip(check, false);
    run(check, 3)?;
    expect(check, "Bevy's lighting again", SUN.bytes(size))?;
    ensure!(passes(check) == [false, false, true], "{:?}", passes(check));
    check.app.world_mut().despawn(view);
    run(check, 2)
}

/// Checks that a streamed model loses detail to make room for sky lighting and regains it when sky
/// lighting turns off.
fn detail(check: &mut Check, baker: &ModelBaker, scene: &Arc<LightScene>) -> Result<()> {
    limit(check, None);
    let model = rock(12, false).bake_with(baker, &joined::settings("voxlets"))?;
    let asset = streamed::add(check, &streamed::save(baker, &model)?)?;
    drop(model);
    check.look(&joined::away(shots().remove(1), 1.3));
    let entity = streamed::spawn(check, &asset, HandoffMode::Voxels);

    // Measure memory use at full detail with lighting off. Use a generous budget so draw lists are
    // still subject to a limit.
    limit(check, Some(64 * MIB));
    check.wait()?;
    check.stream()?;
    let stats = check.stats();
    let (fine, pinned) = (stats.resident_bytes, stats.pinned_bytes);
    let others = stats.memory.total() - fine;
    let lighting = SKY.bytes(UVec2::splat(SIDE));
    ensure!(
        fine > pinned && lighting.total() > fine - pinned,
        "the model needs detail that is smaller than lighting: {stats:?}"
    );

    // Allow room for all extra detail with lighting off and half its bytes with lighting on.
    let budget = others + pinned + lighting.total() + (fine - pinned) / 2;
    limit(check, Some(budget));
    let view = check.camera;
    for effects in [NEITHER, SKY, NEITHER, SKY, NEITHER] {
        light(check, &[view], &effects.lighting(scene));
        if effects == NEITHER {
            check.stream()?;
        } else {
            run(check, 30)?;
        }
        let stats = check.stats();
        let (used, total) = (stats.resident_bytes, stats.memory.total());
        ensure!(total <= budget, "{effects:?}: {total} of {budget} bytes");
        if effects == NEITHER {
            ensure!(used == fine, "detail is missing: {used} of {fine} bytes");
            expect(check, "no lighting", default())?;
        } else {
            ensure!(
                used < fine && stats.streaming.coarse_parts > 0,
                "lighting took nothing from the model: {stats:?}"
            );
            expect(check, "lighting", lighting)?;
        }
    }
    println!(
        "  {} of {fine} model bytes are detail, next to {} for lighting",
        fine - pinned,
        lighting.total()
    );
    let world = check.app.world_mut();
    world.entity_mut(view).remove::<LodLighting>();
    world.despawn(entity);
    Ok(())
}

/// Checks that moving triangles to a larger GPU buffer preserves loaded detail
/// and cached lighting data, even when the move briefly puts memory use over budget.
fn moves(check: &mut Check, baker: &ModelBaker, scene: &Arc<LightScene>) -> Result<()> {
    let model = rock(75, false).bake_with(baker, &joined::settings("meshlets"))?;
    let file = streamed::save(baker, &model)?;
    drop(model);
    let view = check.camera;

    // With a generous budget, measure peak usage excluding temporary buffers.
    // Use that peak as the second budget. Limit copying so the move spans several frames.
    let mut budget = 1 << 30;
    for tight in [false, true] {
        limit(check, Some(budget));
        let mut settings = check.app.world_mut().resource_mut::<LodModelSettings>();
        settings.streaming.upload_bytes = 256 << 10;
        let opened = bevy::tasks::block_on(ModelFile::open(file.clone()))?;
        let asset = LodModelAsset::from(opened).with_residency(bevy_lodlets::LodResidency::Stream);
        let asset = check.add(asset);
        check.look(&joined::away(shots().remove(1), 1.3));
        let entity = streamed::spawn(check, &asset, HandoffMode::Mesh);
        let world = check.app.world_mut();
        world.get_mut::<LodModel>(entity).unwrap().error_scale = 1e6;
        for effects in [BOTH, NEITHER] {
            light(check, &[view], &effects.lighting(scene));
            check.wait()?;
            check.stream()?;
        }
        let before = check.stats();
        let unused = before.memory.lighting.unused;
        ensure!(unused > 0, "no unused lighting: {before:?}");

        // Request more detail and check each frame until loading and copying finish.
        let world = check.app.world_mut();
        world.get_mut::<LodModel>(entity).unwrap().error_scale = 1.;
        let (mut pages, mut most, mut least, mut over) = (0, 0, 0, 0);
        let mut calm = 0;
        for _ in 0..2000 {
            check.app.update();
            check.read()?;
            let stats = check.stats();
            let streaming = stats.streaming;
            let (total, moving) = (stats.memory.total(), streaming.temporary_bytes);
            ensure!(
                stats.memory.lighting.unused == unused,
                "a move freed unused lighting: {stats:?}"
            );
            ensure!(streaming.pages_loaded >= pages, "detail was dropped");
            pages = streaming.pages_loaded;
            most = most.max(total);
            least = least.max(total - moving);
            over += usize::from(total > budget && moving > 0);
            let done = streaming.jobs == 0 && streaming.coarse_parts == 0 && moving == 0;
            calm = if done { calm + 1 } else { 0 };
            if calm == 12 {
                break;
            }
        }
        ensure!(calm == 12, "the triangles never arrived");
        ensure!(
            pages > before.streaming.pages_loaded && most > least,
            "no buffer grew: {most} and {least} bytes, {:?}",
            [before.streaming, check.stats().streaming]
        );
        ensure!(
            (over > 0) == tight,
            "{over} frames over a budget of {budget}"
        );
        budget = least;

        let world = check.app.world_mut();
        world.entity_mut(view).remove::<LodLighting>();
        world.despawn(entity);
        joined::remove(check, &asset);
        run(check, 6)?;
    }
    println!("  Growing triangle buffers keep unused lighting and loaded detail.");
    Ok(())
}

/// Compares each combination of effects with its reference image under two budgets.
fn images(check: &mut Check, baker: &ModelBaker, scene: &Arc<LightScene>) -> Result<()> {
    limit(check, None);
    let asset = rock(8, false).bake(baker)?;
    let asset = check.add(asset);
    let mut shot = shots().swap_remove(0);
    shot.camera = Transform::from_xyz(0., 0., 5.).looking_at(Vec3::ZERO, Vec3::Y);
    check.look(&shot);
    let world = check.app.world_mut();
    let model = world.spawn(LodModel::new(asset)).id();
    // Sky occlusion only darkens ambient light, so use enough of it to measure.
    let mut ambient = world.resource_mut::<GlobalAmbientLight>();
    let brightness = std::mem::replace(&mut ambient.brightness, 5000.);
    check.wait()?;

    let view = check.camera;
    let picture = |check: &mut Check, effects: Effects| -> Result<_> {
        light(check, &[view], &effects.lighting(scene));
        // Allow at least eight frames for the sky visibility samples to settle.
        run(check, 12)?;
        check.probe.lit(check.device.wgpu_device())
    };
    let apart = |a: &[[f32; 4]], b: &[[f32; 4]]| {
        let pairs = a.iter().flatten().zip(b.iter().flatten());
        pairs.map(|(a, b)| (a - b).abs()).fold(0., f32::max)
    };
    let all = [NEITHER, SKY, SUN, BOTH];
    let mut plain = vec![];
    for effects in all {
        plain.push(picture(check, effects)?);
    }
    for (i, a) in plain.iter().enumerate() {
        for b in &plain[..i] {
            let most = apart(a, b);
            ensure!(most > 0.01, "an effect does nothing: {most}");
        }
    }

    // Switch effects in a different order and check that each image matches its reference
    // whether the renderer keeps or frees unused lighting data.
    for budget in [None, Some(1)] {
        limit(check, budget);
        for i in [3, 1, 3, 2, 0, 2, 1, 0, 3] {
            let most = apart(&picture(check, all[i])?, &plain[i]);
            ensure!(
                most < 0.001,
                "{:?} with {budget:?}: the image changed by {most}",
                all[i]
            );
            let stats = check.stats();
            let unused = stats.memory.lighting.unused;
            ensure!(stats.missed == 0 && stats.waiting == 0 && stats.draws > 0);
            if let Some(limit) = budget {
                ensure!(stats.memory.over(limit) > 0 && unused == 0, "{stats:?}");
            } else {
                ensure!((unused == 0) == (i == 3), "{stats:?}");
            }
        }
    }
    let world = check.app.world_mut();
    world.entity_mut(view).remove::<LodLighting>();
    world.resource_mut::<GlobalAmbientLight>().brightness = brightness;
    world.despawn(model);
    Ok(())
}

pub(super) fn verify(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let scene = slab()?;
    totals(check, &scene)?;
    minimum(check, &scene)?;
    changes(check, &scene)?;
    custom_lighting(check, &scene)?;
    detail(check, baker, &scene)?;
    moves(check, baker, &scene)?;
    images(check, baker, &scene)?;
    limit(check, None);
    run(check, 2)?;
    println!("Lighting shares the memory budget, and images stay the same without room for it.");
    Ok(())
}
