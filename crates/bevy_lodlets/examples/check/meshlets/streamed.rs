//! Checks models whose voxels are still in a file, or don't fit in memory.
use super::{
    joined::{away, film, owners, settings, share},
    *,
};
use bevy_lodlets::{LodStreamStats, LodStreaming};
use file::{File, Mode};
use std::sync::Arc;

#[allow(dead_code)]
#[path = "../../../../lodlets_wgpu/tests/native/file.rs"]
mod file;

const POSE: [Transform; 1] = [Transform::IDENTITY];

/// Saves a model and opens the file again, without its finer voxels.
pub(super) fn save(baker: &ModelBaker, model: &GpuModel) -> Result<Arc<File>> {
    let bytes = baker.read(model, [7; 16])?.to_bytes()?;
    Ok(File::new(bytes))
}

pub(super) fn add(check: &mut Check, file: &Arc<File>) -> Result<Handle<LodModelAsset>> {
    let model = ModelFile::open(file.clone());
    Ok(check.add(bevy::tasks::block_on(model)?))
}

fn limit(check: &mut Check, memory_bytes: u64) {
    let streaming = LodStreaming {
        memory_bytes,
        ..default()
    };
    check.app.insert_resource(LodModelSettings {
        streaming,
        ..default()
    });
}

fn covered(image: &Pixels) -> usize {
    image.iter().filter(|p| p[0] != 0).count()
}

/// Spawns a model that stays in place.
pub(super) fn spawn(check: &mut Check, asset: &Handle<LodModelAsset>, mode: HandoffMode) -> Entity {
    let mut model = LodModel::new(asset.clone());
    (model.seed, model.mode) = (Some(5), mode);
    check.app.world_mut().spawn(model).id()
}

/// Sets the streaming budget to zero and waits for earlier loads to finish.
/// Returns the memory baseline for the next check.
fn settled(check: &mut Check) -> Result<LodModelStats> {
    limit(check, 0);
    until(check, "earlier loads", |s| s.jobs == 0)?;
    // Allow six frames for the app to release unused models.
    for _ in 0..6 {
        check.app.update();
        check.read()?;
    }
    Ok(check.stats())
}

/// Draws a few frames and returns the last one.
fn still(check: &mut Check) -> Result<Pixels> {
    check.wait()?;
    for _ in 0..6 {
        check.app.update();
        check.read()?;
    }
    check.read()
}

fn until(check: &mut Check, name: &str, done: impl Fn(&LodStreamStats) -> bool) -> Result<()> {
    let start = Instant::now();
    loop {
        check.app.update();
        check.read()?;
        let stats = check.stats();
        if done(&stats.streaming) {
            return Ok(());
        }
        let waited = start.elapsed();
        ensure!(waited < Duration::from_secs(20), "{name}: {stats:?}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

pub(super) fn verify(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let settings = *check.app.world().resource::<LodDrawSettings>();
    let mut own = check.app.world_mut().resource_mut::<LodDrawSettings>();
    own.sampling = LodSampling::Instance;
    textures(check, baker)?;
    memory(check, baker)?;
    shadows(check, baker)?;
    replaced(check, baker)?;
    cameras(check, baker)?;
    layouts(check, baker)?;
    removed(check, baker)?;
    check.app.insert_resource(settings);
    Ok(())
}

/// Without memory for finer voxels, models switch at the same distance as always and use
/// coarser ones. With enough memory they look the same as fully loaded models.
fn memory(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let subject = rock(12, false);
    let model = subject.bake_with(baker, &settings("meshlets, voxlets"))?;
    let field = model.voxels[0].as_ref().unwrap();
    let bounds = field.profile.occupied_bounds(0).unwrap();
    let edge = field.levels[0].grid.edge;
    // The loaded model keeps everything, and the two files only their coarsest voxels.
    let all: u64 = field.levels.iter().map(|level| level.buffer.size()).sum();
    let coarsest = {
        let file = baker.read(&model, [7; 16])?;
        let voxels = file.voxels()[0].as_ref().unwrap();
        4 * voxels.levels()[2].words().unwrap().len() as u64
    };
    // Count the extra copy of each model's coarsest voxels kept for far meshes.
    let copies = field.levels[2].buffer.size() + 2 * coarsest;
    // Both the runtime bake and the file with triangles have a single inline
    // mesh. Count the drawing buffers, including one order word per group.
    let [lod] = model.lods.as_slice() else {
        unreachable!()
    };
    let lists = &lod.meshlets;
    let h = &lists.hierarchy;
    let tables = size_of_val(h.groups.as_slice())
        + h.groups.len() * size_of::<u32>()
        + size_of_val(h.meshlets.as_slice())
        + size_of_val(h.bounds.as_slice());
    let triangles =
        tables as u64 + lod.vertices.size() + lists.vertices.size() + lists.triangles.size();
    let base = settled(check)?;
    let least = base.resident_bytes + all + 2 * coarsest + copies + 2 * triangles;
    let file = save(baker, &model)?;
    let full = check.add(model);
    let both = add(check, &file)?;
    let only = subject.bake_with(baker, &settings("voxlets"))?;
    let only = add(check, &save(baker, &only)?)?;

    let modes = [HandoffMode::Mesh, HandoffMode::Voxels, HandoffMode::Auto];
    let mut counts = [0; 2];
    for distance in [1.3, 2.7, 2.95, 3.2, 5.5, 9.] {
        let shot = away(shots().remove(1), distance);
        check.look(&shot);
        let expected = modes.map(|mode| film(check, &full, &POSE, mode));
        let [Ok(mesh), Ok(voxels), Ok(mixed)] = expected else {
            anyhow::bail!("the loaded model can't be drawn");
        };

        limit(check, 0);
        let coarse = film(check, &both, &POSE, HandoffMode::Voxels)?;
        ensure!(
            10 * covered(&coarse) >= 9 * covered(&voxels),
            "holes at {distance}"
        );
        ensure!(
            coarse != voxels || distance > 5.,
            "{distance}: all voxels are loaded"
        );
        let image = film(check, &both, &POSE, HandoffMode::Auto)?;
        let share = share(&shot, POSE[0], bounds, edge);
        let title = format!("coarse voxels at {distance}");
        for (words, shadow) in [(0..4, false), (8..16, false), (4..5, true)] {
            let own = owners([&mesh, &coarse, &image], share, 0, words, &title)?;
            if !shadow {
                counts = [counts[0] + own[0], counts[1] + own[1]];
            }
        }
        let alone = film(check, &only, &POSE, HandoffMode::Auto)?;
        ensure!(alone == coarse, "{distance}: a part with only voxels");
        let stats = check.stats();
        ensure!(
            stats.streaming.triangle_bytes == base.streaming.triangle_bytes + 2 * triangles,
            "{distance}: expected {triangles} bytes per mesh, {stats:?}"
        );
        let used = stats.resident_bytes;
        ensure!(used == least, "{distance}: {used} bytes instead of {least}");

        limit(check, LodStreaming::default().memory_bytes);
        check.streams = true;
        for (mode, expected) in modes.into_iter().zip([mesh, voxels, mixed]) {
            let image = film(check, &both, &POSE, mode)?;
            ensure!(image == expected, "{mode:?} at {distance}: not all loaded");
        }
        check.streams = false;
    }
    ensure!(counts.iter().all(|&n| n > 5000), "{counts:?}");
    println!("Models switch at the same distance whether or not their voxels fit in memory.");
    Ok(())
}

/// Stored shadows must be drawn again when finer voxels arrive.
fn shadows(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let model = rock(12, false).bake_with(baker, &settings("voxlets"))?;
    let file = save(baker, &model)?;
    let assets = [check.add(model), add(check, &file)?];
    file.set(Mode::Hold);
    let store = |check: &mut Check, shadow_cache| {
        let mut own = check.app.world_mut().resource_mut::<LodDrawSettings>();
        std::mem::replace(&mut own.shadow_cache, shadow_cache)
    };
    let before = store(check, ShadowCache::Auto);
    check.look(&away(shots().remove(1), 1.4));
    let shadow = |image: &Pixels| image.iter().map(|p| p[4]).collect::<Vec<_>>();
    let entity = spawn(check, &assets[0], HandoffMode::Auto);
    let expected = still(check)?;
    check.app.world_mut().despawn(entity);

    let entity = spawn(check, &assets[1], HandoffMode::Auto);
    let coarse = still(check)?;
    let stats = check.stats();
    ensure!(
        stats.cached_shadow_views > 0 && stats.streaming.jobs > 0,
        "{stats:?}"
    );
    ensure!(shadow(&coarse) != shadow(&expected), "nothing to redraw");
    file.set(Mode::Open);
    until(check, "shadows", |s| s.jobs == 0 && s.coarse_parts == 0)?;
    let image = still(check)?;
    let stats = check.stats();
    ensure!(stats.cached_shadow_views > 0, "{stats:?}");
    ensure!(image == expected, "the stored shadow is out of date");
    check.app.world_mut().despawn(entity);
    store(check, before);
    println!("Stored shadows change when finer voxels arrive.");
    Ok(())
}

/// A model whose asset is replaced stays until the new one can be drawn.
fn replaced(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let mut images = check.app.world_mut().resource_mut::<Assets<Image>>();
    let subjects = [card(&mut images), trunk(&mut images)?, rock(24, false)];
    let mut files = vec![];
    for subject in &subjects {
        files.push(save(
            baker,
            &subject.bake_with(baker, &settings("meshlets, voxlets"))?,
        )?);
    }
    check.look(&shots()[1]);
    // Keep only the coarsest voxels, so that each model always uses the same memory.
    limit(check, 0);
    check.app.update();
    let start = check.stats().resident_bytes;
    let mut expected = vec![];
    for file in &files {
        let asset = add(check, file)?;
        let entity = spawn(check, &asset, HandoffMode::Auto);
        expected.push((still(check)?, check.stats().resident_bytes - start));
        check.app.world_mut().despawn(entity);
        joined::remove(check, &asset);
    }

    let asset = add(check, &files[0])?;
    let entity = spawn(check, &asset, HandoffMode::Auto);
    ensure!(still(check)? == expected[0].0);
    let replace = |check: &mut Check, next: usize| -> Result<()> {
        let model = bevy::tasks::block_on(ModelFile::open(files[next].clone()))?;
        let world = check.app.world_mut();
        let mut assets = world.resource_mut::<Assets<LodModelAsset>>();
        assets.insert(asset.id(), model.into())?;
        Ok(())
    };
    for (last, passed, next) in [(0, None, 1), (1, None, 2), (2, Some(1), 0)] {
        // Replace it a second time before the first replacement is ready.
        if let Some(passed) = passed {
            replace(check, passed)?;
            check.app.update();
            ensure!(check.read()? == expected[last].0, "{next}: too early");
        }
        replace(check, next)?;
        let (mut kept, begun) = (0, Instant::now());
        loop {
            check.app.update();
            let (image, stats) = (check.read()?, check.stats());
            ensure!(stats.waiting == 0 && stats.failed == 0, "{next}: {stats:?}");
            if image == expected[next].0 {
                break;
            }
            ensure!(image == expected[last].0, "{next}: neither model is drawn");
            ensure!(begun.elapsed() < Duration::from_secs(20), "{stats:?}");
            kept += 1;
        }
        ensure!(kept > 0, "{next}: the new model was ready at once");
        ensure!(still(check)? == expected[next].0);
        let used = check.stats().resident_bytes - start;
        ensure!(used == expected[next].1, "{next}: the old voxels stayed");
    }
    check.app.world_mut().despawn(entity);
    joined::remove(check, &asset);
    limit(check, LodStreaming::default().memory_bytes);
    println!("A replaced model stays until the new one is ready.");
    Ok(())
}

/// Each of two cameras gets the voxels it needs.
fn cameras(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let model = rock(12, false).bake_with(baker, &settings("voxlets"))?;
    // Auto would preload this small rock before the near camera appeared.
    let source = save(baker, &model)?;
    let opened = bevy::tasks::block_on(ModelFile::open(source))?;
    let file =
        check.add(LodModelAsset::from(opened).with_residency(bevy_lodlets::LodResidency::Stream));
    let full = check.add(model);
    let shot = away(shots().remove(1), 9.);
    check.look(&shot);
    let auto = HandoffMode::Auto;
    let expected = film(check, &full, &POSE, auto)?;
    check.streams = true;
    ensure!(film(check, &file, &POSE, auto)? == expected, "alone");
    let alone = check.stats().streaming.loaded;

    let world = check.app.world_mut();
    let second = world.entity_mut(check.camera).clone_and_spawn();
    world.get_mut::<Camera>(second).unwrap().order = -1;
    *world.get_mut::<Transform>(second).unwrap() = away(shot, 1.4).camera;
    let image = film(check, &file, &POSE, auto)?;
    let together = check.stats().streaming.loaded;
    check.app.world_mut().despawn(second);
    check.streams = false;
    ensure!(image == expected, "the near camera changed the far one");
    ensure!(
        together > alone,
        "the near camera loaded nothing: {alone}, {together}"
    );
    println!("Two cameras each get the voxels they need.");
    Ok(())
}

/// Models with ordinary and compact voxels can share a frame.
fn layouts(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let subject = rock(12, false);
    let mut add = |compact| -> Result<_> {
        let defaults = format!("defaults: {{ lod: [voxlets], compact: {compact} }}");
        let config = format!("voxlets: {{ finest: 0.025, levels: 3 }}\n{defaults}");
        add(check, &save(baker, &subject.bake_with(baker, &config)?)?)
    };
    let assets = [add(false)?, add(true)?];
    let shot = away(shots().remove(1), 2.2);
    check.look(&shot);
    let apart = 0.45 * shot.camera.right();
    let poses = [-apart, apart].map(Transform::from_translation);
    check.streams = true;
    let mut image = |shown: &[usize]| {
        check.film(|world, parent| {
            for &i in shown {
                let mut model = LodModel::new(assets[i].clone());
                model.seed = Some(5);
                world.spawn((model, poses[i], ChildOf(parent)));
            }
        })
    };
    let alone = [image(&[0])?, image(&[1])?];
    ensure!(alone.iter().all(|image| covered(image) > 1000));
    for shown in [[0, 1], [1, 0]] {
        let together = image(&shown)?;
        for (i, pixel) in together.iter().enumerate() {
            let own = alone.each_ref().map(|image| image[i]);
            for words in [0..4, 4..5, 8..16] {
                // The models don't overlap, and empty pixels start with a zero.
                let place = words.start;
                let place = if place == 8 { 0 } else { place };
                let expected = own[usize::from(own[1][place] != 0)][words.clone()].to_vec();
                let shadow_overlap = place == 4 && own.iter().all(|p| p[4] != 0);
                ensure!(
                    pixel[words.clone()] == expected || shadow_overlap,
                    "pixel {i}: {pixel:x?} {own:x?}"
                );
            }
        }
    }
    check.streams = false;
    println!("Ordinary and compact voxels can share a frame.");
    Ok(())
}

/// Removing a model frees its memory, even in the middle of a load.
fn removed(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let file = rock(12, false).bake_with(baker, &settings("voxlets"))?;
    let file = save(baker, &file)?;
    check.look(&away(shots().remove(1), 1.4));
    let start = settled(check)?;
    limit(check, LodStreaming::default().memory_bytes);
    for mode in [Mode::Open, Mode::Hold, Mode::Block] {
        let asset = add(check, &file)?;
        file.set(mode);
        let entity = spawn(check, &asset, HandoffMode::Auto);
        still(check)?;
        if mode == Mode::Open {
            until(check, "loading", |s| s.coarse_parts == 0)?;
        }
        let stats = check.stats();
        ensure!(
            stats.resident_bytes > start.resident_bytes
                && (stats.streaming.jobs > 0) != (mode == Mode::Open),
            "{mode:?}: {stats:?}"
        );
        check.app.world_mut().despawn(entity);
        joined::remove(check, &asset);
        file.set(Mode::Open);
        until(check, "removal", |s| {
            s.jobs == 0 && s.staging_bytes == 0 && s.compressed_bytes == 0
        })?;
        let stats = check.stats();
        ensure!(
            stats.resident_bytes == start.resident_bytes,
            "{mode:?}: {stats:?}"
        );
    }
    println!("Removed models free their voxels, even while those are loading.");
    Ok(())
}
/// Each material refresh must show either the coarse or detailed texture.
/// Use one refinement so there are exactly two valid rendered images.
fn textures(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    settled(check)?;
    let mut card = Subject::plain(Rectangle::new(0.9, 0.9).into(), true);
    card.material.color_texture = Some(0);
    card.images.push(painted(256, true, |x, y| {
        if (x ^ y) & 1 == 0 {
            [255, 10, 10, 255]
        } else {
            [5, 255, 255, 255]
        }
    }));
    let model = card.bake(baker)?;
    let file = save(baker, &model)?;
    let asset = add(check, &file)?;
    let full = check.add(model);
    check.look(&away(shots().remove(1), 0.9));
    let entity = spawn(check, &full, HandoffMode::Mesh);
    let reference = still(check)?;
    check.app.world_mut().despawn(entity);
    let entity = spawn(check, &asset, HandoffMode::Mesh);
    let coarse = still(check)?;
    ensure!(
        covered(&coarse) > 1000 && coarse != reference,
        "expected a visible difference between mip levels"
    );
    let start = check.stats().streaming.loaded;
    limit(check, u64::MAX);
    let mut refined = false;
    for _ in 0..120 {
        check.app.update();
        let image = check.read()?;
        ensure!(
            image == coarse || image == reference,
            "texture refinement briefly drew the wrong material"
        );
        if image == reference {
            refined = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    ensure!(
        refined && check.stats().streaming.loaded == start + 1,
        "the material didn't bind its larger texture"
    );
    limit(check, 0);
    let mut dropped = false;
    for _ in 0..24 {
        check.app.update();
        let image = check.read()?;
        ensure!(
            image == coarse || image == reference,
            "texture eviction briefly drew the wrong material"
        );
        if image == coarse {
            dropped = true;
            break;
        }
    }
    ensure!(
        dropped,
        "the material kept the finer texture after eviction"
    );
    check.app.world_mut().despawn(entity);
    println!("Texture refinement and eviction kept valid Bevy material bindings throughout.");
    Ok(())
}
