//! Compare the two deferred lighting passes, including the light after shadows.
use super::*;

fn zero(check: &mut Check) -> Result<()> {
    let subject = rock(6, false);
    check.look(&shots()[1]);
    let mut image = |route: u8| -> Result<Vec<[f32; 4]>> {
        let world = check.app.world_mut();
        let mesh = world
            .resource_mut::<Assets<Mesh>>()
            .add(subject.mesh.clone());
        let mut mat = subject.base.clone();
        mat.deferred_lighting_pass_id = route;
        let handle = world.resource_mut::<Assets<StandardMaterial>>().add(mat);
        let entity = world.spawn((Mesh3d(mesh), MeshMaterial3d(handle))).id();
        for _ in 0..10 {
            check.app.update();
        }
        let raw = check.read()?;
        let mut lit = check.probe.lit(check.device.wgpu_device())?;
        let mut seen = 0;
        for (color, p) in lit.iter_mut().zip(raw) {
            if p[0] == 0 {
                *color = [0.; 4];
                continue;
            }
            ensure!(
                f32::from_bits(p[3]) == f32::from(route),
                "wrong lighting ID {}",
                f32::from_bits(p[3])
            );
            seen += 1;
        }
        ensure!(seen > 1000, "only {seen} pixels lit");
        check.app.world_mut().despawn(entity);
        check.app.update();
        Ok(lit)
    };
    let normal = image(1)?;
    let extra = image(2)?;
    let power = |pixels: &[[f32; 4]]| pixels.iter().map(|p| p[0] + p[1] + p[2]).sum::<f32>();
    let difference = normal
        .iter()
        .zip(&extra)
        .map(|(a, b)| (0..3).map(|i| (a[i] - b[i]).abs()).sum::<f32>())
        .sum::<f32>();
    println!(
        "Zero transmission, ordinary {} leaf {} difference {difference}",
        power(&normal),
        power(&extra)
    );
    ensure!(
        power(&normal) > 1. && difference <= 0.001 * power(&normal),
        "the lighting passes disagree"
    );
    Ok(())
}

pub(super) fn verify(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let mut leaf = Subject::plain(Rectangle::new(0.8, 0.8).into(), true);
    leaf.material.color = Vec4::splat(0.5).with_w(1.);
    let settings = "voxlets: { finest: 0.025, levels: 3 }\ndefaults: { lod: [meshlets, voxlets], compact: true, opaque: true }";
    let mut bake = |amount, tint, settings: &str| -> Result<_> {
        leaf.material.diffuse_transmission = amount;
        leaf.material.transmission_color = tint;
        let model = leaf.bake_with(baker, settings)?;
        let bytes = baker.read(&model, [5; 16])?.to_bytes()?;
        Ok(check.add(ModelFile::from_bytes(&bytes)?))
    };
    let white = bake(0.6, Vec3::ONE, settings)?;
    let green = bake(0.6, Vec3::Y, settings)?;
    let wood = bake(0., Vec3::ONE, settings)?;
    let near = bake(0.6, Vec3::ONE, "defaults: { lod: [meshlets] }")?;
    leaf.material.unlit = true;
    let sign = leaf.bake_with(baker, settings)?;
    let sign = check.add(baker.read(&sign, [7; 16])?);
    // Keep the second lighting pass active even when the only visible
    // object is a standard Bevy mesh requesting it with zero transmission.
    let hidden = far::spawn(
        check,
        &white,
        &[Transform::from_xyz(90., 0., 0.)],
        &[71],
        None,
    );
    zero(check)?;
    far::despawn(check, hidden);

    let world = check.app.world_mut();
    let mut lights = world.query_filtered::<&mut Transform, With<DirectionalLight>>();
    let mut light = lights.single_mut(world)?;
    let saved = *light;
    *light = Transform::from_xyz(0.1, 0.1, -1.).looking_at(Vec3::ZERO, Vec3::Y);
    let shot = shots().remove(0);
    check.look(&shot);
    let group = check
        .app
        .world_mut()
        .spawn(far::far_group(0.05, f32::INFINITY))
        .id();
    let mut powers = vec![];
    let mut light_sums = vec![];
    for (name, asset, mode, grouped, tinted, opaque) in [
        ("wood", &wood, HandoffMode::Mesh, false, false, true),
        (
            "meshlet only",
            &near,
            HandoffMode::Mesh,
            false,
            false,
            false,
        ),
        ("meshlets", &white, HandoffMode::Mesh, false, false, false),
        ("voxels", &white, HandoffMode::Voxels, false, false, false),
        ("far", &white, HandoffMode::Voxels, true, false, false),
        (
            "green meshlets",
            &green,
            HandoffMode::Mesh,
            false,
            true,
            false,
        ),
        (
            "green voxels",
            &green,
            HandoffMode::Voxels,
            false,
            true,
            false,
        ),
    ] {
        let entities = far::spawn(
            check,
            asset,
            &[Transform::IDENTITY],
            &[73],
            grouped.then_some(group),
        );
        check
            .app
            .world_mut()
            .get_mut::<LodModel>(entities[0])
            .unwrap()
            .mode = mode;
        far::settle(check)?;
        let pixels = far::view(check, &shot)?;
        let lit = check.probe.lit(check.device.wgpu_device())?;
        let stats = check.stats();
        ensure!(stats.far_draws == usize::from(grouped), "{name} {stats:?}");
        let mut sum = Vec3::ZERO;
        let mut n = 0;
        for (p, rgb) in pixels.iter().zip(lit) {
            if p[0] == 0 {
                continue;
            }
            n += 1;
            let route = f32::from_bits(p[3]);
            let code = (p[10] >> 28) | ((p[11] >> 28) << 4);
            ensure!(
                route == if opaque { 1. } else { 2. } && ((p[10] >> 24) & 15) == 0,
                "{name} route {route} words {:x?}",
                &p[8..12]
            );
            ensure!(
                code.abs_diff(if opaque { 0 } else { 153 }) <= 2
                    && (p[11] & (1 << 27) != 0) == tinted,
                "{name} code {code} {:x?}",
                &p[8..12]
            );
            sum += Vec3::from_array([rgb[0], rgb[1], rgb[2]]);
        }
        let mean = sum / n as f32;
        println!("Backlit {name} {n} pixels mean {mean:?}");
        ensure!(n > 1000 && mean.is_finite(), "{name} {n} pixels");
        powers.push(mean);
        light_sums.push(sum.y);
        far::despawn(check, entities);
    }
    check.app.world_mut().despawn(group);
    shared(check, baker, &shot)?;
    routes(check, &shot, &sign, &near)?;
    *lights.single_mut(check.app.world_mut())? = saved;
    ensure!(
        powers[2].y > powers[0].y * 2.,
        "transmission lost to self-shadow"
    );
    for total in &light_sums[1..5] {
        ensure!(
            (total / light_sums[2] - 1.).abs() < 0.2,
            "coverage changed the total backlighting {light_sums:?}"
        );
    }
    for mean in &powers[1..5] {
        ensure!(
            (mean.y / powers[2].y - 1.).abs() < 0.05,
            "brightness shifted {powers:?}"
        );
    }
    for tint in &powers[5..] {
        ensure!(
            tint.y > tint.x * 2. && tint.y > tint.z * 2.,
            "no tint {tint:?}"
        );
    }
    Ok(())
}

/// Bake two panels into the same field. Both are lit from behind, but only the leaf transmits.
fn shared(check: &mut Check, baker: &ModelBaker, shot: &Shot) -> Result<()> {
    let subject = Subject::plain(Rectangle::new(0.35, 0.7).into(), true);
    let mut source = subject.model()?;
    source.meshes.push(bake::mesh(&subject.mesh, 1)?);
    let scene = &mut source.scene;
    scene.materials[0].part_name = Some("Wood".into());
    scene.materials.push(models::Material {
        part_name: Some("Leaf".into()),
        diffuse_transmission: 0.6,
        ..scene.materials[0].clone()
    });
    scene.surfaces.push(Surface {
        material: 1,
        ..scene.surfaces[0].clone()
    });
    scene.placements[0].transform = Mat4::from_translation(Vec3::X * -0.25);
    scene.placements.push(Placement {
        surface: 1,
        transform: Mat4::from_translation(Vec3::X * 0.25),
        ..scene.placements[0].clone()
    });
    let cfg = ModelConfig::from_yaml(
        "voxlets: { finest: 0.025, levels: 3 }\nshared_voxlets:\n  Tree: { finest: 0.025 }\nparts:\n  Wood: { lod: [meshlets, Tree] }\n  Leaf: { lod: [meshlets, Tree] }",
    )?;
    let uploaded = baker.importer().upload(&source)?.finish()?;
    let plan = ModelPlan::new(&uploaded.scene, &cfg)?;
    let baked = baker.bake(&uploaded, &plan, &cfg)?;
    let asset = check.add(baker.read(&baked, [0; 16])?);
    let entities = far::spawn(check, &asset, &[Transform::IDENTITY], &[11], None);
    check
        .app
        .world_mut()
        .get_mut::<LodModel>(entities[0])
        .unwrap()
        .mode = HandoffMode::Voxels;
    far::settle(check)?;
    let pixels = far::view(check, shot)?;
    let lit = check.probe.lit(check.device.wgpu_device())?;
    let mut count = [0; 2];
    let mut power = [0.; 2];
    for (i, (pixel, color)) in pixels.iter().zip(lit).enumerate() {
        if pixel[0] == 0 {
            continue;
        }
        let right = usize::from(i % (SIDE as usize) >= SIDE as usize / 2);
        ensure!(
            f32::from_bits(pixel[3]) == 1. + right as f32,
            "wrong material for shared pixel {i}"
        );
        power[right] += color[1];
        count[right] += 1;
    }
    println!("Shared wood and leaf {count:?} pixels, green {power:?}");
    ensure!(
        count.iter().all(|&n| n > 500)
            && power[1] * count[0] as f32 > 2. * power[0] * count[1] as f32,
        "wood and leaves not separated"
    );
    far::despawn(check, entities);
    Ok(())
}

fn routes(
    check: &mut Check,
    shot: &Shot,
    sign: &Handle<LodModelAsset>,
    near: &Handle<LodModelAsset>,
) -> Result<()> {
    use bevy::pbr::deferred::SkipDeferredLighting;
    let entities = far::spawn(check, sign, &[Transform::IDENTITY], &[77], None);
    check
        .app
        .world_mut()
        .get_mut::<LodModel>(entities[0])
        .unwrap()
        .mode = HandoffMode::Mesh;
    for swap in [false, true] {
        if swap {
            let replacement = looks::wear(
                check,
                StandardMaterial {
                    unlit: true,
                    diffuse_transmission: 0.7,
                    opaque_render_method: bevy::material::OpaqueRendererMethod::Deferred,
                    ..default()
                },
            );
            check
                .app
                .world_mut()
                .entity_mut(entities[0])
                .insert(replacement);
        }
        far::settle(check)?;
        let frame = far::view(check, shot)?;
        ensure!(
            frame
                .iter()
                .filter(|p| p[0] != 0 && f32::from_bits(p[3]) == 1. && p[11] & (1 << 24) != 0)
                .count()
                > 1000,
            "unlit pixels lost with swap {swap}"
        );
    }
    far::despawn(check, entities);

    let render = check.app.sub_app_mut(RenderApp).world_mut();
    let camera = render
        .query_filtered::<Entity, With<DeferredPrepass>>()
        .single(render)?;
    render.entity_mut(camera).insert(SkipDeferredLighting);
    let entities = far::spawn(check, near, &[Transform::IDENTITY], &[71], None);
    far::settle(check)?;
    let frame = far::view(check, shot)?;
    ensure!(
        frame
            .iter()
            .filter(|p| p[0] != 0 && f32::from_bits(p[3]) == 2.)
            .count()
            > 1000,
        "missing leaf G-buffer for custom lighting"
    );
    let render = check.app.sub_app_mut(RenderApp).world_mut();
    ensure!(
        render.get::<SkipDeferredLighting>(camera).is_some()
            && render
                .get::<bevy::pbr::deferred::DeferredLightingPipeline>(camera)
                .is_none(),
        "camera still using standard deferred lighting"
    );
    render.entity_mut(camera).remove::<SkipDeferredLighting>();
    far::despawn(check, entities);
    Ok(())
}
