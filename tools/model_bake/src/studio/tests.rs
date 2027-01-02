use super::*;
use crate::tests::Folder;
use bevy::{
    app::PluginsState,
    camera::RenderTarget,
    material::OpaqueRendererMethod,
    render::{
        RenderPlugin,
        pipelined_rendering::PipelinedRenderingPlugin,
        view::screenshot::{Screenshot, save_to_disk},
    },
    window::ExitCondition,
    winit::WinitPlugin,
};
use lodlets::{ModelConfig, ModelFile};
use preview::Mode;
use std::{fs, time::Duration};
use timings::{PARTS, Timings};

#[path = "../../../../crates/bevy_lodlets/examples/model/sample.rs"]
mod sample;

pub(super) fn bush(name: &str) -> Folder {
    let folder = Folder::new(name, &[]);
    fs::write(folder.at("bush.glb"), sample::file()).unwrap();
    fs::write(folder.at("bush.lodrecipe.yml"), sample::CONFIG).unwrap();
    folder
}

fn pawn() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/test/pawn.glb")
}

#[test]
fn studio_reports_a_version_mismatch_for_a_bake_or_a_cached_preview() {
    let folder = bush("version");
    let path = folder.at("bush.lodlets");
    let mut bytes = [0; 40];
    bytes[..8].copy_from_slice(lodlets::file::MAGIC);
    fs::write(&path, bytes).unwrap();
    let message = "format version 0, but this LODlets reads version 1. Bake the model again.";
    let error = Document::open(path, None).err().expect("older version");
    assert!(error.to_string().contains(message), "{error}");
    let doc = Document::open(folder.at("bush.glb"), None).unwrap();
    assert!(doc.baked.is_none());
    assert!(
        doc.notes
            .iter()
            .any(|n| n.contains("bush.lodlets") && n.contains(message))
    );
}

#[test]
fn glass_follows_the_imported_material_when_unused_materials_drop_out() {
    use serde_json::json;
    let folder = Folder::new("glass", &[]);
    let bytes = sample::file();
    let glb = gltf::Glb::from_slice(&bytes).unwrap();
    let mut scene: serde_json::Value = serde_json::from_slice(&glb.json).unwrap();
    // Remove the wood and keep two unnamed materials, a cutout and thin glass.
    scene["meshes"][0]["primitives"]
        .as_array_mut()
        .unwrap()
        .remove(0);
    scene["extensionsUsed"] = json!(["KHR_materials_transmission", "KHR_materials_ior"]);
    scene["materials"][1]["extensions"] = json!({"KHR_materials_transmission": {}});
    scene["materials"][2]["extensions"] = json!({
        "KHR_materials_transmission": {"transmissionFactor": 0.65},
        "KHR_materials_ior": {"ior": 1.4}
    });
    scene["buffers"][0]["uri"] = json!("mesh.bin");
    fs::write(folder.at("mesh.bin"), glb.bin.unwrap()).unwrap();
    fs::write(folder.at("thin.gltf"), scene.to_string()).unwrap();
    let doc = Document::open(folder.at("thin.gltf"), None).unwrap();
    let original = doc.source.unwrap();
    assert_eq!(original.model.scene.materials.len(), 2);
    assert_eq!(original.glass.len(), 1);
    let glass = &original.glass[&1];
    assert_eq!(glass.transmission, 0.65);
    assert_eq!(glass.ior, 1.4);
    assert_eq!(glass.thickness, 0.);
}

#[test]
fn only_the_original_pawn_top_uses_transmission() {
    let doc = Document::open(pawn(), None).unwrap();
    assert_eq!(doc.parts.by, parts::Grouping::Material);
    assert_eq!(doc.parts.groups[1].label, "Pawn_Top_Black");
    let source = doc.source.as_ref().unwrap();
    let scene = &source.model.scene;
    assert_eq!(scene.placements.len(), 2);
    assert_eq!(source.glass.len(), 1);
    let top = scene.surfaces[scene.placements[1].surface].material;
    assert_eq!(scene.materials[top].name.as_deref(), Some("Pawn_Top_Black"));
    assert!(source.glass.contains_key(&top));
    let baked = bevy_lodlets::surface_material(&scene.materials[top], |_| default());
    assert_eq!(baked.specular_transmission, 0.);
    assert_eq!(baked.opaque_render_method, OpaqueRendererMethod::Deferred);

    // Run the real preview upload without a graphics device.
    let mut app = App::new();
    let mut studio = Studio::default();
    studio.doc = Some(Box::new(doc));
    studio.opened = 1;
    app.insert_resource(studio)
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<Image>>()
        .init_resource::<Assets<StandardMaterial>>()
        .init_resource::<Assets<bevy_lodlets::LodModelAsset>>()
        .add_systems(Update, preview::upload);
    app.update();
    let materials = app.world().resource::<Assets<StandardMaterial>>();
    assert_eq!(materials.len(), 2);
    let find = |factor| {
        materials
            .iter()
            .find(|(_, m)| m.specular_transmission == factor)
            .unwrap()
            .1
    };
    let body = find(0.);
    assert_eq!(body.opaque_render_method, OpaqueRendererMethod::Deferred);
    assert!(body.base_color_texture.is_some());
    let glass = find(1.);
    assert_eq!(glass.opaque_render_method, OpaqueRendererMethod::Forward);
    assert_eq!(glass.alpha_mode, AlphaMode::Opaque);
    assert_eq!(glass.base_color, baked.base_color);
    assert!(glass.normal_map_texture.is_some() && glass.metallic_roughness_texture.is_some());
    assert_eq!(glass.ior, 1.5);
    assert_eq!(glass.thickness, 0.22);
    assert_eq!(glass.attenuation_color, Color::linear_rgb(0.8, 0.8, 0.8));
    assert_eq!(glass.attenuation_distance, f32::INFINITY);
}

#[test]
fn copies_arrive_in_steps_and_wait_while_frames_are_slow() {
    use bevy::time::Real;
    use preview::crowd::{self, Crowd, Member, Progress};
    let folder = bush("crowd");
    let mut doc = Document::open(folder.at("bush.glb"), None).unwrap();
    let recipe = doc.recipe.clone();
    doc.baked = Some(doc.source.as_ref().unwrap().bake(&recipe).unwrap());
    let single = preview::placement(&doc);
    let mut studio = Studio::default();
    studio.doc = Some(Box::new(doc));
    studio.bake_id = 1;
    studio.view.crowd.copies = 1000;
    let mut app = App::new();
    app.insert_resource(studio)
        .init_resource::<Time<Real>>()
        .init_resource::<Progress>()
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<Image>>()
        .init_resource::<Assets<StandardMaterial>>()
        .init_resource::<Assets<bevy_lodlets::LodModelAsset>>()
        .add_systems(Update, (preview::upload, crowd::fill).chain());
    let frames = |app: &mut App, count, seconds| {
        for _ in 0..count {
            let mut time = app.world_mut().resource_mut::<Time<Real>>();
            time.update_with_duration(Duration::from_secs_f32(seconds));
            app.update();
        }
        let mut members = app.world_mut().query::<(&Member, &Transform)>();
        let members = members.iter(app.world()).map(|(m, place)| (m.0, *place));
        let mut members: Vec<_> = members.collect();
        members.sort_by_key(|(i, _)| *i);
        assert!(members.iter().zip(0..).all(|((i, _), n)| *i == n));
        members
    };

    // A copy count applies only to the baked preview.
    assert_eq!(frames(&mut app, 3, 0.016).len(), 1);
    app.world_mut().resource_mut::<Studio>().view.baked = true;
    assert_eq!(frames(&mut app, 1, 0.016).len(), 2);
    let some = frames(&mut app, 30, 0.016);
    // A single slow frame is enough to stop, and it stays that way while they are slow.
    assert_eq!(frames(&mut app, 1, 0.3).len(), some.len());
    assert!(app.world().resource::<Progress>().slow());
    assert_eq!(frames(&mut app, 20, 0.3).len(), some.len());
    let all = frames(&mut app, 60, 0.016);
    assert_eq!(all.len(), 1000);

    // Growing the crowd preserves every placement, including the original centre position.
    assert_eq!(all[..some.len()], some[..]);
    assert_eq!(all[0].1, single);
    let studio = app.world().resource::<Studio>();
    let bounds = studio.doc.as_ref().unwrap().bounds;
    for (i, place) in &all {
        let foot = place.transform_point(bounds.0).y;
        assert!((foot - single.transform_point(bounds.0).y).abs() < 1e-3);
        assert!((place.scale.x / single.scale.x - 1.).abs() <= 0.15 + 1e-4);
        assert!(*i < 2 || place.rotation != single.rotation);
    }

    // Restoring the default layout should reproduce the first five placements.
    app.world_mut().resource_mut::<Studio>().view.crowd = Crowd {
        copies: 1000,
        spacing: 0.5,
        aligned: true,
    };
    let aligned = frames(&mut app, 1, 0.016);
    assert!(aligned.iter().all(|(_, p)| p.rotation == single.rotation));
    app.world_mut().resource_mut::<Studio>().view.crowd = Crowd {
        copies: 5,
        ..default()
    };
    assert_eq!(frames(&mut app, 1, 0.016), all[..5]);

    // Changing the preview layout should leave the bake up to date.
    let doc = app.world().resource::<Studio>().doc.as_ref().unwrap();
    assert!(doc.recipe == recipe && !doc.dirty());
}

#[test]
fn edits_and_picking_use_the_imported_geometry() {
    let folder = bush("edit");
    let mut doc = Document::open(folder.at("bush.glb"), None).unwrap();
    assert_eq!(doc.parts.by, parts::Grouping::Material);
    assert_eq!(doc.parts.matches, [1, 1, 1]);
    let model = &doc.source.as_ref().unwrap().model;
    let center = model.scene.placements[2].transform.w_axis.truncate() + 0.1 * Vec3::Y;
    assert_eq!(
        parts::pick(model, center + Vec3::Z * 4., -Vec3::Z, false, |i| i == 2),
        Some(2)
    );
    let mut next = doc.recipe.clone();
    next.parts.shift_remove("Leaf");
    doc.change(next, false);
    assert!(doc.dirty() && doc.plan.is_err());
    assert_eq!(doc.parts.missing, 1);
    doc.history(false);
    assert!(!doc.dirty() && doc.plan.is_ok());
    doc.history(true);
    assert_eq!(doc.parts.missing, 1);
    assert_eq!(parts::suggestions("Leaf.001"), ["Leaf.001", "Leaf.*"]);
    assert_eq!(parts::suggestions("oak_bark"), ["oak_bark", "*_bark"]);
}

#[test]
fn edit_yaml_shows_the_complete_default_recipe() {
    let original = ModelConfig::default();
    let mut edit = document::YamlEdit::new(&original).unwrap();
    let shown: yaml_serde::Value = yaml_serde::from_str(&edit.text).unwrap();
    for key in [
        "voxlets",
        "meshlets",
        "shared_voxlets",
        "defaults",
        "parts",
        "keep_uvs",
        "materials",
    ] {
        assert!(shown.get(key).is_some(), "missing {key}");
    }
    for name in ["finest", "levels"] {
        assert!(shown["voxlets"].get(name).unwrap().is_null());
    }
    assert_eq!(shown["voxlets"]["samples_per_axis"], 8);
    assert_eq!(shown["meshlets"]["max_vertices"], 128);
    assert_eq!(shown["defaults"]["lod"][0], "meshlets");
    assert_eq!(shown["defaults"]["merge"], true);
    assert_eq!(shown["defaults"]["keep_filled"]["one_sided"], 0.5);
    assert_eq!(shown["defaults"].as_mapping().unwrap().len(), 15);
    let displayed = ModelConfig::from_yaml(&edit.text).unwrap();
    assert_eq!(displayed.policy(None), original.policy(None));
    edit.reparse(&original);
    assert_eq!(edit.parsed.unwrap(), original);
}

#[test]
fn editing_material_priorities_preserves_wildcard_order() {
    let recipe =
        ModelConfig::from_yaml("materials:\n  'Z*': {priority: 2}\n  '*': {priority: 3}").unwrap();
    let mut edit = document::YamlEdit::new(&recipe).unwrap();
    edit.text = edit.text.replace("priority: 2", "priority: 5");
    edit.reparse(&recipe);
    let updated = edit.parsed.unwrap();
    let (name, rule) = updated.material_rule(Some("Zinc")).unwrap();
    assert_eq!((name, rule.priority), ("Z*", 5.));
    assert_eq!(updated.materials["*"].priority, 3.);
}

#[test]
fn edit_yaml_preserves_part_inheritance_and_explicit_overrides() {
    let original = ModelConfig::from_yaml(
        "defaults: { keep_area: 0.8 }\nparts: { Leaf.*: {}, '*': { keep_area: 0.8 } }",
    )
    .unwrap();
    let mut edit = document::YamlEdit::new(&original).unwrap();
    assert_eq!(edit.text.matches("keep_area: 0.8").count(), 3);
    edit.reparse(&original);
    assert_eq!(edit.parsed.as_ref().unwrap(), &original);
    edit.text = edit.text.replacen("keep_area: 0.8", "keep_area: 0.6", 1);
    edit.reparse(&original);
    let updated = edit.parsed.unwrap();
    assert_eq!(updated.policy(Some("Leaf.001")).keep_area, 0.6);
    assert_eq!(updated.parts["Leaf.*"].keep_area, None);
    assert_eq!(updated.parts["*"].keep_area, Some(0.8));
    assert_eq!(updated.defaults.grow_to, None);

    let mut edit = document::YamlEdit::new(&updated).unwrap();
    edit.text = edit
        .text
        .replace("keep_area: 0.8", "keep_area: null")
        .replacen("keep_area: 0.6", "keep_area: 1.2", 1);
    edit.reparse(&updated);
    assert!(edit.parsed.is_err());
    edit.text = edit.text.replace("keep_area: 1.2", "keep_area: 0.6");
    edit.reparse(&updated);
    assert_eq!(edit.parsed.unwrap().parts["*"].keep_area, None);
}

#[test]
fn editing_yaml_keeps_presets_and_only_the_overrides_we_wrote() {
    let original = ModelConfig::from_yaml(
        "defaults: { preset: solid }\nparts: { Leaf: { preset: foliage, split: 80 }, Rock: {} }",
    )
    .unwrap();
    let mut edit = document::YamlEdit::new(&original).unwrap();
    assert!(edit.text.contains("preset: foliage"));
    assert!(edit.text.contains("grow_to: 0.9"));
    edit.reparse(&original);
    assert_eq!(edit.parsed.as_ref().unwrap(), &original);
    edit.text = edit
        .text
        .replace("preset: foliage", "preset: twigs")
        .replace("preset: solid", "preset: ground");
    edit.reparse(&original);
    let updated = edit.parsed.unwrap();
    assert_eq!(updated.policy(Some("Leaf")).grow_to, 0.);
    assert_eq!(updated.policy(Some("Leaf")).split, Some(80));
    assert_eq!(updated.policy(Some("Rock")).fade_scale, 0.);
    let saved = document::saved_yaml(&updated).unwrap();
    assert!(saved.contains("preset: twigs"));
    assert!(!saved.contains("grow_to:") && !saved.contains("keep_area:"));
    assert_eq!(ModelConfig::from_yaml(&saved).unwrap(), updated);
}

#[test]
fn saved_yaml_preserves_empty_rules_and_glob_order() {
    let config =
        ModelConfig::from_yaml("parts: { Leaf.*: {}, '*_bark': {keep_area: 0.8}, '*': {} }")
            .unwrap();
    let yaml = document::saved_yaml(&config).unwrap();
    assert!(!yaml.contains("null"));
    assert_eq!(ModelConfig::from_yaml(&yaml).unwrap(), config);
}

#[test]
fn incomplete_recipes_still_expose_parts_and_undo_one_drag_at_a_time() {
    let folder = Folder::new("missing-parts", &[]);
    let path = folder.at("bush.glb");
    fs::write(&path, sample::file()).unwrap();
    let mut doc = Document::open(path, None).unwrap();
    assert!(doc.plan.is_err());
    assert_eq!(doc.parts.by, parts::Grouping::Material);
    assert_eq!(doc.parts.missing, 2);
    doc.regroup(parts::Grouping::Rule);
    assert_eq!(doc.parts.groups[1].label, "Missing · Leaf");
    doc.regroup(parts::Grouping::Part);
    assert_eq!(doc.parts.groups[1].label, "Leaf");
    let recipe = ModelConfig::from_yaml("parts: { '*': {}, 'L*': {} }").unwrap();
    doc.change(recipe.clone(), false);
    assert!(doc.plan.is_ok());
    assert_eq!(doc.parts.by, parts::Grouping::Part);
    assert_eq!(doc.parts.matches, [3, 0]);
    let mut edited = recipe.clone();
    edited.parts.move_index(1, 0);
    doc.change(edited.clone(), false);
    assert_eq!(doc.parts.matches, [1, 2]);
    for i in 1..=8 {
        edited.parts["L*"].keep_area = Some(i as f32 / 10.);
        doc.change(edited.clone(), i > 1);
    }
    doc.history(false);
    assert_eq!(doc.recipe.parts["L*"].keep_area, None);
    doc.history(false);
    assert_eq!(doc.recipe, recipe);
    assert_eq!(doc.parts.matches, [3, 0]);
}

fn wait(app: &mut App) {
    let start = Instant::now();
    loop {
        app.update();
        let studio = app.world().resource::<Studio>();
        assert!(studio.error.is_none(), "{:?}", studio.error);
        if studio.job.is_none() && studio.action.is_none() {
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(90));
    }
}

fn compare(app: &mut App) {
    use bevy_egui::{PrimaryEguiContext, egui, input::EguiInputEvent};
    let context = app
        .world_mut()
        .query_filtered::<Entity, With<PrimaryEguiContext>>()
        .single(app.world())
        .unwrap();
    let mut expected = app.world().resource::<Studio>().view.clone();
    expected.baked = !expected.baked;
    for pressed in [true, false] {
        app.world_mut().write_message(EguiInputEvent {
            context,
            event: egui::Event::Key {
                key: egui::Key::C,
                physical_key: None,
                pressed,
                repeat: false,
                modifiers: default(),
            },
        });
        app.update();
    }
    assert!(app.world().resource::<Studio>().view == expected);
}

fn picture(app: &mut App, handle: &Handle<Image>, name: &str) {
    if app.world().resource::<Studio>().view.baked {
        let start = Instant::now();
        loop {
            app.update();
            let stats = app.world().resource::<bevy_lodlets::LodModelStats>();
            assert!(
                stats.failed == 0 && start.elapsed() < Duration::from_secs(90),
                "{stats:?}"
            );
            if stats.ready > 0 && stats.waiting == 0 && stats.draws > 0 {
                break;
            }
        }
    }
    for _ in 0..24 {
        app.update();
    }
    assert!(app.should_exit().is_none());
    let Some(folder) = std::env::var_os("LODLETS_STUDIO_CAPTURE") else {
        return;
    };
    fs::create_dir_all(&folder).unwrap();
    let path = PathBuf::from(folder).join(format!("{name}.png"));
    let before = fs::metadata(&path).and_then(|m| m.modified()).ok();
    app.world_mut()
        .spawn(Screenshot::image(handle.clone()))
        .observe(save_to_disk(path.clone()));
    for _ in 0..150 {
        app.update();
        if fs::metadata(&path).and_then(|m| m.modified()).ok() != before {
            return;
        }
        assert!(app.should_exit().is_none());
    }
    panic!("no capture for {name}");
}

fn compare_glass(app: &mut App, image: &Handle<Image>) {
    app.world_mut().resource_mut::<Studio>().action = Some(Action::Open(pawn()));
    wait(app);
    picture(app, image, "pawn-original");
    let mut transmission = app
        .world_mut()
        .query_filtered::<&bevy::pbr::ScreenSpaceTransmission, With<Camera3d>>();
    assert!(transmission.single(app.world()).unwrap().steps > 0);
    app.world_mut().resource_mut::<Studio>().view.mode = Mode::Reference;
    picture(app, image, "pawn-reference");
    let mut studio = app.world_mut().resource_mut::<Studio>();
    studio.view.mode = Mode::Default;
    studio.action = Some(Action::Bake);
    wait(app);
    picture(app, image, "pawn-baked");
    let doc = app.world().resource::<Studio>().doc.as_ref().unwrap();
    assert!(!doc.baked.as_ref().unwrap().can_switch);
    assert_eq!(
        doc.baked.as_ref().unwrap().file().recipe(),
        &ModelConfig::default()
    );
    compare(app);
    picture(app, image, "pawn-restored");
}

fn compare_representations(app: &mut App, image: &Handle<Image>) {
    use lodlets::HandoffMode::{Auto, Mesh, Voxels};
    let studio = app.world().resource::<Studio>();
    let doc = studio.doc.as_ref().unwrap();
    let baked = doc.baked.as_ref().unwrap();
    assert!(baked.can_switch);
    let stored_cells = baked.voxels;
    let original = studio.view.clone();
    // Only the leaves have both representations. Keep the camera fixed and
    // move the automatic switch to either side of their projected cell size.
    for (mode, switch, voxels, name) in [
        (Auto, 1., false, "auto-near"),
        (Auto, 20., true, "auto-far"),
        (Mesh, 20., false, "meshlets"),
        (Voxels, 1., true, "voxlets"),
    ] {
        let mut studio = app.world_mut().resource_mut::<Studio>();
        studio.view.paint = true;
        studio.view.handoff = mode;
        studio.view.quality.voxel_switch = switch;
        picture(app, image, name);
        let stats = app.world().resource::<bevy_lodlets::LodModelStats>();
        assert!(stats.camera_meshlets > 0, "{name}: {stats:?}");
        assert!(
            stats.camera_triangles >= stats.camera_meshlets,
            "{name}: {stats:?}"
        );
        assert_eq!(stats.camera_voxels > 0, voxels, "{name}: {stats:?}");
        assert_eq!(stats.camera_cells > 0, voxels, "{name}: {stats:?}");
        assert!(stats.camera_cells < stored_cells, "{name}: {stats:?}");
    }
    // Review the silhouette and gaps in the foliage at a common distance
    // with the material colours and shadows enabled.
    if std::env::var_os("LODLETS_STUDIO_CAPTURE").is_some() {
        for (name, baked, mode) in [
            ("distant-original", false, Auto),
            ("distant-meshlets", true, Mesh),
            ("distant-voxels", true, Voxels),
        ] {
            let mut studio = app.world_mut().resource_mut::<Studio>();
            studio.view = original.clone();
            studio.view.radius *= 3.;
            studio.view.baked = baked;
            studio.view.paint = false;
            studio.view.handoff = mode;
            picture(app, image, name);
        }
    }
    app.world_mut().resource_mut::<Studio>().view = original;
}

/// Start Studio without a window and return the app and its preview image handle.
fn offscreen() -> (App, Handle<Image>) {
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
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
            .disable::<PipelinedRenderingPlugin>(),
    );
    install(&mut app, None);
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();
    let target = Image::new_target_texture(1440, 900, wgpu::TextureFormat::Rgba8UnormSrgb, None);
    let image = app.world_mut().resource_mut::<Assets<Image>>().add(target);
    let output = RenderTarget::Image(image.clone().into());
    app.add_systems(
        PostStartup,
        move |mut commands: Commands, camera: Single<Entity, With<Camera2d>>| {
            commands.entity(*camera).insert(output.clone());
        },
    );
    (app, image)
}

/// Draw one frame and wait for GPU completion. Panics if polling fails.
fn finish_frame(app: &mut App) {
    app.update();
    let device = app
        .world()
        .resource::<bevy::render::renderer::RenderDevice>();
    let wait = wgpu::PollType::wait_indefinitely();
    device.wgpu_device().poll(wait).unwrap();
}

/// Draw for at least 1.5 seconds to let old samples leave the one-second average.
fn settle(app: &mut App) {
    let start = Instant::now();
    while start.elapsed() < Duration::from_millis(1500) {
        finish_frame(app);
    }
}

#[test]
#[ignore = "uses a native GPU and Bevy's render world"]
fn a_crowd_stays_usable_from_inside_above_and_far_away() {
    use preview::crowd::{self, Progress};
    let folder = bush("gpu-crowd");
    let (mut app, image) = offscreen();
    app.world_mut().resource_mut::<Studio>().action = Some(Action::Open(folder.at("bush.glb")));
    wait(&mut app);
    app.world_mut().resource_mut::<Studio>().action = Some(Action::Bake);
    wait(&mut app);
    picture(&mut app, &image, "crowd-one");
    app.world_mut().resource_mut::<Timings>().shown = true;

    // Allow up to 20 seconds for copies to appear before letting the timings settle.
    let fill = |app: &mut App, copies| {
        app.world_mut().resource_mut::<Studio>().view.crowd.copies = copies;
        let start = Instant::now();
        let mut slow = None;
        loop {
            finish_frame(app);
            let progress = app.world().resource::<Progress>();
            if progress.slow() {
                slow = Some(Instant::now());
            }
            if progress.shown == copies || start.elapsed() > Duration::from_secs(20) {
                break;
            }
        }
        let waited = slow.is_some_and(|at| at.elapsed() < Duration::from_secs(1));
        settle(app);
        let (progress, timings) = (
            app.world().resource::<Progress>(),
            app.world().resource::<Timings>(),
        );
        println!(
            "{} of {copies} copies, waited: {waited}, GPU {:?}, frame {:?}",
            progress.shown,
            timings.recent(&timings.gpu),
            timings.recent(&timings.frame)
        );
        // Allow fewer copies only if frames were still slow in the last second of waiting.
        assert!(progress.shown == copies || waited);
        assert_eq!(timings.scene.shown, progress.shown);
    };
    fill(&mut app, 400);
    picture(&mut app, &image, "crowd-inside");
    for (name, pitch, spacing) in [
        ("crowd-far", 0.18, 1.),
        ("crowd-above", 1.5, 1.),
        ("crowd-dense", 0.5, 0.3),
    ] {
        let studio = &mut *app.world_mut().resource_mut::<Studio>();
        studio.view.crowd.spacing = spacing;
        studio.view.pitch = pitch;
        studio.view.fit(studio.doc.as_ref().unwrap(), false);
        settle(&mut app);
        picture(&mut app, &image, name);
    }

    // Compare Low against the saved Max average from the same viewpoint.
    // Copies that still arrive change the scene, so allow up to 20 seconds for a matching frame.
    let measure = |app: &mut App| {
        settle(app);
        let start = Instant::now();
        while app.world().resource::<Timings>().current().is_none() {
            assert!(start.elapsed() < Duration::from_secs(20), "no measurement");
            finish_frame(app);
        }
    };
    let compare = |app: &mut App| {
        measure(app);
        let timings = app.world().resource::<Timings>();
        let difference = timings.difference().expect("the scene was measured");
        println!("{} copies compared: {difference:?}", timings.scene.shown);
        difference
    };
    measure(&mut app);
    app.world_mut().resource_mut::<Timings>().remember();
    let timings = app.world().resource::<Timings>();
    let old = timings.remembered.as_ref().expect("the scene was measured");
    assert!(old.whole > 0. && old.scene.size.min_element() > 0);
    app.world_mut().resource_mut::<Studio>().view.quality = lodlets::ViewQuality::LOW;
    assert!(!compare(&mut app).moved);
    picture(&mut app, &image, "crowd-compared");
    app.world_mut().resource_mut::<Studio>().view.quality = lodlets::ViewQuality::MAX;

    app.world_mut().resource_mut::<Studio>().view.crowd.spacing = 1.;
    fill(&mut app, crowd::MOST);
    let studio = &mut *app.world_mut().resource_mut::<Studio>();
    studio.view.pitch = 0.3;
    studio.view.fit(studio.doc.as_ref().unwrap(), false);
    assert!(compare(&mut app).moved);
    picture(&mut app, &image, "crowd-most");
    let stats = app.world().resource::<bevy_lodlets::LodModelStats>();
    assert!(stats.failed == 0 && stats.missed == 0, "{stats:?}");
}

#[test]
#[ignore = "uses a native GPU and Bevy's render world"]
fn timings_measure_the_preview_only_while_shown() {
    let folder = bush("gpu-timings");
    let (mut app, image) = offscreen();
    app.world_mut().resource_mut::<Studio>().action = Some(Action::Open(folder.at("bush.glb")));
    wait(&mut app);
    app.world_mut().resource_mut::<Studio>().action = Some(Action::Bake);
    wait(&mut app);
    picture(&mut app, &image, "timings-hidden");

    // Check that opening and closing Timings adds and removes the step timers.
    let timed = |app: &App| {
        let render = app.sub_app(bevy::render::RenderApp).world();
        render.contains_resource::<bevy_lodlets::StepTimes>()
    };
    assert!(!timed(&app));
    app.world_mut().resource_mut::<Timings>().shown = true;
    settle(&mut app);
    assert!(timed(&app));
    let timings = app.world().resource::<Timings>();
    let recent = |series: &timings::Series| timings.recent(series).map_or(0., |r| r.mean);
    assert!(recent(&timings.frame) > 0. && recent(&timings.cpu) > 0.);
    println!(
        "GPU {} ms, frame {} ms, CPU {} ms",
        recent(&timings.gpu),
        recent(&timings.frame),
        recent(&timings.cpu)
    );
    if timings.unsupported {
        return;
    }
    assert!(recent(&timings.gpu) > 0.);
    assert!(timings.recent(&timings.gpu).unwrap().parts.is_none());
    picture(&mut app, &image, "timings");

    // Allow the three GPU averages together to exceed the total by at most 5%.
    app.world_mut().resource_mut::<Timings>().split = true;
    settle(&mut app);
    let timings = app.world().resource::<Timings>();
    let recent = timings.recent(&timings.gpu).unwrap();
    println!("Split {recent:?}");
    let parts = recent.parts.unwrap();
    assert!(parts[0] > 0. && parts[..3].iter().sum::<f32>() <= 1.05 * recent.mean);
    picture(&mut app, &image, "timings-split");

    // A GPU time limit should suspend Split and clear the previous breakdown.
    let mut settings = app
        .world_mut()
        .resource_mut::<bevy_lodlets::LodModelSettings>();
    settings.budget.target_ms = Some(10.);
    settle(&mut app);
    let timings = app.world().resource::<Timings>();
    assert!(timings.recent(&timings.gpu).unwrap().parts.is_none());
    picture(&mut app, &image, "timings-budget");
    app.world_mut().resource_mut::<Timings>().shown = false;
    settle(&mut app);
    assert!(!timed(&app));
}

/// Check that GPU time for stored shadows still appears under Shadows instead of Triangles.
#[test]
#[ignore = "uses a native GPU and Bevy's render world"]
fn stored_shadows_still_count_as_shadows() {
    use bevy_lodlets::{LodDrawSettings, LodModelStats, ShadowCache};
    let folder = bush("gpu-shadow-times");
    let (mut app, _) = offscreen();
    app.world_mut().resource_mut::<Studio>().action = Some(Action::Open(folder.at("bush.glb")));
    wait(&mut app);
    app.world_mut().resource_mut::<Studio>().action = Some(Action::Bake);
    wait(&mut app);
    let studio = &mut *app.world_mut().resource_mut::<Studio>();
    studio.view.crowd.copies = 400;
    studio.view.fit(studio.doc.as_ref().unwrap(), false);
    let mut timings = app.world_mut().resource_mut::<Timings>();
    (timings.shown, timings.split) = (true, true);
    settle(&mut app);
    if app.world().resource::<Timings>().unsupported {
        return;
    }

    // Turn the light in every other frame. Shadows are then stored when it stands still but
    // never reused, so both settings draw all of them in every frame.
    let [off, auto] = [ShadowCache::Off, ShadowCache::Auto].map(|cache| {
        app.world_mut()
            .resource_mut::<LodDrawSettings>()
            .shadow_cache = cache;
        let (mut all, mut stored, mut reused) = (vec![], 0, 0);
        for frame in 0..180 {
            if frame % 2 == 0 {
                app.world_mut().resource_mut::<Studio>().view.azimuth += 0.25;
            }
            finish_frame(&mut app);
            if frame < 90 {
                continue;
            }
            let timings = app.world().resource::<Timings>();
            let recent = timings.recent(&timings.gpu);
            all.extend(recent.and_then(|recent| recent.parts));
            let stats = app.world().resource::<LodModelStats>();
            stored = stored.max(stats.shadow_cache_bytes);
            reused += stats.cached_shadow_views;
        }
        assert_eq!((stored > 0, reused), (cache == ShadowCache::Auto, 0));
        assert!(!all.is_empty(), "no parts were measured");
        let middle = |i: usize| {
            all.sort_by(|a, b| a[i].total_cmp(&b[i]));
            all[all.len() / 2][i]
        };
        [0, 1, 2, 3].map(middle)
    });
    println!("{PARTS:?} not stored {off:?}, stored {auto:?}");

    // Waiting for the wrong texture at the end of a shadow step more than doubles the triangles.
    assert!(off[2] > 0. && auto[2] > 0.);
    assert!(
        auto[0] <= 1.8 * off[0],
        "shadows count as triangles: {off:?} {auto:?}"
    );
}

#[test]
#[ignore = "uses a native GPU and Bevy's render world"]
fn compare_bake_and_reopen() {
    let folder = bush("gpu-studio");
    // These rules never match. They cannot be recovered from the resolved parts.
    let recipe = format!(
        "{}  Twig.*: {{ preset: twigs }}\n  '*_bark': {{ preset: wood }}\n",
        sample::CONFIG
    );
    fs::write(folder.at("bush.lodrecipe.yml"), &recipe).unwrap();
    let recipe = ModelConfig::from_yaml(&recipe).unwrap();
    let (mut app, image) = offscreen();
    picture(&mut app, &image, "welcome");
    compare_glass(&mut app, &image);
    let mut studio = app.world_mut().resource_mut::<Studio>();
    let doc = studio.doc.as_mut().unwrap();
    let pawn_export = folder.at("pawn.lodlets");
    doc.baked
        .as_ref()
        .unwrap()
        .file()
        .save(&pawn_export)
        .unwrap();
    doc.exported(pawn_export.clone());
    assert_eq!(doc.recipe_path, Some(pawn_export));
    assert!(!doc.dirty() && !doc.unexported);
    studio.action = Some(Action::Open(folder.at("bush.glb")));
    wait(&mut app);
    picture(&mut app, &image, "original");
    for (mode, name) in [
        (Mode::Reference, "reference"),
        (Mode::Wire, "wire"),
        (Mode::Parts, "parts"),
    ] {
        let mut studio = app.world_mut().resource_mut::<Studio>();
        studio.view.mode = mode;
        if mode == Mode::Parts {
            let studio = &mut *studio;
            studio.view.selected = Some(1);
            studio
                .editor
                .follow(studio.doc.as_ref().unwrap(), &studio.view);
            assert_eq!(studio.editor.rule.as_deref(), Some("Leaf"));
        }
        picture(&mut app, &image, name);
    }
    app.world_mut().resource_mut::<Studio>().action = Some(Action::Bake);
    wait(&mut app);
    picture(&mut app, &image, "baked");
    compare_representations(&mut app, &image);
    compare(&mut app);
    compare(&mut app);
    let mut studio = app.world_mut().resource_mut::<Studio>();
    let doc = studio.doc.as_ref().unwrap();
    assert!(doc.can_export() && studio.view.baked);
    let dest = folder.at("standalone.lodlets");
    let file = doc.baked.as_ref().unwrap().file();
    assert_eq!(file.recipe(), &recipe);
    file.save(&dest).unwrap();
    assert_eq!(&ModelFile::read(&dest).unwrap(), file);
    assert!(crate::is_current(
        &dest,
        doc.recipe
            .fingerprint(&lodlets::file_identity(&doc.path).unwrap())
            .unwrap()
    ));
    // A source first uses any external recipe. A bake always opens its own.
    fs::copy(folder.at("bush.glb"), folder.at("copy.glb")).unwrap();
    file.save(&folder.at("copy.lodlets")).unwrap();
    let cached = Document::open(folder.at("copy.glb"), None).unwrap();
    assert_eq!(cached.recipe, recipe);
    assert!(cached.can_export());
    fs::write(folder.at("copy.lodrecipe.yml"), sample::CONFIG).unwrap();
    let mut external = Document::open(folder.at("copy.glb"), None).unwrap();
    assert!(external.stale);
    assert_eq!(
        external.recipe,
        ModelConfig::from_yaml(sample::CONFIG).unwrap()
    );
    external.change(recipe.clone(), false);
    assert!(external.can_export());
    external.exported(dest.clone());
    assert_eq!(external.recipe_path, Some(folder.at("copy.lodrecipe.yml")));
    assert!(external.dirty());
    let mut linked = Document::open(dest.clone(), Some(folder.at("copy.glb"))).unwrap();
    assert_eq!(linked.recipe, recipe);
    assert!(linked.can_export() && linked.source.is_some());
    let mut changed = linked.recipe.clone();
    changed.parts["Leaf"].keep_area = Some(0.3);
    linked.change(changed, false);
    assert!(linked.stale && !linked.can_export());
    linked.history(false);
    assert!(linked.can_export());
    studio.view.mode = Mode::Wire;
    studio.view.handoff = lodlets::HandoffMode::Voxels;
    picture(&mut app, &image, "baked-wire");
    let mut studio = app.world_mut().resource_mut::<Studio>();
    studio.doc.as_mut().unwrap().exported(dest.clone());
    studio.action = Some(Action::Open(dest));
    wait(&mut app);
    let studio = app.world().resource::<Studio>();
    assert!(studio.view.baked && studio.doc.as_ref().unwrap().source.is_none());
    assert_eq!(studio.doc.as_ref().unwrap().recipe, recipe);
    let yaml = document::saved_yaml(&studio.doc.as_ref().unwrap().recipe).unwrap();
    assert_eq!(ModelConfig::from_yaml(&yaml).unwrap(), recipe);
    picture(&mut app, &image, "standalone");
    if std::env::var_os("LODLETS_STUDIO_CAPTURE").is_some() {
        let path = folder.at("unconfigured.glb");
        fs::copy(folder.at("bush.glb"), &path).unwrap();
        app.world_mut().resource_mut::<Studio>().action = Some(Action::Open(path));
        wait(&mut app);
        let mut studio = app.world_mut().resource_mut::<Studio>();
        let doc = studio.doc.as_ref().unwrap();
        assert_eq!(doc.recipe, ModelConfig::default());
        studio.editor.yaml = Some(document::YamlEdit::new(&doc.recipe).unwrap());
        picture(&mut app, &image, "default-recipe");
        app.world_mut().resource_mut::<Studio>().editor.yaml = None;
        app.world_mut().resource_mut::<Studio>().action = Some(Action::Open(folder.at("bush.glb")));
        wait(&mut app);
        let mut assets = app.world_mut().resource_mut::<Assets<Image>>();
        assets.get_mut(&image).unwrap().resize(wgpu::Extent3d {
            width: 930,
            height: 610,
            depth_or_array_layers: 1,
        });
        picture(&mut app, &image, "narrow");
        app.world_mut().resource_mut::<Studio>().action = Some(Action::Bake);
        wait(&mut app);
        picture(&mut app, &image, "narrow-baked");
    }
}
