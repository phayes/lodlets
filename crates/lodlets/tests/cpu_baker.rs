#![cfg(feature = "cpu-meshlets")]

use glam::{Mat4, Vec3};
use lodlets::{cpu::CpuBaker, *};
use meshoptimizer_rs::{Workspace, codec::decode_meshlet_raw};

fn builders() -> Vec<CpuBaker<'static>> {
    static BATCH: std::sync::OnceLock<meshoptimizer_rs::clusterlod::BatchBuilder> =
        std::sync::OnceLock::new();
    vec![
        CpuBaker::Rust,
        CpuBaker::Batched(BATCH.get_or_init(Default::default)),
        #[cfg(feature = "parallel")]
        CpuBaker::RustParallel,
        #[cfg(feature = "native-meshopt")]
        CpuBaker::Native,
    ]
}

fn grid(n: u32) -> SourceModel {
    let mut mesh = Mesh {
        vertices: vec![],
        colors: vec![],
        faces: vec![],
        material: 0,
    };
    for y in 0..=n {
        for x in 0..=n {
            let p = Vec3::new(x as f32, y as f32, 0.) / n as f32;
            mesh.vertices.push(Vertex::at(p));
            mesh.colors.push(Vec3::new(p.x, p.y, 0.5));
            if x < n && y < n {
                let i = y * (n + 1) + x;
                mesh.faces
                    .extend([[i, i + 1, i + n + 1], [i + 1, i + n + 2, i + n + 1]]);
            }
        }
    }
    let surface = Surface {
        name: None,
        part_name: None,
        mesh_part: None,
        material: 0,
        vertex_colors: true,
        triangles: mesh.faces.len() as u32,
        bounds: model::bounds(&mesh),
    };
    let placement = Placement {
        surface: 0,
        transform: Mat4::IDENTITY,
        color: None,
        node: 0,
        node_name: None,
        node_part: None,
    };
    let scene = ModelScene {
        materials: vec![Material::default()],
        surfaces: vec![surface],
        placements: vec![placement],
    };
    SourceModel {
        scene,
        meshes: vec![mesh],
        images: vec![],
        warnings: vec![],
    }
}

// The codec can rotate triangle corners, but must preserve winding and duplicates.
fn cyclic(mut face: [u32; 3]) -> [u32; 3] {
    let mut result = face;
    for _ in 0..2 {
        face.rotate_left(1);
        result = result.min(face);
    }
    result
}

fn decode(file: &ModelFile, model: &SourceModel) {
    let mut workspace = Workspace::default();
    for (lod, info) in file.lods().iter().zip(&file.layout().lods) {
        let mesh = &model.meshes[info.surface];
        let vertices = &file.vertices()[&info.surface];
        let mut original = vec![];
        for (m, row) in lod.hierarchy.meshlets.iter().zip(&lod.table) {
            let bytes: &[u8] = bytemuck::cast_slice(&lod.stream[row.first_word as usize..]);
            let decoded = decode_meshlet_raw(
                row.vertex_count as usize,
                row.triangle_count as usize,
                &bytes[..row.bytes as usize],
                &mut workspace,
            )
            .unwrap();
            for t in decoded.triangles {
                let indices = [0, 8, 16]
                    .map(|shift| decoded.vertices[((t >> shift) & 255) as usize] as usize);
                assert!(
                    indices
                        .iter()
                        .all(|&v| v < vertices.len() + lod.grown.len())
                );
                if m.source == u32::MAX {
                    original.push(cyclic(indices.map(|i| {
                        let source = mesh
                            .vertices
                            .iter()
                            .position(|v| v.position == vertices.vertex(i).position)
                            .unwrap();
                        assert_eq!(
                            file.colors()[&info.surface][i],
                            lodlets::VertexColor::pack(mesh.colors[source]).unwrap()
                        );
                        source as u32
                    })));
                }
            }
        }
        original.sort();
        let mut expected: Vec<_> = mesh.faces.iter().copied().map(cyclic).collect();
        expected.sort();
        assert_eq!(original, expected);
    }
}

#[cfg(feature = "parallel")]
#[test]
fn overlapping_voxels_use_the_calling_thread_and_handle_a_single_rayon_worker() {
    use lodlets::cpu::VoxelSchedule;
    use std::rc::Rc;

    let model = grid(18);
    let mut config = ModelConfig::default();
    config.defaults.lod = Some(Use::Both.into());
    config.voxlets.finest = Some(0.125);
    config.voxlets.levels = Some(2);
    let plan = ModelPlan::new(&model.scene, &config).unwrap();
    let baker = CpuBaker::default();
    let expected = baker
        .bake(&model, &plan, &config, [8; 16])
        .unwrap()
        .to_bytes()
        .unwrap();
    for workers in [1, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        pool.install(|| {
            let caller = Rc::new(std::thread::current().id());
            let mut calls = 0;
            let file = baker
                .bake_with_voxels(
                    &model,
                    &plan,
                    &config,
                    [8; 16],
                    VoxelSchedule::Overlap,
                    |prepared, edges, settings| {
                        assert_eq!(*caller, std::thread::current().id());
                        calls += 1;
                        Ok(voxels::Voxels::new(
                            [8; 16],
                            bake::aligned_grids(prepared.view().placed.bounds, edges)?
                                .into_iter()
                                .map(|grid| prepared.cpu_level(grid, settings))
                                .collect::<anyhow::Result<Vec<_>>>()?,
                        )?)
                    },
                )
                .unwrap();
            assert_eq!(calls, 1);
            assert_eq!(file.to_bytes().unwrap(), expected);
            let error = baker
                .bake_with_voxels(
                    &model,
                    &plan,
                    &config,
                    [8; 16],
                    VoxelSchedule::Overlap,
                    |_, _, _| anyhow::bail!("voxel readback failed"),
                )
                .unwrap_err();
            assert_eq!(error.to_string(), "voxel readback failed");
        });
    }
}

#[test]
fn all_builders_round_trip_and_decode() {
    let model = grid(18);
    let mut config = ModelConfig::default();
    config.defaults.lod = Some(Use::Both.into());
    config.defaults.compact = Some(true);
    config.defaults.opaque = Some(false);
    config.voxlets.finest = Some(0.25);
    config.voxlets.levels = Some(2);
    config.meshlets.max_vertices = 32;
    config.meshlets.max_triangles = 32;
    config.meshlets.group_size = 4;
    let plan = ModelPlan::new(&model.scene, &config).unwrap();
    for baker in builders() {
        let file = baker.bake(&model, &plan, &config, [8; 16]).unwrap();
        let lod = &file.lods()[0];
        assert!(lod.hierarchy.groups.len() > 1);
        assert!(lod.hierarchy.meshlets.iter().any(|m| m.source != u32::MAX));
        assert!(
            lod.hierarchy
                .meshlets
                .iter()
                .all(|m| m.vertex_count <= 32 && m.triangle_count <= 32)
        );
        assert!(
            file.voxels()[0]
                .as_ref()
                .unwrap()
                .levels()
                .iter()
                .any(|l| l.packed())
        );
        let bytes = file.to_bytes().unwrap();
        let read = ModelFile::from_bytes(&bytes).unwrap();
        decode(&read, &model);
        let ranges = ranges::MemoryRanges(bytes.clone().into());
        let streamed = pollster::block_on(ModelFile::open(std::sync::Arc::new(ranges))).unwrap();
        decode(&streamed, &model);
        for (a, b) in streamed.voxels()[0]
            .as_ref()
            .unwrap()
            .levels()
            .iter()
            .zip(read.voxels()[0].as_ref().unwrap().levels())
        {
            let mut field = Vec::new();
            pollster::block_on(a.read())
                .unwrap()
                .decode(|bytes| field.extend_from_slice(bytes))
                .unwrap();
            assert_eq!(field, bytemuck::cast_slice::<u32, u8>(b.words().unwrap()));
        }
        assert_eq!(read.to_bytes().unwrap(), bytes);
    }
}

#[test]
fn repeated_corners_preserve_triangle_count() {
    let mut model = grid(2);
    let mesh = &mut model.meshes[0];
    mesh.faces.extend([[0, 0, 1], [1, 1, 1], [0, 1, 2]]);
    model.scene.surfaces[0].triangles = mesh.faces.len() as u32;
    let config = ModelConfig::default();
    let plan = ModelPlan::new(&model.scene, &config).unwrap();
    for baker in builders() {
        let file = baker.bake(&model, &plan, &config, [0; 16]).unwrap();
        decode(&file, &model);
    }
}

#[test]
fn small_limits_and_invalid_input() {
    let mut model = grid(1);
    let mut config = ModelConfig::default();
    config.meshlets.max_vertices = 3;
    config.meshlets.max_triangles = 1;
    let plan = ModelPlan::new(&model.scene, &config).unwrap();
    for baker in builders() {
        let file = baker.bake(&model, &plan, &config, [0; 16]).unwrap();
        decode(&file, &model);
    }
    model.meshes[0].faces[0][0] = u32::MAX;
    for baker in builders() {
        assert!(baker.bake(&model, &plan, &config, [0; 16]).is_err());
    }
}

#[test]
fn foliage_grows_surviving_pieces_and_keeps_original_attributes() {
    let mut model = grid(1);
    let mesh = &mut model.meshes[0];
    mesh.vertices.clear();
    mesh.faces.clear();
    mesh.colors.clear();
    for i in 0..100 {
        let p = Vec3::new((i % 10) as f32, (i / 10) as f32, 0.);
        let corners = [p, p + 0.5 * Vec3::X, p + 0.25 * Vec3::Y, p + 0.25 * Vec3::Z];
        mesh.vertices.extend(corners.map(Vertex::at));
        mesh.colors.extend([Vec3::Y; 4]);
        let a = i * 4;
        mesh.faces.extend([
            [a, a + 2, a + 1],
            [a, a + 1, a + 3],
            [a, a + 3, a + 2],
            [a + 1, a + 2, a + 3],
        ]);
    }
    model.scene.surfaces[0].triangles = mesh.faces.len() as u32;
    model.scene.surfaces[0].bounds = model::bounds(mesh);
    let mut config = ModelConfig::default();
    config.defaults.grow_to = Some(0.9);
    config.defaults.keep_area = Some(0.8);
    config.meshlets.max_triangles = 32;
    config.meshlets.max_vertices = 32;
    let plan = ModelPlan::new(&model.scene, &config).unwrap();
    for baker in builders() {
        let file = baker.bake(&model, &plan, &config, [0; 16]).unwrap();
        let lod = &file.lods()[0];
        assert!(!lod.grown.is_empty(), "{baker:?}");
        assert!(
            lod.grown
                .iter()
                .all(|v| file.colors()[&0][v.vertex as usize].unpack() == Vec3::Y)
        );
        decode(&file, &model);
    }
}

#[test]
fn joining_corners_ignores_only_discarded_attributes() {
    let mut model = grid(1);
    let mesh = &mut model.meshes[0];
    let mut duplicate = mesh.vertices[1];
    duplicate.position.y = -0.;
    duplicate.uv = glam::Vec2::Y;
    duplicate.tangent = glam::Vec4::X;
    mesh.vertices.push(duplicate);
    mesh.colors.push(mesh.colors[1]);
    mesh.faces[1][0] = 4;
    let count = |model: &SourceModel| {
        let config = ModelConfig::default();
        let plan = ModelPlan::new(&model.scene, &config).unwrap();
        let file = CpuBaker::default()
            .bake(model, &plan, &config, [0; 16])
            .unwrap();
        file.vertices()[&0].len()
    };
    assert_eq!(count(&model), 4);
    model.scene.materials[0].keep_uvs = true;
    assert_eq!(count(&model), 5);
    model.scene.materials[0].keep_uvs = false;
    model.meshes[0].colors[4] = Vec3::Y;
    assert_eq!(count(&model), 5);
}

#[test]
fn neighbouring_surfaces_keep_every_seam_vertex_at_the_coarsest_level() {
    const N: u32 = 12;
    let mut model = grid(N);
    let mut other = grid(N);
    let mut mesh = other.meshes.pop().unwrap();
    for v in &mut mesh.vertices {
        v.position.x += 1.;
    }
    let mut surface = other.scene.surfaces.pop().unwrap();
    surface.bounds = model::bounds(&mesh);
    model.meshes.push(mesh);
    model.scene.surfaces.push(surface);
    let mut placement = other.scene.placements.pop().unwrap();
    placement.surface = 1;
    model.scene.placements.push(placement);
    let mut config = ModelConfig::default();
    config.meshlets.max_triangles = 24;
    config.meshlets.max_vertices = 24;
    let plan = ModelPlan::new(&model.scene, &config).unwrap();
    for baker in builders() {
        let file = baker.bake(&model, &plan, &config, [1; 16]).unwrap();
        for (info, lod) in file.layout().lods.iter().zip(file.lods()) {
            let mut found = std::collections::BTreeSet::new();
            let mut workspace = Workspace::default();
            for (m, row) in lod.hierarchy.meshlets.iter().zip(&lod.table) {
                if lod.hierarchy.groups[m.group as usize].error != f32::MAX {
                    continue;
                }
                let bytes: &[u8] = bytemuck::cast_slice(&lod.stream[row.first_word as usize..]);
                let decoded = decode_meshlet_raw(
                    row.vertex_count as usize,
                    row.triangle_count as usize,
                    &bytes[..row.bytes as usize],
                    &mut workspace,
                )
                .unwrap();
                for v in decoded.vertices {
                    let p = file.vertices()[&info.surface].vertex(v as usize).position;
                    if p.x == 1. {
                        found.insert((p.y * N as f32).round() as u32);
                    }
                }
            }
            assert_eq!(
                found,
                (0..=N).collect(),
                "{baker:?} surface {}",
                info.surface
            );
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn worker_count_does_not_change_saved_data() {
    let model = grid(16);
    let mut config = ModelConfig::default();
    config.defaults.lod = Some(Use::Both.into());
    config.voxlets.finest = Some(0.125);
    config.voxlets.levels = Some(2);
    config.meshlets.max_triangles = 32;
    let plan = ModelPlan::new(&model.scene, &config).unwrap();
    for baker in builders() {
        let [serial, parallel] = [1, 2].map(|n| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap()
                .install(|| {
                    baker
                        .bake(&model, &plan, &config, [3; 16])
                        .unwrap()
                        .to_bytes()
                        .unwrap()
                })
        });
        assert!(serial == parallel, "{baker:?}");
    }
}

#[cfg(feature = "import")]
#[test]
fn each_voxel_part_has_a_separate_palette_limit() {
    let mut scene = grid(1).scene;
    scene.placements[0].node_part = Some("City".into());
    scene.materials[0].emissive = Vec3::Y;
    for i in 1..=256 {
        scene.materials.push(Material::default());
        scene.surfaces.push(Surface {
            material: i,
            ..scene.surfaces[0].clone()
        });
        scene.placements.push(Placement {
            surface: i,
            node: i,
            ..scene.placements[0].clone()
        });
    }
    let settings = "voxlets: { finest: 0.25, levels: 3 }\nshared_voxlets: { town: { finest: 0.5 } }\nparts:\n  City: ";
    for (policy, label) in [
        ("{ lod: [voxlets] }", "City"),
        ("{ lod: [meshlets, voxlets], split: 1 }", "City"),
        ("{ lod: [meshlets, town], split: 1 }", "town"),
    ] {
        let cfg = ModelConfig::from_yaml(&format!("{settings}{policy}")).unwrap();
        let error = ModelPlan::new(&scene, &cfg).expect_err("must reject 257 materials");
        let message = format!("{error:#}");
        assert!(
            message.contains(label) && message.contains("257") && message.contains("256"),
            "{message}"
        );
    }
    scene.placements.pop();
    let cfg = ModelConfig::from_yaml(&format!("{settings}{{ lod: [voxlets] }}")).unwrap();
    let plan = ModelPlan::new(&scene, &cfg).unwrap();
    assert_eq!(plan.parts[0].palette.len(), 256);
}

#[cfg(feature = "import")]
#[test]
fn mapped_voxel_finishes_survive_a_compact_file() {
    let mut model = grid(1);
    model.scene.materials[0] = Material {
        name: Some("Window".into()),
        clearcoat: 0.8,
        clearcoat_roughness: 0.2,
        clearcoat_texture: Some(0),
        clearcoat_roughness_texture: Some(0),
        roughness: 0.4,
        metallic: 0.8,
        reflectance: 0.6,
        metallic_roughness_texture: Some(0),
        emissive: Vec3::new(2., 1., 0.),
        emissive_texture: Some(1),
        ..Default::default()
    };
    let pixels = |srgb| Image {
        width: 2,
        height: 1,
        srgb,
        rgba: vec![255, 128, 0, 0, 0, 128, 255, 255],
    };
    model.images = vec![pixels(false), pixels(true)];
    let cfg = ModelConfig::from_yaml("voxlets: { finest: 0.25, levels: 2 }\ndefaults: { lod: [voxlets], compact: true }\nmaterials: { Window: { priority: 20 } }").unwrap();
    let plan = ModelPlan::new(&model.scene, &cfg).unwrap();
    let votes = plan.parts[0].votes(&model.scene, &cfg, &[0]);
    assert_eq!((votes[0].priority, votes[0].dim), (20., 1));
    let file = CpuBaker::Rust.bake(&model, &plan, &cfg, [0; 16]).unwrap();
    let loaded = ModelFile::from_bytes(&file.to_bytes().unwrap()).unwrap();
    let p = &loaded.layout().parts[0].palette;
    assert_eq!(p, &file.layout().parts[0].palette);
    assert_eq!(p.len(), 4);
    assert_eq!(p[0].metallic, 0.4);
    assert_eq!(p[0].clearcoat, 0.4);
    assert!((p[0].clearcoat_roughness - 0.2 * 128. / 255.).abs() < 1e-6);
    assert_eq!(p[0].reflectance, 0.6);
    assert!((p[0].roughness - 0.4 * 128. / 255.).abs() < 1e-6);
    assert!((p[0].glow - Vec3::new(1., 0.21586, 0.)).length() < 1e-4);
    for (entry, scale) in p[1..].iter().zip([0.125, 0.375, 0.625]) {
        assert_eq!(entry.glow, p[0].glow * scale);
        assert_eq!(entry.metallic, p[0].metallic);
    }
}

#[test]
fn bumps_become_roughness_after_filtering() {
    let mut model = grid(1);
    let m = &mut model.scene.materials[0];
    m.name = Some("Bark".into());
    m.roughness = 0.2;
    m.normal_texture = Some(0);
    model.images.push(Image {
        width: 8,
        height: 8,
        srgb: false,
        rgba: [236, 128, 195, 255, 19, 128, 195, 255].repeat(32),
    });
    let mut config = ModelConfig::default();
    config.materials.insert(
        "Bark".into(),
        MaterialSettings {
            compress: false,
            ..Default::default()
        },
    );
    let plan = ModelPlan::new(&model.scene, &config).unwrap();
    let file = CpuBaker::Rust
        .bake(&model, &plan, &config, [1; 16])
        .unwrap();
    let material = &file.layout().scene.materials[0];
    let normal = file.images()[material.normal_texture.unwrap()]
        .as_ref()
        .unwrap();
    let rough = file.images()[material.metallic_roughness_texture.unwrap()]
        .as_ref()
        .unwrap();
    assert_eq!(normal.info().format, TextureFormat::Rgba8);
    assert_eq!(rough.info().format, TextureFormat::Rgba8);
    assert_eq!(material.roughness, 1.);
    assert!(rough.bytes(0).unwrap()[1].abs_diff(51) <= 1);
    for k in 1..4 {
        let n = normal.bytes(k).unwrap();
        assert!(n[0].abs_diff(128) < 2 && n[2] > 253);
        assert!(rough.bytes(k).unwrap()[1] > 200);
        assert_eq!(rough.bytes(k).unwrap()[2], 255);
    }
}

#[cfg(feature = "bake-textures")]
#[test]
fn desktop_blocks_are_individually_readable() {
    let mut model = grid(1);
    let m = &mut model.scene.materials[0];
    m.name = Some("Leaves".into());
    m.cutoff = Some(0.43);
    m.color_texture = Some(0);
    m.normal_texture = Some(1);
    let (width, height) = (713, 391);
    model.images = vec![
        Image {
            width,
            height,
            srgb: true,
            rgba: [100, 200, 60, 128].repeat((width * height) as usize),
        },
        Image {
            width,
            height,
            srgb: false,
            rgba: [128, 128, 255, 255].repeat((width * height) as usize),
        },
    ];
    let mut config = ModelConfig::default();
    config.materials.insert(
        "Leaves".into(),
        MaterialSettings {
            max_texture: 512,
            ..Default::default()
        },
    );
    let plan = ModelPlan::new(&model.scene, &config).unwrap();
    let file = CpuBaker::Rust
        .bake(&model, &plan, &config, [1; 16])
        .unwrap();
    let mut bytes = file.to_bytes().unwrap();
    let open = |bytes: Vec<u8>| {
        pollster::block_on(ModelFile::open(std::sync::Arc::new(ranges::MemoryRanges(
            bytes.into(),
        ))))
        .unwrap()
    };
    let loaded = open(bytes.clone());
    assert!(loaded.to_bytes().is_err());
    assert_eq!(
        ModelFile::from_bytes(&bytes).unwrap().images(),
        file.images()
    );
    for (slot, kind) in [TextureFormat::Bc7, TextureFormat::Bc5, TextureFormat::Bc7]
        .into_iter()
        .enumerate()
    {
        let texture = loaded.images()[slot].as_ref().unwrap();
        let info = texture.info();
        assert_eq!(info.format, kind);
        assert_eq!(info.srgb, slot == 0);
        assert_eq!(info.width, 512);
        assert_eq!(info.height % 4, 0);
        assert_eq!(texture.first(), 2);
        assert!(texture.gpu_bytes(0) * 100 < 26 * 4 * u64::from(info.width * info.height) * 4 / 3);
        for level in 0..info.levels() {
            assert_eq!(texture.bytes(level).is_none(), level < 2);
            let data = pollster::block_on(texture.read(level)).unwrap();
            assert_eq!(data.len() as u64, info.bytes(level));
            assert_eq!(
                &*data,
                file.images()[slot].as_ref().unwrap().bytes(level).unwrap()
            );
        }
    }
    // A bad last mip must affect only its own deferred read.
    *bytes.last_mut().unwrap() ^= 1;
    let damaged = open(bytes);
    assert!(pollster::block_on(damaged.images()[2].as_ref().unwrap().read(0)).is_err());
}

#[test]
fn cutoffs_get_separate_chains() {
    let mut model = grid(1);
    let mut config = ModelConfig::default();
    config.materials.insert(
        "Leaf".into(),
        MaterialSettings {
            compress: false,
            ..Default::default()
        },
    );
    let m = &mut model.scene.materials[0];
    m.name = Some("Leaf".into());
    m.color_texture = Some(0);
    m.cutoff = Some(0.33);
    let mut second = m.clone();
    second.cutoff = Some(0.72);
    model.scene.materials.push(second);
    let mut mesh = grid(1).meshes.remove(0);
    mesh.material = 1;
    model.meshes.push(mesh);
    model.scene.surfaces.push(Surface {
        material: 1,
        ..model.scene.surfaces[0].clone()
    });
    model.scene.placements.push(Placement {
        surface: 1,
        node: 1,
        ..model.scene.placements[0].clone()
    });
    let size = 128;
    model.images.push(Image {
        width: size,
        height: size,
        srgb: true,
        rgba: (0..size * size)
            .flat_map(|i| {
                let uv = glam::Vec2::new((i % size) as f32, (i / size) as f32) + 0.5;
                [89, 169, 32, if (uv - 64.).length() < 48. { 255 } else { 0 }]
            })
            .collect(),
    });
    let plan = ModelPlan::new(&model.scene, &config).unwrap();
    let file = CpuBaker::Rust
        .bake(&model, &plan, &config, [1; 16])
        .unwrap();
    let maps = &file.layout().scene.materials;
    assert_ne!(maps[0].color_texture, maps[1].color_texture);
    let [a, b] = [0, 1].map(|i| file.images()[i].as_ref().unwrap());
    assert_eq!(a.bytes(0), b.bytes(0));
    if cfg!(feature = "bake-textures") {
        assert_ne!(a.bytes(2), b.bytes(2));
        for (t, cut) in [(a, 0.33), (b, 0.72)] {
            // Measure the alpha test over the bilinearly filtered card, including
            // fractional texel positions. The shader samples between texels.
            let coverage = |level| {
                let bytes = t.bytes(level).unwrap();
                let [w, h] = t.info().size(level);
                let alpha =
                    |x: u32, y: u32| bytes[4 * ((y % h) * w + x % w) as usize + 3] as f32 / 255.;
                let mut passes = 0;
                for j in 0..h * 8 {
                    let y = j / 8;
                    let v = ((j % 8) as f32 + 0.5) / 8.;
                    for i in 0..w * 8 {
                        let x = i / 8;
                        let u = ((i % 8) as f32 + 0.5) / 8.;
                        let row = |y| alpha(x, y) * (1. - u) + alpha(x + 1, y) * u;
                        passes += u32::from(row(y) * (1. - v) + row(y + 1) * v >= cut);
                    }
                }
                passes as f32 / (w * h * 64) as f32
            };
            for k in 1..=3 {
                assert!(
                    (coverage(k) - coverage(0)).abs() < 0.02,
                    "level {k} cutoff {cut}, got {}",
                    coverage(k)
                );
            }
        }
    }
}

#[test]
fn packed_occlusion_and_finish_share_the_filtered_texture() {
    let mut model = grid(1);
    let m = &mut model.scene.materials[0];
    m.normal_texture = Some(0);
    m.occlusion_texture = Some(1);
    m.metallic_roughness_texture = Some(1);
    m.roughness = 0.5;
    model.images = [[128, 128, 255, 255], [55, 160, 223, 255]]
        .map(|p| Image {
            width: 8,
            height: 8,
            srgb: false,
            rgba: p.repeat(64),
        })
        .to_vec();
    let mut config = ModelConfig::default();
    config.materials.insert(
        "*".into(),
        MaterialSettings {
            compress: false,
            ..Default::default()
        },
    );
    let plan = ModelPlan::new(&model.scene, &config).unwrap();
    let file = CpuBaker::Rust
        .bake(&model, &plan, &config, [1; 16])
        .unwrap();
    let m = &file.layout().scene.materials[0];
    assert_eq!(file.images().len(), 2);
    assert_eq!(m.occlusion_texture, m.metallic_roughness_texture);
    let t = file.images()[m.occlusion_texture.unwrap()]
        .as_ref()
        .unwrap();
    for mip in 0..t.info().levels() {
        assert_eq!(&t.bytes(mip).unwrap()[..4], &[55, 80, 223, 255]);
    }
}

#[test]
fn streamed_geometry_round_trips_without_changing_a_border_vertex() -> anyhow::Result<()> {
    use lodlets::ranges::MemoryRanges;
    use std::sync::Arc;
    let mut model = grid(120);
    // Preserve even vertices that never made it into a triangle.
    model.meshes[0].vertices.push(Vertex::at(Vec3::Y));
    model.meshes[0].colors.push(Vec3::Z);
    let mut config = ModelConfig::default();
    config.defaults.lod = Some(Use::Meshlets.into());
    config.meshlets.group_size = 4;
    let plan = ModelPlan::new(&model.scene, &config)?;
    let file = CpuBaker::Rust.bake(&model, &plan, &config, [1; 16])?;
    let lod = &file.lods()[0];
    for size in [16, 64, 128, 256] {
        let mut bytes = vec![];
        file.write_with_page_bytes(&mut bytes, size << 10)?;
        assert_eq!(ModelFile::from_bytes(&bytes)?, file);
        let open = |data: Vec<u8>| {
            pollster::block_on(ModelFile::open(Arc::new(MemoryRanges(data.into()))))
        };
        let lazy = open(bytes.clone())?;
        assert!(lazy.vertices().is_empty() && lazy.lods()[0].stream.is_empty());
        assert!(lazy.to_bytes().is_err());
        let pages = lazy.pages();
        assert!(pages.len() > 1 && pages[0].pinned);
        let mut groups = vec![false; lod.hierarchy.groups.len()];
        let vertices = &file.vertices()[&0];
        let stride = vertices.format().stride();
        let mut workspace = Workspace::default();
        let mut palette = std::collections::HashMap::new();
        assert!(pages.iter().any(|page| page.shared_vertices() > 0));
        for (i, page) in pages.iter().enumerate() {
            assert_eq!(page.unread() == 0, page.pinned);
            assert_eq!(page.pinned, page.parents.is_empty());
            assert!(page.parents.iter().all(|&p| p < i));
            for g in page.groups.clone() {
                assert!(!std::mem::replace(&mut groups[g], true));
            }
            let data = pollster::block_on(page.read())?;
            assert_eq!(data.words.len() as u64 * 4, page.gpu_bytes());
            let mut v = 0;
            for (j, row) in data.words[page.first_vertex() as usize..]
                .chunks_exact(stride + 1)
                .enumerate()
            {
                assert!(
                    palette
                        .insert(page.vertex_base + (j * (stride + 1)) as u32, row.to_vec())
                        .is_none()
                );
            }
            let mut t = data.first_triangle as usize;
            for m in page.meshlets.clone() {
                let row = lod.table[m];
                let encoded: &[u8] = bytemuck::cast_slice(&lod.stream[row.first_word as usize..]);
                let src = decode_meshlet_raw(
                    row.vertex_count as usize,
                    row.triangle_count as usize,
                    &encoded[..row.bytes as usize],
                    &mut workspace,
                )?;
                for (j, &id) in src.vertices.iter().enumerate() {
                    let a = 1 + id as usize * stride;
                    let vertex = &palette[&data.words[v + j]];
                    assert_eq!(&vertex[..stride], &vertices.words()[a..a + stride]);
                    assert_eq!(vertex[stride], file.colors()[&0][id as usize].0);
                }
                for word in src.triangles {
                    assert_eq!(word, data.words[t] & 0xffffff);
                    t += 1;
                }
                v += src.vertices.len();
            }
            assert_eq!(v, data.first_triangle as usize);
        }
        assert!(groups.into_iter().all(|g| g));
        let index = pages.iter().position(|p| !p.pinned).unwrap();
        let table = file::container::Table::decode(file::MAGIC, &bytes)?;
        let offset = table
            .sections
            .iter()
            .find(|s| s.kind == 15 && s.index == index as u32)
            .unwrap()
            .offset;
        assert!(offset >= table.head);
        bytes[offset as usize] ^= 1;
        assert!(ModelFile::from_bytes(&bytes).is_err());
        let damaged = open(bytes)?;
        assert!(pollster::block_on(damaged.pages()[index].read()).is_err());
        assert!(pollster::block_on(damaged.pages()[0].read()).is_ok());
    }
    Ok(())
}

#[cfg(feature = "parallel")]
#[test]
fn scattered_faces_keep_referenced_vertices_and_colours_in_source_order() -> anyhow::Result<()> {
    let mut model = grid(182);
    let input = &mut model.meshes[0];
    let mut state = 31u32;
    for i in (1..input.faces.len()).rev() {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        input.faces.swap(i, state as usize % (i + 1));
    }
    let count = input.vertices.len();
    input.vertices.push(Vertex::at(Vec3::new(0.5, 0.5, 0.25)));
    input.colors.push(Vec3::Y);
    let config = ModelConfig::default();
    let plan = ModelPlan::new(&model.scene, &config)?;
    let run = |workers| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()?
            .install(|| CpuBaker::RustParallel.bake(&model, &plan, &config, [3; 16]))
    };
    let file = run(1)?;
    let vertices = &file.vertices()[&0];
    assert_eq!(vertices.len(), count);
    for i in 0..count {
        assert_eq!(
            vertices.vertex(i).position,
            model.meshes[0].vertices[i].position
        );
        assert_eq!(
            file.colors()[&0][i],
            VertexColor::pack(model.meshes[0].colors[i])?
        );
    }
    assert!(run(4)?.to_bytes()? == file.to_bytes()?);
    model.meshes[0].faces[1][2] = u32::MAX;
    assert!(
        CpuBaker::RustParallel
            .bake(&model, &plan, &config, [3; 16])
            .is_err()
    );
    Ok(())
}
