//! Run the actual batch command on a generated alpha-masked, instanced card.
#[allow(dead_code)]
#[path = "../../../crates/lodlets/tests/glb/mod.rs"]
mod glb;

use lodlets::ModelFile;
use serde_json::json;
use std::{fs, process::Command};

fn cards() -> Vec<u8> {
    let mut glb = glb::Glb::default();
    let pos = glb.floats(&[[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]]);
    let uv = glb.floats(&[[0., 0.], [1., 0.], [1., 1.], [0., 1.]]);
    let indices = glb.indices(&[0, 1, 2, 0, 2, 3]);
    let pixels = glb.png(2, &[[0, 255, 0, 255], [255, 0, 0, 0]]);
    glb.finish(json!({
        "scene":0,"scenes":[{"nodes":[0,1]}],"nodes":[{"mesh":0},{"mesh":0,"translation":[0,0,0.5]}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":pos,"TEXCOORD_0":uv},"indices":indices,"material":0}]}],
        "images":[{"bufferView":pixels,"mimeType":"image/png"}],"textures":[{"source":0}],
        "materials":[{"alphaMode":"MASK","doubleSided":true,"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}]
    }))
}

#[test]
fn batch_without_a_graphics_device() {
    let root = std::env::temp_dir().join(format!("lodlets-headless-{}", std::process::id()));
    fs::create_dir_all(&root).unwrap();
    let path = root.join("leaf.glb");
    fs::write(&path, cards()).unwrap();
    let run = |backend: &str| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_lodlets"));
        cmd.env("WGPU_BACKEND", "empty")
            .env("RAYON_NUM_THREADS", "2")
            .arg("bake")
            .arg(&path);
        if !backend.is_empty() {
            cmd.args(["--backend", backend, "--force"]);
        }
        let out = cmd.output().unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    };
    for (recipe, meshes, fields) in [
        ("defaults: { lod: [meshlets] }", 1, 0),
        ("defaults: { lod: [voxlets], opaque: false }", 0, 1),
        (
            "defaults: { preset: foliage, lod: [meshlets, voxlets, tree], compact: true, opaque: false }\nshared_voxlets: { tree: { finest: 0.25, compact: true, opaque: false } }",
            1,
            2,
        ),
    ] {
        fs::write(
            path.with_extension("lodrecipe.yml"),
            format!("voxlets: {{ finest: 0.125, levels: 3 }}\n{recipe}\n"),
        )
        .unwrap();
        for backend in [
            "",
            "cpu",
            "cpu-parallel",
            #[cfg(feature = "native-meshopt")]
            "native",
        ] {
            run(backend);
            let file = ModelFile::read(path.with_extension("lodlets")).unwrap();
            assert_eq!(file.lods().len(), meshes);
            assert_eq!(file.voxels().iter().flatten().count(), fields);
            for set in file.voxels().iter().flatten() {
                assert_eq!(set.source_hash(), file.fingerprint());
                assert!(set.levels().iter().any(|l| l.entry.occupied > 0));
                if fields == 2 {
                    assert!(set.levels()[0].packed());
                }
            }
            if meshes > 0 {
                assert_eq!(file.images()[0].as_ref().unwrap().bytes(0).unwrap()[7], 0);
            }
        }
        assert!(run("").contains("up to date"));
        let output = path.with_extension("lodlets");
        let mut bytes = fs::read(&output).unwrap();
        bytes[8..12].copy_from_slice(&2u32.to_le_bytes());
        fs::write(&output, bytes).unwrap();
        let rebuild = Command::new(env!("CARGO_BIN_EXE_lodlets"))
            .env("WGPU_BACKEND", "empty")
            .args(["bake"])
            .arg(&path)
            .output()
            .unwrap();
        let warning = String::from_utf8(rebuild.stderr).unwrap();
        assert!(rebuild.status.success(), "{warning}");
        assert!(warning.contains("leaf.lodlets"), "{warning}");
        assert!(warning.contains("format version 2, but this LODlets reads version 1. Bake the model again. You can also update LODlets."), "{warning}");
        ModelFile::read(output).unwrap();
        assert!(run("").contains("up to date"));
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn dry_run_lists_names_even_if_the_recipe_fails() {
    let root = std::env::temp_dir().join(format!("lodlets-dry-run-{}", std::process::id()));
    fs::create_dir_all(&root).unwrap();
    let path = root.join("card.glb");
    fs::write(&path, cards()).unwrap();
    let recipe = path.with_extension("lodrecipe.yml");
    let run = |text: &str| {
        fs::write(&recipe, text).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_lodlets"))
            .args(["bake", "--dry-run"])
            .arg(&path)
            .output()
            .unwrap();
        let [stdout, stderr] = [out.stdout, out.stderr].map(|s| String::from_utf8(s).unwrap());
        (out.status.success(), stdout, stderr)
    };

    // Both runs should list names, even though the second recipe omits the required voxel size.
    for (text, works) in [
        ("parts: { Leaf: {} }", true),
        ("parts: { Leaf: {} }\ndefaults: { lod: [voxlets] }", false),
    ] {
        let (success, stdout, stderr) = run(text);
        assert_eq!(success, works, "{stderr}");
        assert!(stdout.contains("2 placements"), "{stdout}");
        assert!(stdout.contains("nothing: \"Leaf\""), "{stdout}");
        assert_eq!(stdout.contains("output: "), works, "{stdout}");
        assert!(!path.with_extension("lodlets").exists());
    }
    fs::remove_dir_all(root).unwrap();
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "needs a GPU"]
fn hybrid_bakes_the_fields_on_the_device() {
    let root = std::env::temp_dir().join(format!("lodlets-hybrid-{}", std::process::id()));
    fs::create_dir_all(&root).unwrap();
    let path = root.join("leaf.glb");
    fs::write(&path, cards()).unwrap();
    fs::write(
        path.with_extension("lodrecipe.yml"),
        "voxlets: { finest: 0.125, levels: 2 }\ndefaults: { lod: [meshlets, voxlets], opaque: false }",
    )
    .unwrap();
    let run = |backend: &str| {
        let out = Command::new(env!("CARGO_BIN_EXE_lodlets"))
            .arg("bake")
            .arg(&path)
            .args(["--backend", backend, "--force"])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        ModelFile::read(path.with_extension("lodlets")).unwrap()
    };
    let cpu = run("cpu-parallel");
    let hybrid = run("hybrid");
    assert_eq!(hybrid.lods(), cpu.lods());
    assert_eq!(hybrid.vertices(), cpu.vertices());
    let levels = |m: &ModelFile| {
        m.voxels()[0]
            .as_ref()
            .unwrap()
            .levels()
            .iter()
            .map(|l| l.entry.occupied)
            .collect::<Vec<_>>()
    };
    assert_eq!(levels(&cpu), levels(&hybrid));
    fs::remove_dir_all(root).unwrap();
}
