# Plan, bake and save models on the CPU

`lodlets` needs no shader compiler, engine or GPU. With a checkout beside your
app, add these dependencies.

```toml
[dependencies]
lodlets = { path = "../lodlets/crates/lodlets", features = ["cpu-meshlets"] }
glam = "0.34"
anyhow = "1"
```

For a quick bake, supply an indexed triangle and two voxel sizes in model units.
This example encodes the result as a one-part `.lodlets` file and reads it back in memory.

```rust
use glam::Vec3;
use lodlets::{ModelFile, StoredVoxels};
use lodlets::bake::{Material, Settings, Source, Vertex};

fn main() -> anyhow::Result<()> {
    let triangle = Source::single(
        [Vec3::ZERO, Vec3::X, Vec3::Y].map(Vertex::at).to_vec(),
        vec![[0, 1, 2]],
        Material::opaque(Vec3::ONE),
    );
    let prepared = triangle.prepare()?;
    let voxels = prepared.bake(&[0.125, 0.25], Settings::default())?;
    assert_eq!(voxels.levels().len(), 2);
    println!("{} occupied cells", voxels.levels()[0].occupied());

    let model = ModelFile::from_voxels(StoredVoxels::new(&voxels, false))?;
    let bytes = model.to_bytes()?;
    assert_eq!(ModelFile::from_bytes(&bytes)?, model);
    Ok(())
}
```

## Bake a complete model

Enable `cpu-meshlets` for the complete CPU baker. Voxel-only baking also works
without that feature. Use `import` to load glTF and YAML and `parallel` to
use Rayon. Pass the same config to import, planning and baking.

```rust
pub fn bake_model(
    model: &lodlets::SourceModel,
    config: &lodlets::ModelConfig,
    identity: &[u8],
) -> anyhow::Result<ModelFile> {
    let plan = lodlets::ModelPlan::new(&model.scene, config)?;
    let fingerprint = config.fingerprint(identity)?;
    lodlets::cpu::CpuBaker::Rust.bake(model, &plan, config, fingerprint)
}
```

Use `lodlets::file_identity(path)?` with `import`, or supply bytes identifying
every input of a generated model. Recompute the identity when any input changes.
With `parallel`, the default is `CpuBaker::RustParallel`. It splits large
surfaces into batches and runs them on the current Rayon pool. Without
`parallel`, the default is `CpuBaker::Rust`, which uses the original grouping
algorithm. Both use the default per-call meshoptimizer workspace limits.
A caller that shares a configured builder across models can pass it to
`CpuBaker::Batched`. See [CPU and GPU meshlets](meshoptimizer.md).
`CpuBaker::Native` with `native-meshopt` builds the C++ meshoptimizer library
through the `meshopt` crate. All builders produce the same file format.

## Read and write `.lodlets` files

The eight-byte `LODLETS\0` signature is followed by a little-endian `u32`
format version, currently 1. All readers check both before parsing the index.
If the version differs, bake the model again. A newer file may also work
with an updated reader. During development, use `lodlets bake --force` after
format changes even if the version stays at 1.

Use `model.save(path)` and `ModelFile::read(path)` on disk, or `model.write(out)`
for any `std::io::Write` destination. Pass `true` to `StoredVoxels::new` to
compact the finer levels. The same reader handles triangle-only and mixed models.

Use `model.recipe()` to recover the `ModelConfig` used for the bake, including
presets, ordered part rules and explicit overrides. Both full and streamed reads
load the recipe with the model description. For raw voxel data,
`ModelFile::from_voxels` derives a recipe from the stored levels and uses one matte
finish. To extract a voxel part with its materials intact, use
`ModelFile::from_voxels_with_palette` with that part's palette.

Inspect `layout()`, `vertices()`, `colors()`, `lods()`, `voxels()` and `images()`
or assemble a model from baked data with `ModelFile::new`. Rust validates
the meshlet hierarchy, table and stream sizes. A full read preserves the
encoded meshlet lists. Repacking into pages also decodes their indices to find
which vertices belong to each page.
[The wgpu toolkit](renderer.md) unpacks these lists for drawing.

For a static web server, follow [the HTTP range requirements](renderer.md#serve-a-model-with-http-ranges).
For large files, [open a range source](renderer.md#load-a-model) with
`ModelFile::open`. It reads the meshlet hierarchy, coarse [triangle pages](triangle-pages.md),
small texture levels and coarse voxels up front. When `pages()` is nonempty,
the packed vertices and encoded list data belong to the pages. The corresponding
whole-surface arrays are empty. Read a page with `page.read().await?`.
Fetch a finer voxel level with `level.read().await?` and call `decode` on the result to
check the field and receive its bytes in order. Discard those bytes if decoding
fails. To save a complete copy, start with `read` or `from_bytes`.

## Plan a model and move the camera

Run the [complete example](../crates/lodlets/examples/plan.rs) with
`cargo run -p lodlets --example plan`. It builds a model, prints the plan,
bakes its voxel part and checks three views at 16, 32 and 64 units.

1. Put geometry in `SourceModel`. Its `ModelScene` describes surfaces, materials
   and placements. Resolve part rules with `ModelPlan::new`. Each part uses triangles,
   voxels or both. `ModelLayout` describes the baked arrangement.
2. Use `Part::source` for parts that need voxels. A prepared source exposes a
   borrowed `view()` of its validated inputs. The `parallel` feature enables
   Rayon for CPU baking. Enable `import` for glTF, tangents and YAML.
3. Track placed objects with `Scene`. Keep object and view IDs stable, and call
   `advance` once per frame before evaluating any camera.
4. Supply `handoff::Resident` or implement `handoff::Levels`. A decision of
   zero gives triangles every sample. `rules::ALL` gives them all to voxels.
   Resolve `rules::UNDECIDED` with the [shader handoff](shaders.md#own-each-sample-once).
   The `selection` module also exposes meshlet limits and voxel budgeting.
