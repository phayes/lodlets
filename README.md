<p align="center">
  <img src="assets/logo/logo.png" width="373" alt="Three smiling tree creatures with triangle-mesh trunks and voxel crowns">
</p>
<p align="center">
  <img src="assets/logo/wordmarks/leafy.png" width="293" alt="LODlets">
</p>

LODlets is a hybrid level of detail (LOD) system that combines the best of both meshlets and voxlets.

 - Close up, all geometry is rendered using full meshes 
 - At middle distances, it splits:
    - solid objects are rendered using meshlets
    - sparse objects are rendered using voxlets (hierarchical voxels mips)
 - At very far distances, voxlets are baked back into meshlets at runtime.

LODlets has four levels of APIs:

1. A [WESL shader toolkit](docs/shaders.md) for building your own LOD system with meshlets, voxlets and lodlets.
2. A general purpose [Rust crate `lodlets`](docs/rust.md).
3. A more specialized [wgpu crate](docs/renderer.md), but still pretty general.
4. A ready-to-use [bevy plugin](docs/implementation.md).


**LODlets is pre-alpha.** The GPU APIs require a [fork of wgpu](docs/renderer.md#add-it-to-your-app),
and the plugin requires a [fork of Bevy](docs/implementation.md#add-to-a-bevy-app).
The API and format can change. See [what works so far](docs/early-alpha.md).

![A trail through trees and rocks overlooking a forested valley in Wooded Ridge](docs/ridge.webp)

## Try it

Run this from the repository root. The example makes its own bush and rock.

```sh
cargo run --release -p bevy_lodlets --example model
```

Press **C** to colour the meshlets orange and the voxels blue. Hold **S** to
zoom out. Watch the leaves turn blue while the rock stays orange. Hold **W**
to zoom back in.

### Wooded Ridge

First [download and convert the two tree models](docs/test-assets.md#rebuild-the-pair).
On the first run, Ridge prepares the models for drawing and saves them for later.
This step, called baking, takes under a minute on an M1 Max.

The first command starts you on the trail. The second starts you at the overlook
with more than 4,000 trees across the valley.

```sh
cargo run --release --locked -p bevy_lodlets --example ridge
cargo run --release --locked -p bevy_lodlets --example ridge -- --wooded --view overlook
```

Press **Space** to pause the walk, wind and moving lights. Use **WASD** to fly and drag with the left
mouse button to look around. Press **F** for a distant view and **C** to see
far meshes in pink. Press **R** to return to the trail.

Use the **Quality** panel on the right. Press **H** to hide or show it.

* Check **Sky occlusion** or **Voxel shadows** to compare lighting from the
  same spot. The viewer prepares and caches separate lighting data on first use.
  Try [sky occlusion](docs/sky-occlusion.md) under the pines with `--wooded --view pines`,
  or [voxel shadows](docs/voxel-shadows.md) with `--wooded --night fire --view slope`
  or `--wooded --sunset half --view overlook`.
* Drag **GPU time, ms** or **Memory, MiB**, or click a number, type a value and
  press **Enter**. Changing a value enables that [budget](docs/budgets.md).
  Use the **On/Off** buttons to compare with the same values saved.
* With **GPU time** on, detail returns whenever the GPU has room, even while
  flying. Check [**Sharpen**](docs/budgets.md#sharpen) to allow extra GPU time
  when the view moves slowly. Try **Extra GPU** at 25%, **Delay** at 500 ms
  and **Target ramp** at 5000 ms. A 16 ms target can then rise to 20 ms.
  GPU pressure can slow or pause the ramp.
* Choose **Max** for the most detail, **Low** for speed, or **High** or **Medium**
  for a balance. Presets keep both budgets. Drag the sliders to adjust scenery
  and shadows. Cell width and memory changes apply when you release the mouse.

## Use your own models

Open [LODlets Studio](docs/models.md#lodlets-studio) to inspect parts, edit a bake recipe
and compare the original to the bake. Save the recipe beside `pine.glb` as
`pine.lodrecipe.yml` or share `lodrecipe.yml` across a folder. Each `.lodlets`
file also contains its recipe. Omit the path to choose a model in Studio.

```sh
cargo run --locked -p lodlets_cli -- studio pine.glb
```

For a server without graphics drivers, build just the CPU batch baker.

```sh
cargo run --release --locked -p lodlets_cli --no-default-features -- bake pine.glb
```

[Bake a glTF model](docs/models.md#bake-a-gltf-model) or
[bake triangles already on the GPU](docs/models.md#bake-a-model-already-on-the-gpu).
Then use the same model in [Bevy](docs/implementation.md#add-to-a-bevy-app)
or [your wgpu renderer](docs/renderer.md#load-a-model).

### Let an agent help

These skills teach a coding agent to work on bake recipes with you. Copy the folders into your
project's skills folder, such as `.claude/skills/` for Claude Code.

- [`lodlets-recipe`](skills/lodlets-recipe/SKILL.md) writes a first recipe for a model or a folder.
- [`lodlets-tune`](skills/lodlets-tune/SKILL.md) improves a recipe with you, one change at a time.
- [`lodlets-diagnose`](skills/lodlets-diagnose/SKILL.md) finds the setting behind something that looks
  wrong or runs slowly.

## License

You may use the code in this repository under either the [MIT License](LICENSE-MIT)
or the [Apache License, Version 2.0](LICENSE-APACHE), at your option.

Third-party assets retain their own terms. See the [test asset credits and reuse terms](docs/test-assets.md#source-and-reuse).
Studio includes a [Bevy-compatible copy of bevy_egui](vendor/bevy_egui/README.md)
under its [MIT license](vendor/bevy_egui/LICENSE).
