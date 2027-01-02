# Combined models

A combined model draws triangles near the camera and voxels further away, from one asset.
A recipe controls how each part behaves. The trunk of a tree can stay triangles at
every distance while its leaves turn into voxels.

```text
          near            middle          far               further
leaves    triangles   →   voxels      →   far mesh      →   simpler, then gone
trunk     triangles   →   simpler     →   simpler still →   gone
```

The trunk can also turn into voxels far away, [together with the leaves](#draw-whole-trees-as-voxels).

Triangles are drawn as *meshlets*, small groups that are left out or simplified separately.
The far mesh is optional. It draws the voxels of many models, such as the trees in one part
of a forest, as a single mesh.

This guide uses Bevy. To draw the same models without it, see
[build your own renderer](renderer.md).

There are two ways to make a combined model. Both use the same settings and give the same
result.

| | Input | Result |
| --- | --- | --- |
| [Bake a glTF model](#bake-a-gltf-model) | A glTF file | A `.lodlets` file, loaded like any other asset |
| [Bake a model already on the GPU](#bake-a-model-already-on-the-gpu) | Triangles in GPU buffers | Buffers ready to draw. No files, and no triangles on the CPU. |

## Try it

The example makes its own models, so there is nothing to download.

```sh
cargo run --release --example model
cargo run --release --example model -- --grow
```

The first bakes a small bush and a rock on the CPU from a glTF file made in memory. The second grows a
tree with a compute shader, then bakes and draws it without copying it to the CPU.

Press **S** to zoom out and **W** to zoom in. Press **C** to show meshlets in orange, voxels
in blue and far meshes in pink. For parts that have both, **1** always shows triangles, **2**
always shows voxels, and **3** goes back to choosing by distance. Press **Q** to change the
[quality](#choose-a-quality). Add `--wind` to let the triangles sway.

To see a far mesh, draw many copies:

```sh
cargo run --release --example model -- --grow --copies 16 --far 0.3
```

## LODlets Studio

Open a single `.glb`, `.gltf` or `.lodlets` with **Open**, drag it into the window or
pass its path to `lodlets studio`. To try it with the sample bush and rock, run

```sh
cargo run --release --example model -- --save target/sample
cargo run --locked -p lodlets_cli -- studio target/sample/bush.glb
```

To install the command, use `cargo install --locked --path tools/model_bake`.
For the batch baker alone, add `--no-default-features`. Studio bakes on a CPU
worker and uses the GPU for the preview.

1. **Inspect the original.** The left panel opens with **Parts** grouped **By Material**.
   You can also group by object, mesh, explicit part name or rule.
   Pick a row or click the model to see its names, properties and
   winning rule. **Isolate** hides the other groups and **Frame** zooms to the selection.
2. **Edit on the right.** Use a suggested name from the inspector or enter a pattern
   and choose **Add**. The numbers count placements assigned to each rule. Choose
   **Show** to highlight all matches on the original. Select a rule or **Defaults**,
   choose a [**Part preset**](#part-presets) and adjust individual settings.
   **Edit YAML** shows every setting, including
   default and inherited values. Unedited fields keep inheriting. Set a field to
   `null` to clear an override. **Save recipe** writes compact YAML without comments.
3. **Bake preview** builds the model in memory. Press **C** to compare the two
   versions from the same camera. **Default** uses daylight and shadows,
   **Reference** uses a plain background, **Wire** outlines triangles and voxel
   cells, and **Parts** colours groups on the original. Open **Lighting** at the
   top right of the viewer to change the sun, intensity and background or shadows.
4. **Export .lodlets** saves the preview and embeds the recipe used to bake it.
   Changing the recipe marks the old bake out of date until you bake again or
   undo the change.

Drag to orbit, right-drag to pan and scroll to zoom. **F** fits the whole model,
**Space** spins it, **I** toggles isolation, and **Esc** clears the selection.
Use Ctrl (Cmd on macOS) with **O**, **S**, **B** or **Z** to open, save the recipe,
bake or undo. Press Ctrl/Cmd+Shift+Z to redo.

Opening `pine.glb` in Studio looks for `pine.lodrecipe.yml`, then `lodrecipe.yml`
in the same folder. If neither exists, Studio uses the recipe in `pine.lodlets`
when available, then the defaults.

Opening `pine.lodlets` always restores the embedded recipe, even if a nearby
YAML file has changed. It preserves rule order, unused rules, presets and explicit
overrides. YAML comments and formatting are omitted. Studio looks for a same-name
original. Without it, use **View YAML** to inspect the settings and **Save recipe**
to recover an editable YAML file. Use **Locate original** to compare and rebake.

### Inspect the runtime shader

**Runtime Shader** on the left changes how Studio draws the last bake. These
settings leave the recipe and exported file unchanged. The default recipe bakes
only meshlets. To compare representations, choose **Both** for a rule on the
right, set voxel sizes if prompted, then choose **Bake preview**.

Try the sample bush with **Color by representation** enabled. **Meshlets** shows
the leaves as orange triangles. **Voxlets** shows them as blue voxel cells. The
wood and rock stay orange because their rules bake only meshlets. **Auto** moves
between the two as the leaves shrink on screen. Zoom out or raise **LOD bias**
to see the transition. Shared voxel sets can also replace several parts at once.

In **Baked**, the bottom right shows **In view** counts for the camera, excluding
shadow passes. Triangles come from the meshlets drawn. Voxlets count occupied
cells at the levels drawn for the voxel parts, including hidden cells and parts
in transition. The GPU reports these counts a few frames late. The totals on
the left cover the original triangles and all stored levels.

#### See how long a frame takes

Turn on **Timings** below the viewer, then move a setting and watch the numbers and the graph.
Each number is the average of the last second, with the slowest frame of that second beside it.
Nothing is measured while the timings are hidden.

| Number | What it covers |
| --- | --- |
| GPU | Drawing the preview, including Bevy's lighting, sky and effects. It leaves out Studio's own panels and the GPU work to load detail, build far meshes and merge world chunks. |
| Frame | The time from one frame to the next, and the frames per second. It includes waiting for the screen, so it often stays the same when a setting gets cheaper. |
| LODlets CPU | What LODlets does on the CPU to load detail and prepare the frame. |

**Split** estimates how the GPU time divides into triangles, voxels, shadows and the rest.
On Apple GPUs, measuring the parts makes each one wait for the one before, so the whole frame can
take a little longer. The time to choose what to draw can also count towards the next part there.

Studio pauses the split while **Limit GPU time** is on, because the extra work would count towards
the limit. If a frame has too many steps to time them all, Studio says that the split is incomplete
and hides its times. The GPU total above it is still right.

To compare two settings, wait a second and choose **Remember**. Then change the setting, for example
from **Max** to **Low**. Studio shows the difference with its sign, such as “−6.20 ms (−51%)”.
Both times only count frames of exactly the scene on screen, so you can't compare while the camera
or the turntable moves or copies arrive. Frames in which the baked model was still loading don't
count.

You can change the quality, the thresholds, **LOD bias**, **Meshlets** or **Voxlets**, the budgets
and the world chunks. Studio says “The scene changed too” if something else is different:

- the model or its bake
- the number of copies shown, their number in the **Copies** slider, or their layout
- the camera, the view mode, the ground, the light or the shadows
- the size of the preview
- **Split**

If the GPU can't measure time, Studio says so and only shows the other two numbers. A GPU can also
slow itself down to save power when it has little to do. Small differences in a light scene may come
from that. To publish numbers, use the
[benchmarking rules](../.claude/skills/benchmarking/SKILL.md) instead.

#### Fill the scene with copies

Settings matter most in a busy scene. In **Baked**, open **Copies** on the left and raise
**Copies**, up to 10,000. They are only for viewing. The recipe and the exported file stay the same.

- **Spacing** is the distance between neighbours in widths of the model. Below 1× they overlap,
  which is the hardest case for voxels.
- Copies turn at random and vary in size by up to 15%. **Line up** makes them all alike. The
  arrangement is always the same, so you can compare two settings, and adding copies never moves the
  ones that are there.
- **F** shows the whole crowd, and **W A S D** moves through it. Drag to look from above.

Studio adds copies in small steps. It stops while frames take longer than 100 ms and carries on when
you choose cheaper settings or look at a smaller part.

#### Change the detail

**Pixel thresholds** shows **Camera** and **Shadows** together.
The [quality presets](#choose-a-quality) set both groups. **LOD bias** multiplies
only the four camera thresholds, measured in screen pixels.

| Camera | What happens when you raise it |
| --- | --- |
| Triangle error | Allows a larger difference from the original surface, so fewer triangles may be drawn. |
| Voxel size | Allows wider cells on screen, so the renderer can use coarser baked levels. |
| Switch | Moves the Auto transition closer. Halfway through, the finest voxel spans this many pixels times the part’s `switch_scale` and LOD bias. |
| Fade | Fades small meshlet-only placements sooner. The part’s `fade_scale` also scales this width. |

Use **Default** view and enable **Shadows** in **Lighting** to adjust the
shadow thresholds. These use shadow map pixels.

| Shadows | What happens when you raise it |
| --- | --- |
| Triangle error | Simplifies the geometry casting shadows. Thin branches and leaves may lose their shadows. |
| Voxel size | Allows coarser voxels in shadow maps, which can make edges look blocky. |
| Switch | Lets shadows switch to voxlets while the camera still draws triangles in **Auto**. Set it to zero to follow the camera. |

Setting the camera’s **Triangle error** or **Voxel size** to zero also forces
the finest available detail for that representation in shadows.

### Compare glass with the bake

Open the [test pawn](../assets/test/pawn.glb) with

```sh
cargo run --locked -p lodlets_cli -- studio assets/test/pawn.glb
```

In **Original**, orbit the pawn to see the glass top bend the light from the
ground and sky. Choose **Bake preview** and press **C** to compare. The baked
top is opaque. The body keeps the same material in both views.

**Default** and **Reference** preview glass using screen-space refraction.
Studio reads the transmission factor, thickness, attenuation colour and distance,
and index of refraction from glTF. It ignores transmission and thickness maps.
The baker ignores both `KHR_materials_transmission` and `KHR_materials_volume`.

## Bake a glTF model

### 1. Name the parts

A key under `parts` can match a custom property or a name in the model. The first match wins.

1. A custom property named `bake_part`, on the node, then the primitive (the triangles of a
   mesh that share a material), then the mesh, then the material. In Blender,
   add it under **Custom Properties** and turn on **Include › Custom Properties** when exporting
   glTF.
2. A name. If no property is present, the baker checks node, mesh and material names.

Part keys are case-sensitive. An exact match always wins. With several exact name
matches the node wins, then the mesh, then the material. Otherwise the first glob
in recipe order that matches any candidate wins. An explicit `bake_part` is the only
candidate when present and must match a key.

```yaml
voxlets:
  finest: 0.02
  levels: 4
parts:
  Leaf.*:    { lod: [meshlets, voxlets], keep_area: 0.8 }
  "*_bark":  { lod: [meshlets] }
  Leaf.003:  { lod: [meshlets] }
```

`Leaf.001` and `Leaf.002` share the `Leaf.*` rule. The exact `Leaf.003` overrides
it even though it comes last. `Leaf.old_bark` matches both patterns, so it uses
`Leaf.*`. Quote keys that start with `*` in YAML. A `*` matches any number of
characters, `?` matches one and `[abc]` matches one of the listed characters.

Anything without a matching rule uses the settings under `defaults`.

#### Vary the colours

Copies of one mesh can have different colours and still share their triangles. The leaves of a
tree can be darker inside its crown, for example.

| Colour | Where to put it in glTF | Where to put it in GPU buffers |
| --- | --- | --- |
| For each vertex | The first set of vertex colours, `COLOR_0`. Their opacity isn't used. | `GeneratedMesh::colors` |
| For each copy | A custom property named `bake_color` on the node, such as `[1.2, 0.8, 0.3]` | `GeneratedPlacement::color` |

The final colour is the texture × the material's colour × the vertex colour × the copy's colour.
All are linear, not sRGB. Single values can exceed 1, because only the final colour is limited
to 1. Voxels and far meshes have the final colour baked in, so they match the triangles.

In a copy's colour, avoid a channel that is hundreds of times smaller than the others. It can be
rounded to zero.

**A copy's colour applies to its whole mesh.** If the wood and leaves of a twig need different
colours, make them separate nodes with a mesh each. `bake_color` doesn't affect child nodes.

### 2. Write the settings

Write the recipe in YAML beside the model. The batch command looks for
`pine.lodrecipe.yml` for `pine.glb`, then `lodrecipe.yml` for the folder.
Use `--config` to choose a different file. With no recipe, the batch command uses
the defaults.

See the commented recipes for [a tree](recipes/tree.yml), [a yard of different models](recipes/yard.yml)
and [all settings and their defaults](recipes/reference.yml). When changing a recipe,
rebake the model and replace any saved copies. Unknown settings stop the bake.

#### Part presets

Choose a preset by how the geometry should simplify. For example, give the trunk
and fine twigs separate rules even if they use the same bark texture. A preset
leaves the source material and its textures alone.

```yaml
voxlets:
  finest: 0.05
  levels: 3
defaults: { preset: solid }
parts:
  Trunk:   { preset: wood }
  Twig.*:  { preset: twigs }
  Leaf.*:  { preset: foliage, split: 256 }
  Rock:    { preset: stone }
```

| `preset` | Use it for | What happens with distance |
| --- | --- | --- |
| `foliage` | Separate leaves and needles | Keeps at least 80% of the area, grows surviving leaves toward 90% and switches to opaque voxels at `switch_scale: 2`. |
| `twigs` | Thin branches, sprigs and stems | Switches with the leaves, also at `switch_scale: 2`, and keeps the same 80% area limit. No growth. |
| `wood` | Trunks, roots and thick branches | Keeps triangles with the 80% area limit. Can join a shared set later. |
| `grass` | Grass and shrubs placed as whole patches | Each placement switches independently to compact, opaque voxels. Keeps 80% of the area without growth. |
| `cards` | Flat cutouts such as fences | Switches to voxels with directional coverage and `opaque: false` so the sheet can look thin edge-on. |
| `stone` | Rocks and boulders | Same settings as `solid`. |
| `solid` | Logs, mushrooms and other solid objects | Simplifies triangles without growing them. The separate **Opaque voxels** checkbox controls voxel opacity. |
| `ground` | Terrain | Keeps triangles and disables fading with `fade_scale: 0`. |

Foliage, twigs and wood split at 1,024 placements. Above, `split: 256` overrides
that for leaves. Keep wood out of a foliage rule so that branches don't swell.
Use `grass` for a patch per placement. For individual blades, increase `split`.

- **In Studio**, choosing a preset replaces the fields it sets and keeps other
  overrides. If it needs voxels and there are no sizes yet, Studio adds four
  from the model bounds. **Undo** restores both. Use **Clear** on a field to
  return to its inherited value.
- **In YAML**, explicit fields on a rule win over its preset. A rule with its
  own preset replaces the preset in `defaults` and inherits any remaining
  explicit defaults. A shared set in the default `lod` still applies unless the
  rule supplies its own `lod` list. Supply `voxlets.finest` and `voxlets.levels` when using voxels.
- **In Rust**, set `PartPolicy::preset` to `Some(PartPreset::Foliage)`, for
  example. Use `PartPreset::Foliage.apply(&mut rule)` to replace the
  settings that preset supplies.

#### Choose the levels yourself

`lod` is the setting that matters most. It lists what a part is drawn as, from near to far:

| `lod` | Near the camera | Further away | Good for |
| --- | --- | --- | --- |
| `[meshlets]` (default) | Triangles | Simpler triangles, then nothing | Trunks, rocks and other solid things |
| `[meshlets, voxlets]` | Triangles | Voxels | Leaves, grass, fences and anything with gaps |
| `[voxlets]` | Voxels | Voxels | Things that are never seen up close |

**Bare trees need `[meshlets, voxlets]` on their branches.** Leaves normally hide thin branches as
those simplify and fade out. Without leaves, distant twigs would visibly disappear.

#### Draw whole trees as voxels

A tree whose leaves are voxels still has a trunk made of triangles, which adds up in a large forest.
In the distance, one set of voxels can replace both:

```yaml
voxlets:
  finest: 0.02
  levels: 8
shared_voxlets:
  tree: { finest: 0.16 }
parts:
  Trunk:  { lod: [meshlets, tree] }
  Leaves: { lod: [meshlets, voxlets, tree], keep_area: 0.8 }
  Stone:  {}
```

Here, the leaves turn into their own voxels at about 26 m. At about 208 m, the whole tree turns into
the `tree` voxels. Stones stay triangles.

- **Choose any name** except `meshlets` and `voxlets`, list it under `shared_voxlets`, and put it at the end of
  each part's `lod`. The set contains every part that names it.
- **`finest` decides when the change happens,** in the same way as the
  [finest size of a part](#3-choose-the-voxel-sizes). It must be one of the model’s voxel sizes. If a part lists
  `meshlets`, `voxlets` and the set, it must be at least twice `voxlets.finest`. If you
  set `switch_scale` for the part or the set, divide each of the two sizes by its `switch_scale` first.
- **Don't change too close to the camera.** Voxels are a slow way to draw a trunk that covers many
  pixels.
- **`switch_scale`, `density`, `opaque`, `keep_filled`, `compact` and `far_mesh`** work as they do for a part, and
  are set separately for each shared set. Set `opaque: false` if thin branches have to stay visible.
- **The set needs memory of its own,** on top of the voxels that the leaves already have. Baking also
  takes more GPU memory, because all of the set's parts are baked at once, even with `split`.

The other settings have defaults that suit most models:

| Setting for a part | What it does | Default |
| --- | --- | --- |
| `switch_scale` | How soon to change to voxels, compared with other parts. `2` changes at half the distance, where the voxels look twice as large. | `1` |
| `keep_area` | The share of its surface that a part must keep as its triangles get simpler, from 0 to 1. Use about `0.8` for leaves, so that they don't look bare before they turn into voxels. | `0` (off) |
| `grow_to` | Enlarges the leaves or needles that remain as triangles get simpler, so that a tree doesn't look bare. This is the share of the surface to aim for. Try `0.9`, but only for a part without trunks or branches, because those can swell too. It should be higher than `keep_area`. | `0` (off) |
| `fade_scale` | How soon something drawn only as triangles fades out once it is tiny. `2` starts when it looks twice as large, and `0` never fades. | `1` |
| `split` | The most mesh placements in one part, such as twigs on a tree. Larger parts are divided by position so that the pieces switch separately, which draws fewer triangles close to large trees. Every piece takes CPU time in each frame, so start with about `1024`. | not divided |
| `merge` | Whether to also save the voxels of a divided part as one set, used once all of its pieces have changed to voxels. This draws much faster from afar, but takes about as much memory again. A part that is very spread out, such as shrubs across a field, is never merged. Set it to `false` if you divide a model because it's too large for the GPU to bake at once. | `true` |
| `density` | `uniform`, or `directional` for flat cards that look different from each side. | `uniform` |
| `opaque` | Whether to make every voxel opaque, and leave out some of the thin ones so that light still gets through. They draw faster, take less space and flicker less. Set it to `false` if things thinner than a voxel disappear. | `true` |
| `keep_filled` | Which opaque voxels always stay, so that rocks and trunks have no holes. The numbers say how much of a voxel must be covered when seen from one side. Lower numbers close more gaps, but can make leaves look too dense. Rocks and trunks are usually one-sided, and leaves two-sided. Use one number, such as `0.5`, for both. With `off`, any voxel can be left out. It makes no difference with `opaque: false`, which leaves nothing out. | `{ one_sided: 0.5, two_sided: 0.9 }` |
| `compact` | Whether to save the voxels in a smaller format. They then usually need half to two thirds of the memory, but their shading and density are rounded a little. | `false` |
| `normal_weight`, `uv_weight` | How strongly to protect shading and textures while simplifying. | `0.5`, `1` |
| `color_weight` | The same for vertex colours. With `0`, a pattern painted on a flat surface disappears. It makes no difference to leaves that each have a single colour. | `0.5` |
| `far_mesh` | Whether the voxels join a far mesh. Parts that end in a shared set use that set's own `far_mesh`. | `true` |

A misspelled setting stops the bake with an error. So does a `bake_part` that isn't listed. For the
settings under `voxlets` and `meshlets`, see `VoxletSettings` and `MeshletSettings` in
the [`lodlets` crate](rust.md).

#### Choose which material wins in a voxel

A voxel blends the colours of all its covered samples. The material with the most samples
supplies roughness, metal, reflectance, glow, clearcoat, diffuse transmission and the unlit flag. The first material in the part wins a tie.
To keep a small bright detail visible, give its glTF material a higher priority.

```yaml
materials:
  Window_Glow: { priority: 20 }
  "*_Trim": { priority: 4 }
```

The baker multiplies the sample count by `priority`, a positive number that defaults to 1.
Against a single wall with priority 1, the window wins with just 5% of the samples. Its
glow keeps the window's own colour. With space in the palette, a glowing material gets
three extra entries for partial coverage. Below 25%, 50% and 75% coverage the voxel emits
one eighth, three eighths and five eighths of the light respectively. At 75% or more it
emits the full amount. Materials without room for those entries always use full strength.

Use **Voxel materials** in Studio to pick a name, enter a wildcard, change priorities and
see how many materials use each rule. Exact names win, followed by the first matching
wildcard in recipe order. Use **Up** and **Down** to change the order. A rule that matches
nothing is harmless. These rules apply across all parts, including shared voxels.

Each part with voxels gets its own palette of up to 256 materials. That limit applies to
merged parts and shared sets too. A voxel's colour word holds its palette index in the high
byte. Compact voxels can share one colour word only if the colour and index both match.
Different finishes on the same colour can therefore cost four extra bytes per voxel.

Rebake older files with `lodlets bake --force`. Changing the priority changes the recipe's
fingerprint and triggers a new bake.

### 3. Choose the voxel sizes

Set `voxlets.finest` to the smallest width in model units and `voxlets.levels` to a count
from 1 to 32. Each level doubles the width. For example, `finest: 0.05` with `levels: 3`
gives widths of 0.05, 0.10 and 0.20. Leave both out if the model uses only triangles.

**The finest size decides how soon a part can turn into voxels.** In an image 1080 pixels
high with a 45° view and the default `MAX` [quality](#choose-a-quality), the change is halfway at
about 1,300 times that size, divided by the part's `switch_scale`. These distances are for 1, but
[some presets](#part-presets) set 2:

| Finest voxel | Halfway to voxels at |
| ---: | ---: |
| 2.5 cm | 33 m |
| 5 cm | 65 m |
| 10 cm | 130 m |

For another image height, field of view or quality, work it out like this:

```text
halfway = finest × (image height ÷ 2) ÷ tan(vertical field of view ÷ 2) ÷ (switch_scale × voxel_switch)
```

- `voxel_switch` comes from the [quality](#choose-a-quality). It's 1 for `MAX` and 2 for the other presets.
- For a [shared set](#draw-whole-trees-as-voxels), use the set's own `finest` and `switch_scale`.
- If the app draws the model larger or smaller, multiply the result by that scale.
- The distance is to the nearest point of the box around the part, not to its middle.
- The change is gradual. It starts at about 0.8 times this distance and ends at about 1.3 times.

Many small triangles are slow to draw at a middle distance. If a model is slow there, add a
finer size. Drawing one pine at three times its height took 5.6 ms with voxels from 2.5 cm
and 20 ms with voxels from 5 cm, on an M1 Max at 1920×1080. Each finer size needs roughly
four times the space of the one before.

End with a size of about a tenth of the model's height. Far meshes are made from the
largest voxels.

### 4. Bake it

First check that every part has the rule you expect:

```sh
cargo run --release -p lodlets_cli -- bake pine.glb --dry-run
```

Then bake one model, or a folder of them:

```sh
cargo run --release -p lodlets_cli -- bake models/
```

This writes `pine.lodlets` beside `pine.glb`. Models that haven't changed are skipped.
To try this without a model of your own, save the example's files.

```sh
cargo run --release --example model -- --save bakes/bush
```

#### Choose a baker

The default batch command builds meshlets and rasterises triangles into voxels
on the CPU. It never requests a graphics adapter. A server can omit Studio,
wgpu and the GPU baker completely.

```sh
cargo build --release --locked -p lodlets_cli --no-default-features
target/release/lodlets bake pine.glb
```

| `--backend` | What runs | Cargo feature |
| --- | --- | --- |
| `cpu` | Rust meshoptimizer port, parallel across surfaces | Always available |
| `cpu-parallel` (default) | Rust port, also parallel within a surface | Always available |
| `native` | C++ meshoptimizer through `meshopt`, parallel across surfaces | `native-meshopt`, requires a C++ compiler |
| `hybrid` | CPU meshlets while the GPU bakes voxel fields | `gpu`, included with Studio |
| `hybrid-spatial` | Also use the GPU to sort and cluster large, disordered surfaces | `gpu`, included with Studio |
| `hybrid-sequential` | Finish CPU meshlets before starting the GPU fields | `gpu`, included with Studio |
| `gpu` | The original device baker with ray queries when available | `gpu`, included with Studio |

For a large number of repeated leaves, try `--backend hybrid`. It uploads only
the voxel parts, then reads their fields back. See [timings and memory](hybrid-performance.md).
Use `hybrid-sequential` to
release the CPU builder's temporary storage before uploading voxel data.
Explicit GPU and hybrid requests require an adapter. The default works with
no GPU. Both Rust builders use bounded workspaces. `cpu-parallel` can change
the meshlet grouping and coarser geometry on large surfaces. `cpu` uses the
original grouping algorithm. `hybrid-spatial` can help when consecutive
triangles are scattered across a large mesh. The builder automatically
keeps smaller and already ordered surfaces on the CPU. See [the fork,
measurements and limits](meshoptimizer.md).

Use `RAYON_NUM_THREADS` to limit CPU workers. All CPU choices use the same
triangle voxeliser. `--no-ray-tracing` selects GPU compute shaders for the
ray tests and still requires an adapter. Use `--force` to compare backends
on the same input. The cache identifies the source, recipe and bake version,
so changing the backend alone keeps an existing result current.

The baker replaces a file with a different format version automatically.
During development the format stays at version 1. Run `lodlets bake --force`
after updating LODlets, since changes to the baker or file layout can leave
the fingerprint unchanged.

### 5. Draw it

[Add the plugin and set up the camera](implementation.md#add-to-a-bevy-app), then spawn as many
copies as you like:

```rust
use bevy::prelude::*;
use bevy_lodlets::LodModel;

fn setup(mut commands: Commands, assets: Res<AssetServer>) {
    let pine = assets.load("pine.lodlets");
    for x in 0..10 {
        commands.spawn((
            LodModel::new(pine.clone()),
            Transform::from_xyz(8. * x as f32, 0., 0.),
        ));
    }
}
```

### 6. Use your own materials

Triangles use Bevy's `StandardMaterial`, made from each glTF material with its colour,
roughness, metal, glow, occlusion and normal map. Three glTF extensions also work on
triangles and voxels.

- **`KHR_materials_clearcoat`** adds a glossy layer, as on painted metal. Its strength
  uses the red channel of the strength map. Its roughness uses the green channel of
  the roughness map. Both maps are linear and share the material's other texture
  coordinates and sampler. Bevy's deferred lighting stores each value in four bits
  and limits the coating's roughness to 0.5. It uses the surface normal for both
  layers. The baker warns about a separate clearcoat normal map and leaves it out.
- **`KHR_materials_diffuse_transmission`** lets the sun light leaves from behind.
  Set `diffuseTransmissionFactor` between 0 and 1 and `metallicFactor` to 0 on
  the leaves. Use `diffuseTransmissionColorFactor` to tint the transmitted light
  in linear RGB. White is the default. The baker uses the factors and warns if
  the material has transmission maps. When the amount is positive, it takes
  precedence over clearcoat and the baker warns about the conflict.
  Voxels retain the winning material, so neighbouring wood can stay opaque.
  Far meshes keep the amount multiplied by the luminance of the tint.
- **`KHR_materials_unlit`** shows the base colour without lighting. This works for a
  sign whose colour should stay the same in the shade. The baked voxels use the
  same unlit flag and their blended base colour.

Use `far_mesh: false` on these parts and any shared set that replaces them if
the finish must survive at long distances. A far mesh always receives light and
has no clearcoat.

The Bevy plugin reserves deferred lighting ID 2 for transmitting pixels. Use
the default ID 1 for ordinary materials. Bevy's standard pass and the extra
pass share lighting, fog, ambient occlusion and tone mapping. Scenes without
transmitting models skip the extra pass. [Measurements and limits](leaf-lighting.md).

To replace a material, give its name and any Bevy material.

```rust
use bevy::prelude::*;
use bevy_lodlets::{LodModel, LodModelMaterials};

fn plant(
    mut commands: Commands,
    mut materials: ResMut<Assets<StandardMaterial>>,
    assets: Res<AssetServer>,
) {
    let wet = materials.add(StandardMaterial {
        base_color: Color::srgb(0.2, 0.15, 0.1),
        perceptual_roughness: 0.3,
        ..default()
    });
    commands.spawn((
        LodModel::new(assets.load("pine.lodlets")),
        LodModelMaterials::default().with("Wood", wet),
    ));
}
```

- **Materials must use deferred rendering** and be opaque or masked. Inserting
  `DefaultOpaqueRendererMethod::deferred()` is enough for most. They can't have their own
  vertex shader, but [triangles can still move](#7-let-triangles-move). If a material can't be
  used, the model isn't drawn and the log says why.
- **For new textures or normal maps**, the model must keep its texture coordinates. It does
  if the original material has textures, and tangents too if it has a normal map. Otherwise,
  list the material in the bake settings, such as `keep_uvs: [Wood]`.
- **Parts that turn into voxels** need a material that shares its pixels with them.
  `StandardMaterial` does. A material with its own shaders calls one function to do the same.
  See `FadingMaterialPlugin`.
- **Voxels and far meshes keep their baked colours**, so a very different material will
  change at the switch. You can [change those colours too](#8-change-the-colours-of-voxels).

### 7. Let triangles move

To make trees sway in the wind, write a WGSL function that says how far each point moves, and
add a `LodMovement` to the model:

```rust
use bevy::prelude::*;
use bevy_lodlets::{LodModel, LodMovement};

const WIND: &str = "
    fn displace(world: vec3f, root: vec3f, time: f32) -> vec3f {
        let height = max(world.y - root.y, 0.);
        return vec3f(0.02 * height * sin(2. * time + root.x), 0., 0.);
    }
";

fn plant(
    mut commands: Commands,
    mut shaders: ResMut<Assets<Shader>>,
    assets: Res<AssetServer>,
) {
    let wind = shaders.add(LodMovement::shader_from_wgsl(WIND));
    commands.spawn((
        LodModel::new(assets.load("pine.lodlets")),
        // The furthest that any point moves. This pine is 10 units tall.
        LodMovement::new(wind, 0.2),
    ));
}
```

- **`world` is where the point would be without wind**, `root` is the position of the entity,
  and `time` is in seconds and starts again from zero every hour. Use nothing else, or cracks
  can open between triangles.
- **Give the furthest distance that a point moves.** Points never move further than that. Don't
  make it much larger than you need, because the GPU then draws more triangles outside the
  view.
- **`LodMovement::strength`** makes the wind stronger or weaker at any time, from 0 to 1.
- **Voxels don't move.** The wind gets weaker with distance and stops before any part of the
  model starts to turn into voxels.
- **Shadows cost more.** Those of models that stand still are stored and reused, but moving
  ones are drawn again in every frame. This can cost far more than the movement itself:

  | GPU time per frame, close up | Calm | Calm, without stored shadows | Wind |
  | --- | ---: | ---: | ---: |
  | A detailed pine | 3.1 ms | 36.5 ms | 38.5 ms |
  | A linden | 3.3 ms | 4.6 ms | 4.9 ms |

  Measured on an Apple M1 Max with four shadow maps. To check your own model, compare `--wind`
  with `--fresh-shadows` in the [example](#try-it). A lower [quality](#choose-a-quality) makes
  the wind stop closer to the camera, but hardly helps close up.

### 8. Change the colours of voxels

If your material changes colour, such as for autumn or snow, voxels and far meshes must change
with it. Write the same change as a WGSL function, and add a plugin with it once:

```rust
use bevy::prelude::*;
use bevy_lodlets::{LodColorPlugin, LodColorValues, LodletsPlugin};

const SNOW: &str = "
    fn recolor(
        color: vec3f, world: vec3f, normal: vec3f, custom: vec2u, values: array<vec4f, 4>,
    ) -> vec3f {
        return mix(color, vec3f(0.9), values[0].x * smoothstep(0.4, 0.8, normal.y));
    }
";

fn snow(time: Res<Time>, mut values: ResMut<LodColorValues>) {
    values.0[0].x = (time.elapsed_secs() / 60.).min(1.);
}

fn main() {
    App::new()
        .add_plugins((DefaultPlugins, LodletsPlugin, LodColorPlugin::new(SNOW)))
        .add_systems(Update, snow)
        .run();
}
```

- **Colours are linear**, not sRGB.
- **The function runs for every voxel and far mesh.** It can't tell materials apart. To change
  only leaves, check whether the colour is green.
- **`LodColorValues`** holds 16 numbers of your choice, which you can change at any time.
- **`custom` holds two numbers for each model**, from `LodModel::custom`. Use them to change the
  voxels of one model without baking it again, for example to highlight it. Triangles can't read
  them, because Bevy's materials have no place for them. Give the model
  [materials of its own](#6-use-your-own-materials) for the same change.
- **Far meshes always get zeros as `custom`**, because each joins many models. A change that
  depends on it disappears where a far mesh takes over. Colour differences that must last at any
  distance belong in [the colours that you bake](#vary-the-colours).

## Bake a model already on the GPU

Use this for geometry that a compute shader makes. The [tree in the
example](../crates/bevy_lodlets/examples/model/grow.rs) is a complete version of the steps below.

**1. Write the triangles.** Each vertex takes 48 bytes, all of them `f32`: position (3),
texture position (2), normal (3) and tangent (4). `Vertex` has the same layout in Rust. Every
three vertices form a triangle unless you also supply indices. A triangle whose
three normals are zero looks flat. [Vertex colours](#vary-the-colours) are optional and go in a
list of their own, with three `f32` values each.

These are the inputs to the baker. It keeps full precision for simplifying the mesh,
growing leaves and making voxels. The finished file and the drawing buffers use
[packed vertices](vertex-packing.md). Use `Material::keep_uvs` if a replacement
material needs texture coordinates or tangents that the original could leave out.

The shader can write its triangle count to a buffer, so your code doesn't have to know it.
The buffers can be larger than what the shader uses.

**2. Describe them.** `GeneratedModel` lists the buffers, materials and copies. Give each
material a `part_name` and describe the parts in a `ModelConfig`. It holds the same settings as the
YAML file.

**3. Bake on a background thread.** Baking waits for the GPU many times, so it would freeze
an app that called it from a system.

```rust
use bevy::{
    prelude::*,
    render::renderer::{RenderDevice, RenderQueue},
};
use bevy_lodlets::LodModelAsset;
use lodlets::{ModelConfig, ModelPlan};
use lodlets_wgpu::{GeneratedModel, ModelBaker};

/// Call this on a thread of its own.
fn bake(
    device: RenderDevice,
    queue: RenderQueue,
    model: GeneratedModel,
    config: ModelConfig,
) -> Result<LodModelAsset> {
    let baker = ModelBaker::new(device.wgpu_device(), &queue)?;
    let source = baker.importer().start(model)?.finish()?;
    let plan = ModelPlan::new(&source.scene, &config)?;
    Ok(baker.bake(&source, &plan, &config)?.into())
}
```

Keep the `ModelBaker` if you bake more than one model, because making it compiles shaders.

**4. Draw it.** Add the result to `Assets<LodModelAsset>` and spawn a `LodModel` with
that handle.

To keep a generated model, pass the result of `bake` to `ModelBaker::read` before you turn it
into an asset, and `save` the [`lodlets::ModelFile`](rust.md#read-and-write-lodlets-files) that it returns. `read` also takes a fingerprint,
which tells whether a saved model is still up to date. Get one from `ModelConfig::fingerprint`
with something that identifies the model, such as its recipe and seed.

**What still uses the CPU.** Unless you save the model, its triangles, textures and voxels stay
on the GPU. A few numbers
come back, such as totals and error reports. Building meshlets also copies its tables of
meshlets and groups to the CPU and back.

## Draw many models as one mesh

From far enough away, even voxels cost more than they need to if there are thousands of
objects. Put nearby models in a group to draw their voxels as one mesh there.

```rust
use bevy::prelude::*;
use bevy_lodlets::{LodFarGroup, LodFarMember, LodModel};

fn plant(mut commands: Commands, assets: Res<AssetServer>) {
    let pine = assets.load("pine.lodlets");
    let group = commands.spawn(LodFarGroup::new(1.5)).id();
    for i in 0..64 {
        commands.spawn((
            LodModel::new(pine.clone()),
            LodFarMember(group),
            Transform::from_xyz(8. * (i % 8) as f32, 0., 8. * (i / 8) as f32),
        ));
    }
}
```

The number is the width of the mesh's cells. About a tenth of an object's height is a good
start. In an image 1080 pixels high with a 45° view and max quality, the mesh is halfway
through taking over at about 750 times that width.

- **Group things that don't move.** The mesh is made again when a member moves or changes.
  Until it is ready, the group draws its members separately. Apps that shift the whole world to
  keep the camera near the origin move every member at once.
- **Keep groups compact.** A group changes as a whole, once the nearest point of the box
  around it is far enough away.
- **Meshes take time to appear.** They are made in the background once a camera gets almost
  far enough away. With 1,024 pines in 16 groups, the last mesh was ready after 8 seconds on an
  M1 Max. The models draw themselves until then.
- **Memory is limited.** `LodModelSettings::far_bytes` is 512 MiB by default. If it runs
  out, some groups keep drawing their members.
- **Shadows come from the models**, not from the mesh.
- **Direct3D 12 needs [the DXC compiler](implementation.md#graphics-backends)** to make far
  meshes.

Very distant landscapes are up to your app. Far meshes fade out once they are tiny, so you
can show a landscape texture there instead.

## Choose a quality

`LodQuality` sets how much detail every camera draws. Use a preset for the graphics options
of a game, for example. It works with the same `.lodlets` files and can change while the app
runs.

```rust
use bevy::prelude::*;
use bevy_lodlets::{CameraQuality, LodQuality, ViewQuality};

fn lower(mut quality: ResMut<LodQuality>) {
    *quality = LodQuality::HIGH;
}

/// Marks a second camera, for a small map in the corner of the screen.
#[derive(Component)]
struct MapCamera;

fn simplify_map(mut commands: Commands, map: Single<Entity, With<MapCamera>>) {
    commands.entity(*map).insert(CameraQuality(ViewQuality::LOW));
}
```

`MAX` is the default. For faster drawing, try `HIGH`. It switches to voxels and far meshes
closer to the camera, draws fewer triangles, fades out small objects sooner and simplifies
shadows. `MEDIUM` draws even fewer triangles and uses larger voxels, so nearby objects can look
blocky. `LOW` draws the fewest triangles and the coarsest shadows. Nearby shapes look rough, and
thin leaves and twigs can stop casting shadows.

The presets save the most with opaque voxels, which are the default. Avoid
[`opaque: false`](#2-write-the-settings) for leaves, needles and grass. In a test forest, opaque
voxels cut frame time by 37 to 65%. With translucent voxels, switching presets saved much less time
and sometimes none.

To improve speed with as little visible change as possible, start with `MAX` and try these
adjustments in order.

1. Raise `voxel_switch` to 2 to switch trees to voxels sooner. This saves CPU time and helps
   most when many trees are at middle distances. Higher values make nearby leaves look blocky
   for little extra speed.
2. Raise `fade_out` to 5 to hide grass, stones and other small objects when they are only a few
   pixels wide.
3. Raise `triangle_error` to 3 to draw fewer triangles. This helps most near trees, where the
   difference is hard to see.
4. Raise `shadow_voxel_size` to 6 and `shadow_switch` to 4 to draw shadows with larger voxels
   and switch to them sooner. Shadows can look blockier.
5. Increase `voxel_size` last. Larger voxels have the most visible effect for the time saved.

Keep `shadow_triangle_error` low if shadows of leaves matter. Raising it saves little time and can
make leaves stop casting shadows. Only `LOW` raises it.

- **`view`** applies in the next frame. A camera with a `CameraQuality` uses that instead.
- **`far`** sets the size of the cells in far meshes, which all cameras share. After a change,
  new meshes are made in the background, and the old ones stay until then. If there isn't
  enough memory for finer ones, some of the old ones stay longer.

Settings of a part, a `LodModel` or a `LodFarGroup` multiply these. A part whose rule has
`switch_scale: 2` changes sooner than others at every quality.

### Let the renderer adjust quality

Both budgets are optional. In Studio open **Rendering budgets** under the preview
controls. In Bevy set the same limits for all cameras together.

```rust
use bevy::prelude::*;
use bevy_lodlets::{LodModelSettings, LodBudget, ViewQuality};

fn limit(mut settings: ResMut<LodModelSettings>) {
    settings.budget = LodBudget {
        target_ms: Some(16.0),
        memory_bytes: Some(512 << 20),
        minimum: Some(ViewQuality::LOW),
        ..default()
    };
}
```

The preset or camera override is the best quality. The controller starts
there and relaxes the switches to voxels and far meshes before spending
much of the allowed triangle error. It adjusts the shadow targets in four
steps and leaves the size of far mesh cells alone. Voxels at the back of a
dense view can get coarser sooner, within the same minimum quality. Selection
asks the streamer for the detail it actually intends to draw.

The time target covers GPU work drawing LODlets models, including their
shadows and any opted-in [voxel lighting passes](voxel-shadows.md) in those views.
Allow extra time for Bevy lighting, other assets, uploads and the rest
of the app. A camera with a high minimum quality or only a few baked levels
can miss its target. Without the device feature `TIMESTAMP_QUERY` the
renderer keeps the chosen quality and reports that time control is unavailable.

Detail recovers within the time target even during fast camera moves.
Enable [Sharpen](budgets.md#sharpen) on the same budget to allow a higher
target when screen motion is low across all cameras. The example adds
up to 25% to the normal time target, taking 16 ms to at most 20 ms.
The ramp sets the desired pace of extra refinement. Available GPU time
and streaming can limit how quickly detail returns.

```rust
use bevy::prelude::*;
use bevy_lodlets::{LodModelSettings, LodSharpen};
use std::time::Duration;

fn sharpen(mut settings: ResMut<LodModelSettings>) {
    settings.budget.sharpen = LodSharpen {
        enabled: true,
        extra_percent: 25,
        delay: Duration::from_millis(500),
        ramp: Duration::from_secs(5),
    };
}
```

**The smallest memory target is 256 MiB, lighting included.** LODlets raises anything lower.
It is a limit, not a reservation, so small scenes use less. See
[the minimum](budgets.md#minimum-memory-budget).

The memory target replaces the separate stream and far mesh targets. With
plenty of room the lists retain their usual capacity. Under pressure, meshlets
use more selection rounds and can fall back to drawing directly. The shadow
cache and far meshes each get up to about an eighth of the available space.
The rest goes to the shared model streamer after subtracting actual list,
cache, table and [lighting](budgets.md#lighting) allocations. Expect coarser models just after turning quickly.

This is a working set target. It can't bound a driver's allocations. A model's
base levels, models explicitly kept loaded, a large placement, voxel lists,
enabled lighting effects and tables for all the instances can exceed it. Growing buffers, outstanding
draws, building far meshes and temporary copies can also raise peak use.
Read `LodModelStats` in the render world for `timing`, `memory`, `pinned_bytes`,
`peak_bytes`, streamed geometry and the round count. Check `timing.met()`
and compare `memory.total()` with `memory_limit` when enforcing a budget.

At 1080p, 512 MiB was enough for the test forest and Ridge. The largest
working set in the still views was 425 MiB. Use `--target-ms 16 --budget-mib 512`
with the Ridge or grove example. In Ridge you can also drag or type both
values in the **Quality** panel and switch each budget on or off independently.
See [the budget experiments](budgets.md) for results and commands.

### Merge distant models into world chunks

`LodModelSettings.chunks` enables an experimental alternative for dense,
static voxel models. Some views cost considerably more with it enabled.
Read [the measurements and restrictions](world-chunks.md) before using
it in a game. Leave it off for existing far groups.

## Bake triangle textures

`lodlets bake` writes the complete mip chain. Desktop GPUs can sample the blocks directly.
The baker uses BC7 for colours and material data, and BC5 for the X and Y of a tangent-space
normal. Shaders recover its positive Z component. Colours use sRGB and data maps use linear
values. A 4096 × 4096 image with all its levels needs about 21.3 MiB in either block format.

Set a limit per material in Studio or the recipe. The exact name wins, then the first
matching pattern. Put `"*"` last to include unnamed materials.

```yaml
materials:
  Leaves: { max_texture: 1024, compress: false }
  "*": { max_texture: 2048 }
```

- `max_texture` limits the longest side for triangle drawing. It defaults to 16384.
  `voxlets.max_texture` separately limits the images used to bake voxels.
- `compress` defaults to true. The baker resizes compressed images to whole 4 × 4 blocks
  and aligns the smaller levels used at startup. A side below four pixels keeps the image
  uncompressed. Use `compress: false` for RGBA8 or to support devices without BC sampling.
- A leaf's alpha test includes the material's opacity. Different cutoffs get separate mip
  chains so the baker can adjust opacity for each. At very small sizes a mip may have too
  few pixels to preserve a silhouette. A one-pixel card can only pass or fail.
- Averaging unit normals measures how much bump detail vanishes. The baker normalizes
  each level and increases its roughness to account for that variation. It creates a
  roughness map if needed. Voxels sample the original images before compression.
- Smooth materials use 4× anisotropic filtering. Set `LODLETS_ANISOTROPY` to 1, 2, 4, 8 or
  16 before loading models to compare settings. Nearest sampling stays at 1.
- Runtime GPU baking can keep uncompressed textures. `ModelBaker::read` preserves
  complete, copyable mip chains. For a desktop bake use `ModelBaker::read_for_storage`
  or `CpuBaker` with the `lodlets/bake-textures` feature. Loading needs no encoder.

See the [texture checks](texture-results.md) for coverage, memory and load times.
Rebake files written with PNG textures. Studio shows texture memory at full detail. File
sizes also depend on the lossless compression of each section.

## Limit streaming memory

Seekable files open with the coarsest triangles and voxels, plus small texture
levels, normally 128 pixels or less. Cameras and shadow maps ask for more detail.
All copies of a model share [triangle pages](triangle-pages.md), voxels and textures.
The largest projected copy determines texture detail.

```rust
use bevy::prelude::*;
use bevy_lodlets::{LodModelSettings, LodStreaming};

fn limit(mut settings: ResMut<LodModelSettings>) {
    settings.streaming = LodStreaming {
        memory_bytes: 128 << 20,
        ..default()
    };
}
```

- The default is **256 MiB** across all three kinds of data. Coarse geometry, selection
  tables, small textures and coarse voxels count against this budget and stay loaded
  even if they exceed it. So do models baked in memory. Give `memory_bytes` the
  value `u64::MAX` for no shared limit. Device, job and upload limits still apply.
- `LodResidency::Auto` uses spare room to fill models up to 4 MiB. They give
  detail back under pressure. Call `LodModelAsset::with_residency` before adding
  the asset to use `Stream` for on-demand detail only or `Keep` to load every
  level of that model, even over budget.
- For a loading screen set `settings.streaming.load_all = true`. Wait for all assets
  to be ready, no failures and `LodModelStats::streaming.pending == 0` in the
  render world. Handle damaged pages, read errors and device limits with a timeout.
  Clear `load_all` to return to the individual policies.
- Studio and `LodModelStats::streaming` show loaded, wanted and missing pages.
  `coarse_parts` includes requests for which only a coarser fallback is available.
  A count that stays high can signal a tight budget. `resident_bytes` includes
  reservations, the small texture retained under its replacement and temporary
  buffers for [moving triangle pages](triangle-pages.md#how-pages-move). Alignment,
  spare room in buffers, uploads and previously submitted frames can raise peak memory.

To choose a policy on the first load of an asset path, use Bevy's loader settings.
All handles for that path share the asset and its first settings. Regenerate
old `.lodlets.meta` sidecars that used `()` as the loader settings.

```rust
use bevy::prelude::*;
use bevy_lodlets::{LodModelAsset, LodResidency};

fn hero(server: &AssetServer) -> Handle<LodModelAsset> {
    server.load_builder()
        .with_settings(|p: &mut LodResidency| *p = LodResidency::Keep)
        .load("models/hero.lodlets")
}
```

## What to expect

GPU times in milliseconds on an M1 Max at 1920×1080, for one tree at different distances and
max quality. They are for the whole frame, with its ground, lighting and smoothing. The
shadows were redrawn in every frame, although models that stand still normally reuse them.

| Distance, in tree heights | 0.5 | 1.5 | 3 | 12 |
| --- | ---: | ---: | ---: | ---: |
| Pine, 125 million triangles | 36.8 | 44.7 | 3.4 | 2.8 |
| The same without its shadows | 2.5 | 19.4 | 1.9 | 1.8 |
| Linden, 2.6 million triangles | 4.6 | 6.6 | 3.8 | 2.8 |
| The same without its shadows | 2.6 | 3.3 | 2.1 | 1.8 |

Lower presets save the most time in views with many triangles. The table gives whole-frame GPU
times in milliseconds for the forest in `ridge`, averaged over two runs with shadows reused as
usual. Low hasn't been timed. To try High, run the example with `--wooded --quality high`.

| | Max | High | Medium |
| --- | ---: | ---: | ---: |
| Above the trees (`--view overlook`) | 32.3 | 26.2 | 20.5 |
| The whole forest from far away (`--view far`) | 4.3 | 3.6 | 3.0 |
| Below the trees (`--view pines`) | 30.1 | 18.7 | 15.0 |
| On the path (`--view 0.61`) | 26.2 | 21.9 | 17.9 |

If a model stays slow close up, raise the `switch_scale` of that part instead.

| Baking a file with the GPU backend | Pine | Linden |
| --- | ---: | ---: |
| Time in the baker | 1.5 s | 2.6 s |
| Time for the whole command | 7.5 s | 8.8 s |
| Size of the glTF file | 6.9 MB | 76 MB |
| Size of the `.lodlets` file | 13.4 MB | 120 MB |

The first GPU bake after an update can take longer while the driver compiles shaders.

**Baking in a running app makes some frames late.** In an empty scene whose longest frames
took about 10 ms, baking the example's tree took 0.3 s with frames of up to 50 ms. Baking the
pine took 1.7 s with frames of up to 64 ms. Bake while a loading screen is up if that matters.

## Limits

- **Models can't be animated.** Skinning and shape keys (morph targets) stop the bake with
  an error. Animations are ignored with a warning. For wind and similar effects, see
  [let triangles move](#7-let-triangles-move).
- **Materials are opaque or masked.** Blended transparency is an error. The
  opacity of vertex colours is ignored with a warning, or an error on a masked material.
- **Voxels average roughness, metal, glow and clearcoat maps** in linear space before applying the
  material factors. Far meshes average roughness, metal and diffuse transmission, use a fixed reflectance
  and lose glow. Use `far_mesh: false` on parts that must stay luminous.
- **Set the metal value of every glTF material.** The format treats a missing
  `metallicFactor` as fully metal. If a model looks too dark or mirror-like, check this first.
- **Your app needs forks of Bevy and wgpu.** Copy [these lines](implementation.md#add-to-a-bevy-app)
  to its manifest, as for any other use of LODlets.
- **Parts change as a whole.** Use `split` for a model that is large compared with its
  distance, such as a hedge along a road.
