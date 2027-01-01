---
name: lodlets-diagnose
description: Find the LODlets setting that fixes something that looks wrong or runs slowly in a baked model, such as bare trees, holes in rocks, vanishing details or slow middle distances. Use when the user describes a problem with a .lodlets model.
---

# Find the setting to change

Suggest **one** change and the reason for it. To try it out, use `lodlets-tune`. If you have the docs
of the installed version, read its own `docs/` instead of these links. If `lodlets` is missing,
[install it](https://github.com/phayes/lodlets/blob/master/docs/models.md#install-the-command). The version without a GPU has no Studio.

1. **Pin the problem down.** Which part, at what distance, and in one model or all of them? Ask which
   resolution, field of view and quality the app uses if it matters.
2. **Read the recipe** and run `lodlets bake pine.glb --dry-run` to see which rule each name gets, and
   any warnings. A [preset](https://github.com/phayes/lodlets/blob/master/docs/models.md#part-presets) may already set what you want to suggest.
3. **Work out what is drawn there:** triangles, voxels or a shared set. Use the
   [switch distances](https://github.com/phayes/lodlets/blob/master/docs/models.md#3-choose-the-voxel-sizes), or ask the user to colour them in Studio.
4. **Find the symptom below,** and read about the setting in the
   [reference](https://github.com/phayes/lodlets/blob/master/docs/recipes/reference.yml).
5. **Answer** with the line to change, why it should help, what it costs, and how to check it. Say
   that it's a guess until someone has checked it, and say so if the symptom doesn't quite fit.

## Change the recipe and bake again

Where a shared set is drawn, change its own settings under `shared_voxlets`, not the part's.

| Symptom | Try first |
| --- | --- |
| Leaves look bare before they turn into voxels | Raise `keep_area`, then `grow_to`, which must stay higher. If a preset sets both, start with `grow_to`. If the voxels look full, a higher `switch_scale` also works. |
| Branches swell with distance | Move them out of the rule that has `grow_to` |
| Small things fade out too soon | A smaller `fade_scale`, or 0 for never. It only works for parts that stay triangles. |
| Lettering or a texture smears on triangles | Raise `uv_weight` |
| A pattern in vertex colours fades on triangles | Raise `color_weight` |
| Voxels look blocky just after the switch | A smaller `switch_scale`. A smaller `finest` only moves the switch closer. |
| Thin things disappear as voxels | `opaque: false` |
| Rocks or trunks have holes as voxels | Lower `keep_filled`. Change its `one_sided` or `two_sided` number, whichever the dry run shows for the material. It does nothing with `opaque: false`. |
| Leaves look too thin as voxels | The same, or raise the number if they look too dense |
| Flat sheets look wrong edge-on as voxels | `density: directional` with `opaque: false` |
| A small light or trim loses its look as voxels | Raise `priority` for its material |
| A glow or shiny coat is lost only far away | `far_mesh: false` |
| Slow near one big model | `split`, or a smaller number if it has one. It can't divide a single placement. |
| Slow at middle distances | A smaller `finest`, or a higher `switch_scale` |
| Slow with many distant copies | A set in `shared_voxlets`, so that trunks become voxels too |
| The file is too large, and the model has big textures | A smaller `max_texture` under `materials`, where "*" means all of them. The one under `voxlets` only affects how voxels are made. |
| The file or voxel memory is too large without them | `compact: true`, also on shared sets, then a larger `finest` |

## Change something else

| Symptom | Look at |
| --- | --- |
| Every model is slow, blocky or too coarse | The app's [quality](https://github.com/phayes/lodlets/blob/master/docs/models.md#choose-a-quality), such as `voxel_switch`, `voxel_size` and `triangle_error`. It needs no bake. |
| Only the shadows of leaves vanish | `shadow_triangle_error`, also in the app's quality |
| The model is too dark or like a mirror | The metal value of its glTF material. Ask before you change the model. |
| A new bake changes nothing | The recipe path that the bake prints, then whether the app loads an old copy of the file |
| The bake says "up to date" after LODlets was updated | `lodlets bake pine.glb --force` |

If nothing fits, say so. Don't invent a setting.
