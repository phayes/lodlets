---
name: lodlets-recipe
description: Write a first LODlets bake recipe (lodrecipe.yml) for a glTF model or a folder of them. Use when a .glb or .gltf model has no recipe yet, or when the user asks for LODlets, voxels or levels of detail for a new model.
---

# Write a first recipe

The result is a recipe that bakes without errors. Improving it comes later, with `lodlets-tune`.

**Look settings up, don't guess them.** An unknown setting stops the bake. If you have the docs of
the installed version, read its own `docs/` instead of these links.

- [Every setting and its default](https://github.com/phayes/lodlets/blob/master/docs/recipes/reference.yml)
- [Presets](https://github.com/phayes/lodlets/blob/master/docs/models.md#part-presets), and
  [which rule wins](https://github.com/phayes/lodlets/blob/master/docs/models.md#1-name-the-parts) when several names match
- Examples: [a tree](https://github.com/phayes/lodlets/blob/master/docs/recipes/tree.yml) and [a yard](https://github.com/phayes/lodlets/blob/master/docs/recipes/yard.yml)

If `lodlets` is missing, [install it](https://github.com/phayes/lodlets/blob/master/docs/models.md#install-the-command). The version without a GPU has no Studio.

## Steps

1. **Look at the model.** This lists its size, its objects, meshes and materials, and warnings:

   ```sh
   lodlets bake pine.glb --dry-run
   ```

   Tell the user now if a warning means that the model loses something they may need, such as glass.
   If a recipe already exists, ask before you replace it.

2. **Ask what you can't see,** all at once: what unclear names are, how near and far the model is
   seen, and whether many copies are drawn. One glTF unit should be a metre, so ask about the scale
   only if the size looks wrong. If nobody can answer, choose something safe, such as `preset: solid` for an
   unknown part and a model seen both near and far, and list your guesses at the end.

3. **Give each kind of thing a rule with a preset.** Things with gaps, such as leaves, grass and
   fences, get voxels. Solid things stay triangles, and a model with nothing else may need only
   `preset: solid` under `defaults`. Keep wood apart from leaves, or branches swell. If one object,
   mesh and material holds both, say that the model needs separating. Don't change the model or its
   `bake_part` properties without asking.

4. **Choose the [voxel sizes](https://github.com/phayes/lodlets/blob/master/docs/models.md#3-choose-the-voxel-sizes)**
   from the model's height and the distances. Leave `voxlets` out if everything stays triangles. For
   crowds seen from afar, even of solid things, consider [one set of voxels for the whole model](https://github.com/phayes/lodlets/blob/master/docs/models.md#draw-whole-trees-as-voxels).
   End each part's `lod` with that set. A `lod` beside a preset replaces the preset's own.

5. **Save the recipe beside the model,** as `pine.lodrecipe.yml` for `pine.glb`, or `lodrecipe.yml`
   for the whole folder. Write only settings that differ from the defaults and the preset, with a
   short comment on why.

6. **Check it with `--dry-run` again.** Each line of names ends with its rule and why. "No rule, so
   defaults" is fine only if you meant it. Fix rules that "apply to nothing".

7. **Bake,** then report the file's size, your guesses, and the distance where each part turns into
   voxels, with the resolution, field of view and quality that you assumed. A bake without errors says nothing about how the model looks. Say that nobody has
   looked at it yet, and offer to tune it.
