# Working on LODlets

| Crate or folder | What it holds | Must not depend on |
| --- | --- | --- |
| `crates/lodlets_wesl` | Shader modules | wgpu, the other LODlets crates |
| `crates/lodlets` | Recipes, CPU baking, `.lodlets` files, choosing triangles or voxels | GPU, shader or engine code |
| `crates/lodlets_wgpu` | GPU baking, drawing, streaming, far meshes | Bevy, glTF import |
| `crates/bevy_lodlets` | The Bevy plugin | glTF import |
| `tools/model_bake` | `lodlets_cli`: the `lodlets` command and Studio | |

Some documents in `docs/` describe old experiments, so go by the source for how
things work today.

## Changes

- **No backwards compatibility.** Rename, remove and change file formats
  freely, without aliases or migrations.
- **Don't work around bugs** in Bevy, wgpu, Nibe or Pecania. Stop and report
  them. Don't change the forks or their pinned revisions unless that is your
  task. Fix any bugs you find in LODlets, and include those fixes in your
  report.
- **Never weaken a test to make it pass.**
- **Update every document your change makes wrong.**
- **Comments are for the caller:** what the item does, what to pass and what can
  go wrong, in clear, straightforward, user-facing prose. Leave out design
  reasoning and history.
- **Never commit `assets/local/`, `bakes/` or `temp/`.**
- **Other agents may share your checkout.** Stage files by path. Don't stash,
  reset, restore, clean or switch branches.

## Checks

GitHub's CI is off, so run these yourself. While you work, test only what you
change: `cargo test --locked -p <package> <filter>`. Before you report, run the
[validation commands](docs/implementation.md#validation-commands):

- **Any code change:** the first list, which needs no GPU.
- **Shaders, baking, drawing, streaming or the file format:** the GPU list too.
- **Studio or `lodlets bake`:** also
  `cargo test --locked -p lodlets_cli -- --ignored --test-threads=1`, on a GPU.

## Using the GPU

- **Build first, then run with a time limit,** such as `gtimeout 300 <command>`.
  An endless shader can freeze the machine.
- **Don't open windows.** Save pictures instead, outside the repository.
- **If a GPU test fails while other programs use the GPU,** run it again alone.
- **Only time things on a quiet machine,** as the
  [benchmarking skill](.claude/skills/benchmarking/SKILL.md) describes.

| Picture of | Command |
| --- | --- |
| A bush and a rock, or a `.lodlets` file | `cargo run --release --locked -p bevy_lodlets --example model -- [file] --capture <folder>` |
| A forest with different colours for each tree | `cargo run --release --locked -p bevy_lodlets --example autumn -- --capture <folder>` |
| Wooded Ridge | `cargo run --release --locked -p bevy_lodlets --example ridge -- --view overlook --no-hud --capture <folder>` |
| Studio | `LODLETS_STUDIO_CAPTURE=<folder> cargo test --locked -p lodlets_cli -- --ignored --test-threads=1` |

Add `--show` to `model` to colour triangles, voxels and far meshes. Ridge needs
the [test trees](docs/test-assets.md#rebuild-the-pair): copy `assets/local` from
the main checkout into your worktree.
