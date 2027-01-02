# Sky visibility from voxels

This experiment stops at the first stage of [#47](https://github.com/phayes/lodlets/issues/47).
It estimates the visible fraction of the upper hemisphere. There is no bounced light,
glow transport or reflection pass. All of this is opt-in.

## Try it

[Prepare the trees](test-assets.md#rebuild-the-pair) first. Build before running any
GPU command. Use a timeout and an output directory outside the checkout.

For a live comparison, start Ridge with `--wooded --view pines --paused` and
tick **Sky occlusion** in the **Quality** panel. The viewer prepares the
`.light` files at startup. Use `--sky-occlusion` to start with the box checked
or to enable the effect for a headless capture.

```sh
cargo build --locked --release -p bevy_lodlets --example ridge
cargo build --locked --release -p lodlets_wgpu --example sky_reference
gtimeout 300 target/release/examples/ridge --sky-occlusion --bake-only
gtimeout 160 target/release/examples/sky_reference
common="--wooded --paused --no-hud --size 1920x1080 --view pines,0.6,1,overlook --sample-at 160"
# Run the following in bash.
gtimeout 350 target/release/examples/ridge $common --flight 96 --capture /tmp/ridge-off
gtimeout 350 target/release/examples/ridge $common --flight 96 --sky-occlusion --capture /tmp/ridge-sky
```

Ridge mixes 68% of the estimate with 32% open sky to keep shaded leaves
legible. Use `--sky-strength 1` to see the full effect. Compare shaded trunks,
the track and the edges of crowns. A flight produces numbered PNGs and a CSV.
The optional lighting interval is delayed, so compare a distribution of these
samples with the entire flight. Avoid matching a timing to a specific image.

## From geometry to indirect light

* `lodlets::lighting::LightCopy::bake` samples every placement directly from
  triangles at three widths in Ridge, including the wood that stays meshlets.
  It uses four strata per axis, uniform optical depth, alpha masks and no
  stochastic removal. Pass the model and its config before throwing away
  source meshes. The copy has no colour, normals or information about wind.
* `LightCopy::encode` and `decode` take the same 16-byte key. Include identity
  and light settings. Ridge uses adjacent `.light` files. An old, corrupt or
  missing copy triggers another CPU bake. Each file has a signature, key and
  content checksum, then compressed field headers, delta indices and depths.
  The drawing file and the headless CPU path can be used independently.
* Supply other geometry, especially the ground, as ordinary copies or with
  `Field::new` and `LightCopy::new`. Indices are x-fastest. Pass an optical depth
  of `-ln(transmission)` for one cell width. Submit all placements, even when
  outside the frustum, to `lodlets_wgpu::lighting::LightScene::add`. Use an
  orthogonal transform with nonzero scale. Place a copy only once.
* Create a `LightGrid` per moving view and call `update` before drawing. Each
  96³ cascade doubles the cell width (0.5, 1, 2 and 4 m here), snapping every
  12 cells. The CPU rejects instances outside each moved box. A GPU pass adds
  fixed-point extinction from the nearest suitable source levels. Choose
  lighting copies fine enough for the closest grid. The merge splits large
  cells up to four ways per axis. Very stretched objects can leave gaps.
  A view needs 13.5 MiB for density plus source buffers. Read the exact sizes
  from `grid_bytes` and `source_bytes`. Unlike
  [world chunks](world-chunks.md), partially transparent cells from every
  part matter and there is no winner-takes-all palette.
* Prefix WGSL with `lodlets_wesl::LIGHT_GRID`, then use `grid.bindings()`
  in group 0. Call `light_path(position, unit_direction, distance, spread)`.
  Start inside the grid, using world units. Spread is cone diameter per unit
  distance, or zero for a ray. Read `transmission` and `half_distance`
  (the distance limit if still over half lit). Rays stop at the last box,
  six optical depths, the distance limit or 512 steps. The standalone
  `lighting::trace` reads back batches for tools and tests.
* Attach `bevy_lodlets::LodLighting::new(Arc::new(scene))` to a deferred
  camera with depth and MSAA off. Replace the Arc to rebuild lighting on
  layout changes. Each view caches 40 × 20 × 40 world-space sky samples,
  spaced 2 m apart. Eight new directions per update reach 64 after eight
  frames. The 56 m cones widen with distance. On movement overlapping
  probes keep their world coordinates. Entering probes and those newly
  covered by finer cells start fresh.
  The cache fades to open sky at its edges. Wind and animated geometry are
  absent from this static lighting scene.
* Bevy's irradiance volumes add light. Ridge already has a global ambient
  source. Two fullscreen passes multiply the existing deferred occlusion
  byte by interpolated sky visibility before Bevy lights the scene, preserving
  the remaining material data, the sun and the leaf transmission pass.
  This also covers deferred terrain from other renderers. Forward and unlit
  materials do not participate. A 1080p scratch attachment costs about 32 MiB
  per participating view plus about 1 MiB of probes. At 4K the attachment takes
  about 127 MiB. The [memory budget](budgets.md#lighting) includes all of this
  and the grid, and leaves the rest to models. The time budget includes the passes.
  Enable `measure` for delayed, last-view `LodLightStats` in the render world.
* The same `LodLighting` component can supply [voxel shadows](voxel-shadows.md)
  for point lights and the distant sun. These share the static density grid.
  Set `sky` to zero to skip sky sampling and the occlusion passes. Their probes
  and scratch attachment stay allocated until the memory budget needs the space.

## First observations on M1 Max

These are diagnostics from development captures with other apps active.
Bake times include writing the data after loading the source. Drawing times
come from separate initial builds. The rock rows isolate Ridge's sandstone
outcrops for comparison in bake-only mode. The scene already includes them.

| Model | Cell width | Drawing bytes | Light bytes | Extra | Drawing bake | Light bake |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linden | 0.25 m | 41,486,653 | 10,510 | 0.025% | 1.8 s | 0.254 s |
| Pine | 0.25 m | 3,472,870 | 2,274 | 0.065% | 50.9 s | 4.368 s |
| Scenery | 0.8 m | 41,649,559 | 490,484 | 1.18% | 6.3 s | 1.070 s |
| Rock | 0.25 m | 135,440 | 80,185 | 59.2% | 0.012 s | 0.040 s |
| Rock | 0.8 m | 135,440 | 9,650 | 7.1% | 0.009 s | 0.005 s |

The three loaded copies add 503,268 bytes combined (0.58%). Both rock
widths miss the proposed 5% per-file limit.

`sky_reference` uses the exact triangle BVHs in `tools/reference`,
including wood. At each of 24 fixed positions a metre above the tree base
it compares 1,024 equal-area hemisphere directions with the same rays through
the actual GPU grid. Values below are percentages of open sky and errors in
percentage points. This isolates tracing before the sparse probes, wider
cones, bias, artistic mix or interpolation used by Ridge.

| Tree | Exact | 0.5 m grid | Mean absolute error | Worst point | Mean error at 0.25 / 1 m |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linden | 92.95 | 91.47 | 1.53 | 9.06 | 0.83 / 2.28 |
| Pine | 97.04 | 97.48 | 0.83 | 7.43 | 0.80 / 1.40 |

| 1080p view | Off (ms) | 68% (ms) | Lighting interval (ms) |
| --- | ---: | ---: | ---: |
| Pines | 26.59 / 27.39 | 27.36 / 28.61 | 0.78 / 1.48 |
| Trail at 0.6 | 21.74 / 22.65 | 22.52 / 23.67 | 0.77 / 1.90 |
| Trail end | 21.05 / 29.88 | 21.44 / 30.37 | 0.77 / 6.44 |
| Overlook | 28.28 / 29.34 | 29.10 / 30.56 | 0.70 / 1.16 |
| Flight | 48.75 / 57.99 | 49.80 / 57.59 | 9.34 / 11.36 |

GPU median / p95. The static views use 32 settled frames each. The moving
camera includes capture work. At least one grid changed on 66 of 96 frames.
The lighting interval brackets the material buffer on the GPU. It can overlap
other work and differs substantially from the whole-frame delta. The moving
interval misses 2 ms. An experiment keeping the first eight rays but refining
with two at a time took 9.59 / 10.97 ms and needed 29 frames to settle.
Keep eight for now. Background utilization ranged from 12% to 17% before
and after the sweep. Repeat on a quiet GPU before drawing performance conclusions.

The effect is strong in the pine stand. Full occlusion loses shaded detail.
The sparse grid, upward bias and uniform densities can leak light or shade
the wrong side of an edge. Review the flight and the stills before adopting
this or proceeding to one bounce.
