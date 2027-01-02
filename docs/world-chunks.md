# Experimental world chunks

A chunk replaces several **whole, static voxel models** with one voxel
box. The GPU builds it from the coarsest resident levels. There is no bake
step or new data in the file. The option starts off. Use it to experiment
with overlapping objects. Keep [far meshes](models.md) for existing far
groups and mixed models. Merging sparse trees can make rays much slower.

## Try it

In Studio, open **World chunks** in the preview controls. Enable merging
and turn on the orange debug colour. A single copy of a model will stay
unchanged. In Bevy, set `LodModelSettings.chunks` to `Some(LodChunks::default())`
and read `LodModelStats.chunks` in the render world.

For wgpu, retain one `draw::Chunks` per scene and device. Call `update`
after advancing the scene, passing models in look order, the perspective
cameras and the space left for chunks. Poll the device between frames.
Before each camera calls `Renderer::prepare`, call `Chunks::prepare`
on the original scene and a fresh vector of those looks. Use the scene it
returns together with the extended looks. Keep the original scene for
updates. Pass no model for a look already used in a far group.

* `edge` is the width in world units of a cell at the finest chunk size.
  `span` is the width of a patch in cells. At each subsequent size the
  patch and its cells are twice as wide. There are up to eight sizes.
* Each object's centre picks one patch. The field includes the whole
  crown, even across the patch boundary. The most demanding camera
  determines the largest acceptable size, in pixels. The GPU fills
  each size directly from the original fields. The patch cannot use
  cells finer than its source. A cell more than 16 times as wide as
  a member's source leaves that member separate.
* `minimum` defaults to 24. Empty space can mean extra traversal even
  with many objects. A second check rejects patches with fewer than one
  source record per 48 grid cells. Set `include_sparse` to study those
  cases. Both tests are heuristics.
* The default cache allows 64 MiB, up to four builds per update and
  at most 48 MiB of outstanding build buffers. Set `bytes` lower to try
  tighter memory. The plugin takes what is left of the shared allowance.
  It estimates how many builds fit in the remaining GPU time from completed
  build queries. `build_ms` is cumulative GPU time for splatting and packing.
  Commands, copies, CPU planning and the renderer's pooled buffers cost extra.
  The model counter already includes resident chunk bytes. After exhausting
  the shared allowance, building pauses for eight updates. Changing a
  member replans its old and new patch. Larger camera moves replan the
  visible world. Stored shadow maps can still refresh when the set changes.

## What the GPU does

One workgroup reads a 4 × 4 × 4 block. Each occupied source cell contributes
its colour, opacity and rotated normal distribution to the bin containing
its centre. The weight is its covered area relative to a destination face.
The largest individual contribution chooses the finish. A second dispatch
writes occupancy masks, a record offset for each block and eight bytes
per occupied cell. These encode colour, palette index, the diagonal of the
normal distribution and optical thickness. A small asynchronous readback
gives the length and GPU duration. The renderer copies just the compact
records and headers into its normal voxel pool. Camera and light rays
use the same cache.

Originals draw while a build is pending. If a member changes or disappears,
the old membership is discarded. An object moving this frame stays separate.
The cache also leaves out shear, non-uniform scale, shader displacement,
triangle-only parts and incomplete or compact source fields. Objects with
custom numbers only join if the app supplies a function that chooses the
numbers of each patch: `LodCombinedData` in Bevy, or the `combine` argument of
`Chunks::update`. When an object's numbers change, the function runs again in
that frame and the patch isn't rebuilt. A mixed model needs one whole voxel part and forced voxel
mode. Palettes join by exact equality. More than 256 finishes reject a
patch, preserving the original materials. Priority is unavailable in a
resident voxel finish. This version does not combine per-material votes,
simplify a full palette or cull interior cells.

Switches are whole-patch replacements. Aggregating coarse voxels can thicken
or thin leaves, and a change of patch can be visible. There is no temporal
crossfade or independent shadow level selection. Keep this path optional
pending a better choice of groups and a visual review.

## Development runs

Apple M1 Max, Metal, release, 1080p, maximum quality, fixed camera, no wind,
12 paired frames after warmup. Other programs were active. These preliminary
observations are only suitable for deciding what to try next.

Whole-frame GPU time in milliseconds, median / p95. These comparisons
allow sparse patches to exercise the renderer. Use the normal density
filter in an application. Still views can reuse their shadows.

| Layout | Original | Chunks | Merged | Cache MiB |
| --- | ---: | ---: | ---: | ---: |
| 4,096 scattered, 88 px | 9.86 / 10.60 | 28.26 / 29.47 | 4,020 | 31.5 |
| 100,000 trees | 10.73 / 11.39 | 13.18 / 14.76 | 29,771 | 37.4 |
| Ten deep, 128 px | 8.83 / 10.05 | 6.21 / 7.07 | 4,096 | 3.4 |
| Ten deep, 88 px | 5.70 / 6.10 | 5.15 / 5.85 | 4,065 | 5.7 |
| Ten deep, 64 px | 4.48 / 5.58 | 3.30 / 3.69 | 4,096 | 3.1 |
| Ten deep, 32 px | 3.13 / 3.35 | 2.26 / 2.65 | 4,096 | 2.9 |
| Ten deep, 16 px | 3.26 / 3.48 | 2.04 / 2.61 | 4,096 | 2.9 |

At 88 pixels ten deep, chunks of width 48 averaged 56 trees and
0.17 ms to build on the GPU. Halving the width took the cache from
72 to 264 patches and increased total build time from 12.5 to 23.3 ms.
Setting the cache to zero drew all originals. The tight 100,000-tree
view took 87 frames to fill 672 patches. Their 2.69 million occupied
cells would have used another 30.8 MiB with 20-byte records. That is
a size estimate. This run did not measure a second encoding.

With `--redraw-shadows` over 16 paired frames the 88-pixel stack took
8.65 / 9.79 ms separately and 7.63 / 8.84 ms merged. Shadow boxes fell
from 8,192 to 206. Extra GPU time over empty fell from 6.88 to 5.89 ms,
short of the proposed 40% reduction. Normal density and minimum settings
rejected all patches of the scattered crowd. That view took 9.86 ms
with or without the cache. Use `--sample-at 256` to align the temporal
sample after loading and building for matched stills. At sample 120,
the zero-cache run differed from the baseline at eight of 2,073,600
pixels, by at most two 8-bit levels. Repeating the baseline differed
at ten pixels with the same maximum. The original draw counts matched.

Use the [crowd recipe](budgets.md#reproduce) and build the grove example
first. For a baseline omit `--chunks`. Add `--show-chunks` to see the
merged cells and `--chunk-mib 0` to test falling back.

```sh
gtimeout 240 target/release/examples/grove /tmp/crowd.lodlets --fixed --still --count 4096 --pixels 88 --spacing 0.22 --layers 10 --pairs 12 --chunks 0.0625 --span 48 --chunk-pixels 3 --minimum 4 --include-sparse --capture /tmp/stack.png
gtimeout 240 target/release/examples/grove /tmp/crowd.lodlets --fixed --forest --count 100000 --pairs 12 --chunks 0.5 --span 64 --minimum 6 --include-sparse --capture /tmp/forest.png --flight /tmp/chunk-flight
```

For the size sweep, use 128, 64, 32 and 16 pixels with a cell width
of the pixel count divided by 1,024, a cell pixel limit of 48 times
that width and a minimum of two. For side-by-side trees use 192
objects, spacing 1.02 and one layer. See also the [earlier CPU
experiment](aggregation.md).
