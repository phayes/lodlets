# Seven ways to draw and bake faster

What came of the experiments in [issue 29](https://github.com/phayes/lodlets/issues/29). **A landscape
of 100,000 trees now takes 15 to 21% less GPU time on an M1 Max.** Some dense crowds take longer.

| Scene | Before | Now | Change | Slow frames before | Now |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100,000 trees, seen from inside, still camera | 25.0 | **20.1** | −20% | 26.0 | 20.7 |
| The same with a moving camera | 25.8 | **20.3** | −21% | 27.3 | 21.9 |
| 100,000 trees, seen from the edge, still camera | 24.3 | **20.6** | −15% | 25.2 | 21.1 |
| The same with a moving camera | 24.5 | **20.8** | −15% | 25.6 | 21.6 |
| Ridge, overlook | 24.8 | **23.8** | −4% | | |
| Ridge, pines | 23.5 | 23.6 | 0 | | |
| 4,096 pines, 88 pixels wide and crowded, solid voxels | 25.5 | **23.8** | −6% | 28.4 | 24.5 |
| The same with lindens | **15.9** | 16.1 | +2% | 16.1 | 16.5 |
| The same with lindens of see-through voxels | **29.1** | 32.0 | +10% | 30.2 | 34.4 |

These are whole frames in ms of GPU time, measured on 27 December 2026 with Metal. 95% of frames are
faster than the slow one. Each number is the median of four runs that took turns with the other
version, after one pair that doesn't count, and of two runs for Ridge. "Before" is commit `4982cbe`.
The RTX 3050 wasn't available, so **none of this has been timed on NVIDIA**.

The deepest crowds take longer because they are now drawn in one pass.
[`voxel_passes: Some(4)`](dense-crowds.md#how-many-passes) brings back their earlier passes.

## What was adopted

- **Rays skip the empty border of a grid** (experiment 2). They start and end at the box around the
  voxels, and large boxes are drawn with tighter faces. This alone saves 5 to 6% in landscapes and
  dense solid crowds. Tighter faces changed 778 of 921,600 pixels in a test image by rounding.
- **One pass with Metal** (experiment 6). Four passes cost landscapes about 3 ms and save dense crowds
  0.4 to 2.9 ms. How much of the screen the trees cover
  [doesn't tell which is better](dense-crowds.md#how-many-passes), even if only large ones count. A
  choice based on what the GPU measures wasn't tried.
- **Models from `voxlets_cli` know whether their voxels are solid** (found during experiment 7). They
  were always marked as solid, so see-through ones used a loop made for solid voxels. The right one
  takes 29.0 ms instead of 43.1 for 4,096 dense crowns. Bake such files again to get this.

## What wasn't

### Rays (experiments 2, 4 and 7)

- **Diagonal planes** around the voxels would skip 27% of the rays that enter a box. They made frames
  0.8% slower, because neighbouring pixels still have to wait for each other.
- **Boxes with cut corners** on the screen changed nothing in dense crowds and cost landscapes 3% of
  their camera voxels.
- **A prism with eight sides** in place of the box is promising. It took 10.5% off the camera's frame
  in the dense crowd, where the new bounds alone take off 5.7%. It needs more data per model, and it
  has to leave out small boxes, which got 4% slower.
- **Depth maps for each crown** are faster but large. Each voxel size gets a map of the nearest and
  farthest voxels for many directions, and rays start there. No ray lost its hit in 16 million pixels.
  Skipping rays that miss saves nothing by itself.

  | Directions | Size of a map | Memory per voxel size | Dense crowd | Landscape |
  | ---: | --- | ---: | ---: | ---: |
  | 256 | 64 rows and 64 columns only | 64 KB | −1.9% | −2.4% |
  | 256 | 16 × 16 | 128 KB | −3.1% | −4.4% |
  | 64 | 32 × 32 | 128 KB | −3.3% | −3.4% |
  | 64 | 64 × 64 | 512 KB | −5.3% | −4.3% |
  | 256 | 64 × 64 | 2 MB | −9.4% | −8.0% |

  All the voxels of the landscape's tree take 3.3 MB in five sizes, so the best maps would take three
  times as much memory as the voxels. Models with many small parts would fare worse.
- **Counting voxels only where a ray hits** cost the camera 6%, because of an extra read.
- **One density for all solid voxels** saved shadows 0.5% and cost the camera 2.9%.
- **A pipeline with only the loop for solid voxels** saved 0.3 to 0.8%. That isn't worth twice as many
  pipelines.

### Groups between branches and the whole crown (experiment 3)

A nearby tree can be part triangles and part voxels. Then all its pieces are drawn on their own. To
estimate what grouping them could save, these pieces were left out altogether:

- **Ridge gains nothing** with its pieces of 256 twigs. Only 10 to 44 of 1,300 to 3,000 boxes are such
  pieces. With pieces of 32 it could gain 0.2 of 24.6 ms, but they cost 1 ms to begin with.
- **The landscape could gain at most about 7%** with pieces of 32 twigs, and 13% with pieces of 8. It
  would then be about as fast as with trees that aren't divided.

### Far meshes (experiment 5)

Ridge builds 80 far meshes when seen from far away. These are times of whole frames until all are
ready, including the CPU. Afterwards, a frame takes 9.1 ms.

| Views painted per frame | Ready after | Median | 95% | Slowest | Memory for painting |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1, as now | 12.4 s | 16.5 | 36.8 | 58.5 | 59 MB |
| 4, then 3 | 9.9 s | 33.6 | 56.3 | 64.1 | 179 MB |
| All 7 in one batch | 9.7 s | 46.2 | 74.5 | 79.2 | 229 MB |
| All 7 one by one | 9.9 s | 46.2 | 76.8 | 80.6 | 59 MB |
| 1, but none while a mesh is simplified | 19.9 s | 9.3 | 21.5 | 58.5 | 59 MB |

- **Batching saves nothing.** Seven views take the same time together as one by one.
- **Painting isn't what makes frames slow.** A view takes less than 1 ms. Simplifying the mesh does,
  and most of all its first step, which takes 20 to 30 ms at once.
- **Waiting while a mesh is simplified** makes frames steadier, but takes 60% longer in total. The
  slowest frames stay as slow.
- **The remedy belongs in `pecania`,** which should divide its first step into smaller ones.

### Strips of shadow maps (rest of experiment 1)

Shadow maps already [follow the camera](still-objects.md#shadow-maps-that-follow-the-camera) with a
margin. When one reaches its edge, only the strip that comes into view would have to be drawn. **That
isn't worth it at walking speed, but it could help fast cameras.** With 100,000 trees, a frame that
redraws a map at its edge takes about 2 ms longer from inside and 7 ms longer from the edge of the
landscape. Over all frames, that comes to:

| Speed in units per second | From inside | From the edge | Slow frames, inside | Slow frames, edge |
| ---: | ---: | ---: | ---: | ---: |
| 3 (walking) | 0.06 | 0.19 | 22.0 | 21.5 |
| 12 | 0.36 | 0.85 | 23.0 | 27.7 |
| 48 | 1.53 | 2.93 | 27.5 | 27.9 |

Times are in ms, from one run of 200 frames each. Strips could save part of the first two columns. A
frame without a redraw takes 20.3 to 21.0 ms. From speed 12 on, most of the slowest frames are ones
that redraw a map at its edge. Maps are also redrawn when trees change, which strips can't avoid.
