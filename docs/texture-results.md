# Baked texture checks

The 4K test uses the example bush with a generated 4096 × 4096 bark pattern and
a 1024 × 1024 leaf with a cutout. The pawn and sword have normal maps and
metallic-roughness data. The pine and linden in Ridge use solid colours. They
exercise the geometry switch, but cannot reveal texture compression artifacts.

| Model | RGBA8 bytes | BC bytes | File head in bytes |
| --- | ---: | ---: | ---: |
| Bush | 95,070,888 | 23,767,776 | 225,617 |
| Pawn | 67,108,860 | 16,777,296 | 772,640 |
| Knight's sword | 11,534,316 | 2,883,984 | 682,204 |

These are texture payloads including every mip. They exclude driver alignment,
the small pinned backup when streaming and allocations retained by older frames.
Both columns include any new roughness maps, so 25% applies to the same set
of maps. A material that previously had only a normal map now needs a second
map for roughness. The file head includes geometry, the index and small mips.

## Cutout coverage

For each mip, decode the BC7 blocks and sample bilinear alpha on a regular grid
of at least four positions per texel on each axis. The cutoff is 0.5. Values are
percent of the card that passes.

| Side in pixels | BC7 | RGBA8 |
| ---: | ---: | ---: |
| 1024 | 40.31 | 40.33 |
| 512 | 40.34 | 40.34 |
| 256 | 40.32 | 40.33 |
| 128 | 40.31 | 40.33 |
| 64 | 40.32 | 40.32 |
| 32 | 40.32 | 40.32 |
| 16 | 40.63 | 40.65 |
| 8 | 38.88 | 39.53 |
| 4 | 39.07 | 40.08 |
| 2 | 50.00 | 50.00 |
| 1 | 0.00 | 0.00 |

Both formats miss a two-point target at 2 × 2 and 1 × 1. The four alphas are
127, 128, 127, 128 at 2 × 2. A uniform last mip can't represent partial coverage.

## Streaming checks

The standalone Metal test magnifies a cutout, pauses loading, fetches exactly
two missing levels, drops them under memory pressure and reloads them. It checks
that each image returns exactly, and that the budget includes the duplicate
coarse levels. The Bevy check compares every frame during refinement and
eviction against both a pinned coarse image and a full-resolution reference.
To repeat it, build `cargo build --release --locked --example check`, then run
`CHECK_PARTS=streamed gtimeout 300 target/release/examples/check`.

## Visual comparisons

The headless `model` example captured each model at distances 0.3 and 0.8 at
1920 × 1080, max quality. Wait for uploads and align Bevy's eight-frame jitter
before comparing edges. The table shows mean absolute RGB change on the 0–255
scale, including the background.

| Model | BC vs RGBA8 at 0.3 | BC vs RGBA8 at 0.8 |
| --- | ---: | ---: |
| Bush | 0.1688 | 0.0697 |
| Pawn | 0.0716 | 0.0628 |
| Knight's sword | 0.0075 | 0.0036 |

The cutout edges change the most. For the closest bush view 508 pixels had
a channel change above 32. Compression preserved the overall silhouette,
visible wood detail and normal-mapped shading in the captures. Comparing
streamed BC to fully resident BC gave five exact images. The closest bush
view differed by at most five in one channel. No phone GPU was tested.

## Preliminary M1 Max runs

The Mac was on AC, but a backup kept one CPU core busy and background GPU use
was 11–16%. These figures describe that run and do not establish a quiet-machine
baseline. The release loader opened the same warm 4K bush with and without
precomputed mips. It used `ModelFile::read`, then `ModelBaker::upload`, `finish`,
an empty submission and a wait for all queue work. Discard the first load in
each process. The 15 remaining samples per version gave these medians and ranges.

| Time in milliseconds | PNG | BC blocks |
| --- | ---: | ---: |
| File read and decode | 193.50 (190.80–196.33) | 22.02 (21.75–22.74) |
| Read through GPU completion | 212.10 (209.32–216.16) | 27.61 (27.34–29.10) |

For filtering, the headless `model` example rendered the same bush at 1920 × 1080
and max quality. Each cell is the median and range of three run medians, 32 timed
frames each. Distances are multiples of the longest model dimension.

| Anisotropy | GPU ms at 0.3 | GPU ms at 0.8 |
| --- | ---: | ---: |
| 4× | 2.672 (2.657–2.724) | 2.667 (2.645–2.749) |
| 8× | 2.930 (2.803–3.052) | 2.579 (2.511–2.756) |
| 16× | 2.818 (2.708–3.188) | 2.735 (2.693–3.036) |

4× had the lowest median at the closest view and is the default. The
measurements overlap at the other distance. BC compression adds bake work
and generated roughness maps can increase file size on individual assets.
