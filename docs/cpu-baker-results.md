# CPU baker measurements

The CLI, Studio and Ridge build imported models on the CPU by default.
The Rust implementation can split a large surface between workers. The
C++ builder wins on a single worker. For dense repeated foliage the optional
`--backend hybrid` builds the meshlets on the CPU and uses the existing GPU
voxel baker. See [choosing a backend](models.md#choose-a-baker).

## Conditions

These are **diagnostic measurements** on 30 December 2026, Apple M1 Max,
64 GiB, macOS 26.7.3 on mains power. A background backup occupied about
one CPU core. Treat small differences as inconclusive. Repeat on an idle
machine before using these figures as a regression baseline.

The [comparison example](../tools/quality/compare_bakers.rs) used an
optimised build, a loaded glTF source, one plan and eight Rayon workers.
It rotated the order, excluded the first pass of each implementation and
saved and reloaded each file outside the bake timer. GPU jobs include
upload and readback on an open device with Metal ray queries enabled.
These measurements exclude startup and saving. Times are medians in ms
with the full range in parentheses.

| Workload | Runs | Rust across surfaces | C++ across surfaces | Rust within surfaces too | GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pawn meshlets | 4 | 89 (88–92) | 78 (77–79) | 48 (47–50) | 471 (460–477) |
| Pine meshlets | 4 | 259 (258–260) | 197 (196–198) | 104 (102–107) | 789 (774–792) |
| Linden combined | 4 | 3,795 (3,783–3,813) | 3,265 (3,250–3,283) | 2,002 (1,981–2,008) | 2,437 (2,422–2,446) |

With one worker, six measured runs gave 340 ms (339–341) for Rust
and 265 ms (263–268) for C++ on pine. Pawn took 93 ms (93–94) and
80 ms (79–81) respectively. For each implementation both models produced
identical saved bytes with one and eight workers.

The [combined recipe](../tools/quality/recipes/combined.yml) grows surviving
foliage, switches to compact voxels and splits large groups. The pine has
125 million placed foliage triangles. Both the merged canopy and its ten
pieces need fields. The hybrid path avoids GPU meshlet construction while
retaining hardware ray queries for the fields.

| Workload | Runs | CPU | Hybrid | GPU |
| --- | ---: | ---: | ---: | ---: |
| Pine combined | 3 | 17,620 (17,337–17,638) | 557 (556–562) | 1,209 (1,196–1,226) |
| Bush combined | 3 | 48 (46–49) | 41 (40–50) | 308 (306–325) |
| Pawn voxels | 6 | 68 (67–74) | 131 (126–133) | 49 (42–59) |

For the pawn, use three solid levels starting at 0.002 with eight samples
per axis. On the same prepared data, CPU triangles took 8.9 ms (8.2–9.3)
and reference rays 31.3 ms (30.2–33.4). For the four bush foliage levels,
triangles took 40 ms (39–46) and rays 410 ms (407–412) over four runs.
These totals exclude preparation, texture conversion and model assembly.

## What changed

- `meshoptimizer-rs` 0.2.20 requires maximal workspace limits for work
  within one surface. Confirmed on the linden's 2,241,280-triangle petiole
  surface alone. One warm build phase took 3.22 seconds on one worker and
  1.39 on eight. The eight-worker process used more CPU seconds than elapsed
  seconds. Peak process memory including import and verification was about
  833 MiB on eight workers. Use `cpu` on memory-constrained machines.
- Caching bounds validation once per surface cut the petiole encoding phase
  from 14.43 seconds to 0.21 in a spot check with identical files. Reusing
  joined indices cut indexing from 524 ms to 138 ms.
- Small triangles use their projected bounds and the same depth and edge
  tests as clipped triangles. The pine CPU bake dropped from about 28 seconds
  to 16–18 seconds with identical files. Packing in batches bounds the temporary
  voxel records to 65,536 cells. Active IDs and final output still scale with
  grid occupancy.
- Texture conversion uses a lookup table and parallel pixel loops. Encoding
  images and compressing independent sections in parallel with Zstandard
  level 3 reduced the pawn save from about 265 to 56 ms. The file grew
  from 13.12 MB to 13.77 MB. The container layout stayed the same.

## Visual follow-up

Rendering the full pine revealed a regression after these timing runs.
Growing needles uniformly made many of them reach the displacement limit
before the requested area. All four groups at the fourth step failed the
area floor. Growing mostly across each needle and accounting for the
movement at the previous step let the canopy simplify from 6,264 to 194
triangles per repeated shoot before reaching the floor. The same file
format and settings work with both the CPU and hybrid paths. In the model
example at a distance of 1.5 model lengths, the rendered triangle count
fell from 15,860,240 to 694,054. The full GPU bake drew 478,427 there.
At 0.5 lengths, the revised model drew 54,659 versus 58,727 on the GPU bake.

For reruns, see the [commands](cpu-baker-plan.md#prepared-comparison).
Include `--gpu hardware` and `--only rust-parallel,hybrid,gpu-rt`
for the combined comparison. For the meshlet comparison include
`--only rust,native,rust-parallel,gpu-rt`. Use full balanced rounds for
close calls. All rows here describe the CPU baker milestone, before later
recipe and storage changes.
