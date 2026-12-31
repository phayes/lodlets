# CPU and GPU meshlets

The [local fork](../vendor/meshoptimizer-rs/README.md) starts from
`meshoptimizer-rs` 0.2.20. It owns the CPU and GPU algorithms, shaders, buffer
allocation, Nibe sort plan, submission and readback. A caller can share its
device, queue and compiled pipelines across a whole batch.

## Choosing a path

- `lodlets bake` defaults to `cpu-parallel`. It builds a complete file from
  triangles without opening a graphics device. On a server build the CLI with
  `--no-default-features`. The CPU dependency tree excludes wgpu and Nibe.
- `--backend hybrid` builds the same meshlets while the GPU bakes voxels.
  `--backend hybrid-sequential` runs the two jobs in sequence.
- `--backend hybrid-spatial` also lets the fork use the GPU for large,
  disordered triangle surfaces. Use the `gpu` feature or the default Studio
  build. An explicit GPU backend needs an adapter. The fork can choose CPU
  meshlets even while voxels run on the GPU.
- `--backend cpu` keeps upstream Rust grouping within each surface.
  `--backend native` uses the C++ `meshopt` bindings with the `native-meshopt`
  feature. All CPU voxel paths clip triangles directly.

See [all the backends](models.md#choose-a-baker). Use `--force` when switching
builders on a cached model. Grouping can change coarser geometry and file
size. This optimisation uses the same format as `issue-40`. The updated
bake fingerprint makes the CLI rebuild older cached output once.

### Calling the fork

With `clusterlod`, use `clusterlod::BatchBuilder::default()`. With the fork's
native `gpu` feature, call `BatchBuilder::with_gpu(&device, &queue)` once,
using a device and its own queue. Pass the builder to
`lodlets::cpu::CpuBaker::Batched(&builder)`, or call
`builder.build(config, mesh, &mut workspace)` directly. Allow the calling
thread to block. With `parallel`, use a Rayon pool to control concurrency.
For independent builds share the builder and supply a workspace per call.

## How it works

1. The LODlets baker welds indexed vertices per surface. A hash-table hit
   still compares every retained attribute, including vertex colour. Both
   signs of zero match. For scattered face lists over large vertex arrays,
   keep source vertex order to preserve short index deltas. Otherwise assign
   vertex IDs on first use.
2. The fork samples 128 runs of 64 triangles on surfaces with at least
   65,536 triangles. Smaller surfaces and explicit `cluster_spatial` builds
   retain the original initial clustering. For tightly ordered input, pack
   consecutive faces up to either meshlet cap. For moderately local input,
   build adjacency within runs of 8,192 triangles. On scattered input, sort
   first. When triangles reference nearby vertices and the vertex array
   itself has good spatial locality, sort by the lowest vertex index. In
   other cases use centroid Morton keys. Linear packing retains triangle
   order within each run and skips the optional meshlet topology optimiser.
   The adjacency builder still uses the configured optimisation level.
3. The GPU path handles scattered surfaces with at least 524,288 and fewer
   than 2²⁴ triangles. It supports up to 128 vertices per meshlet, moderate
   coordinates and at most 384 MiB of explicit device buffers per builder.
   Unsuitable device limits, input range or size select CPU processing.
   The CPU welds positions and prepares locks while the GPU runs.
   A failed submission, timeout or lost readback switches this builder to
   CPU grouping, including the current surface. The CLI warns about that
   change. A caller can check `builder.gpu_available()`. Invalid returned
   face IDs or runs are errors. GPU voxels still require a functioning adapter.
4. One submission generates keys, runs Nibe's radix sort and groups faces
   in runs of 512. Vertex-based keys only need the indices. The result is
   one word per triangle with its original ID and the vertex count on the
   last triangle of a meshlet. The CPU checks the permutation before using
   it, computes bounds and groups the complete surface. GPU Morton keys use
   ten bits per axis, CPU keys use sixteen. The cuts can differ.
5. Partitioning and seam detection share distinct position representatives
   per meshlet. Simplification keeps material and vertex locks. After a
   linear first pass the builder can pack the simplified faces in order
   too. It assigns refinement IDs during ordered assembly. The first level
   preserves all input triangles, including duplicates and degenerates.
6. LODlets measures area and encodes independent groups in parallel. It
   assembles bounds and stream offsets in the original group order. The
   encoder reuses worker workspaces in batches of up to 256 groups. Local
   indices are extracted after any foliage growth has changed the geometry.

### Memory and work

The upstream `build_parallel` needs maximal limits to parallelise a surface.
The fork's `BatchBuilder` uses finite budgets, by default 1 GiB and 2³⁴
counted visits per meshoptimizer call. At most 32 initial runs or 128
simplification groups share the remaining limits at once. Smaller budgets
and larger groups reduce concurrency. When a job exhausts its share,
ordered assembly retries that item serially against the remaining budget.
Both attempts count towards the work limit. Exhausting the whole budget
returns `LimitExceeded`. Pending clusters
reserve space based on the current meshlet count and can grow as needed.

These limits cover algorithm workspaces. Total process memory also includes
the source, other simultaneous surfaces, conversion and encoding, images,
voxel data, device allocations and the output file.

## Measurements

These are **preliminary** M1 Max measurements from 31 December 2026 on AC
power. WindowServer and background applications were active. GPU load was
often 10–25% outside runs. Discard these numbers for regression testing and
repeat on an idle machine. The comparison tool used release binaries,
warmed each backend once, rotated their order and read every saved result
back outside the timed intervals. All cross-revision byte comparisons used
the same bake fingerprint before updating the cache key. Each range gives the minimum and maximum.

### Meshlets without voxels

Median bake time in milliseconds over four runs of
[the meshlet recipe](../tools/quality/recipes/meshlets.yml). This includes
indexing, hierarchy construction, encoding and packing on a loaded model.

| Model | Workers | Rust fork | Native C++ |
| --- | ---: | ---: | ---: |
| Pine | 1 | 327 (324–329) | 254 (253–254) |
| Pine | 8 | 86 (86–89) | 185 (185–186) |
| Linden | 1 | 2,680 (2,670–2,694) | 3,716 (3,703–3,729) |
| Linden | 8 | 534 (528–554) | 2,910 (2,898–2,969) |

The Rust files matched byte for byte across worker counts. On the linden's
2,241,280-triangle petiole surface, the [original Rust builder](cpu-baker-results.md)
took 3.22 s on one worker and 1.39 s on eight. The fork took about 1.45 s
and 0.40 s respectively for that stage. On eight workers the old initial
clustering and bounds together took about 0.93 s. The ordered scan and
bounds took 59–83 ms. Partitioning and locks went from roughly 139 ms to
70–75 ms, and encoding went from roughly 210 ms to 33–44 ms. Stage times
overlap across surfaces.

### Full bakes on an open device

Six measured runs per backend, eight workers, Metal ray queries for voxels.
Times include upload, GPU dispatches, synchronisation, readback and file
assembly. The final two columns also include saving. The medians are in ms.

| Model | Hybrid | Hybrid spatial | Hybrid with save | Spatial with save |
| --- | ---: | ---: | ---: | ---: |
| Bush | 34.5 (34.1–35.3) | 34.6 (34.3–34.9) | 36.1 | 36.3 |
| Pawn | 887 (869–895) | 880 (879–890) | 915 | 911 |
| Pine | 447 (441–453) | 444 (440–449) | 464 | 463 |
| Linden | 551 (541–556) | 549 (535–562) | 700 | 701 |
| Linden, shuffled faces | 571 (565–584) | 570 (552–590) | 720 | 721 |
| Linden, shuffled faces and vertices | 766 (732–783) | 741 (738–759) | 1,007 | 992 |

The first four cases used CPU meshlets in both modes. The last two used
the integrated GPU path in `hybrid-spatial`. The ranges overlap in both
cases, so the additional GPU step stays optional. On fully scrambled
input the CPU and GPU files were 62.95 and 65.35 MB. On shuffled faces
the files matched at 43.21 MB. The bush, pawn and pine matched the
[pre-fork hybrid](hybrid-performance.md) byte for byte. On the original
linden the pre-fork hybrid took 1,840 ms and produced a 43.71 MB file.
The new one produced a 40.57 MB file.

### Separate processes

Fresh launches of `lodlets bake --backend hybrid --force` on the original
linden, one warm-up and four measured runs per version in alternating
order. These include source import, device creation, bake and save.

| Version | Wall seconds | CPU seconds across threads | Peak RSS in MB |
| --- | ---: | ---: | ---: |
| `issue-31-overlap` | 6.16 (6.11–6.18) | 9.51 (9.48–9.55) | 1,075 (1,039–1,082) |
| `issue-31-fork` | 5.41 (5.34–5.43) | 8.15 (8.08–8.18) | 749 (722–756) |

`/usr/bin/time -l` reports the process high-water mark. GPU allocations may
be missing. Requesting a device took about 4.5 seconds on this machine, so
reuse one open device across a batch.

## Visual check

The Bevy model example forced meshlets at 0.25, 0.5 and 1.5 model sizes
with maximum quality. Each comparison used the same 1,920 × 1,080 camera
and frame 352. Distances below one crop the crown, so the last view checks
the whole tree. Against the original pre-fork linden, the foliage density
and silhouette looked similar. Individual twigs and leaf edges moved.

| Linden variant | Triangles at 0.25 | At 0.5 | At 1.5 | Largest mean absolute RGB change out of 255 |
| --- | ---: | ---: | ---: | ---: |
| Before fork | 200,718 | 177,710 | 98,604 | 0 |
| Original order | 215,216 | 181,228 | 91,564 | 0.186 |
| Shuffled faces, CPU and GPU | 216,060 | 181,560 | 91,564 | 0.186 |
| Shuffled faces and vertices, CPU | 259,297 | 212,639 | 91,564 | 0.193 |
| Shuffled faces and vertices, GPU | 264,112 | 215,838 | 91,564 | 0.195 |

The mean includes the background. Individual pixels changed by up to 172
out of 255. At the nearest view the ordered tree drew 3,080 meshlets
instead of 3,823, but 7% more triangles. Fully shuffled data cost up to 32%
more triangles there. Check close views on other models before changing
the grouping thresholds. Batching smaller surfaces in an earlier trial
raised pine's 1.5-distance triangle count from 694,054 to 1,180,954.
The 65,536-triangle threshold restored the original pine file.

## Reproducing the checks

Use the [test assets](test-assets.md) and [comparison
example](../tools/quality/compare_bakers.rs). Change the output directory
for each run. Substitute `PISY5.glb` for pine. The benchmark-only
`profile-meshlets` feature and `MESHOPT_PROFILE=1` together print stage
timings in milliseconds and identify the selected grouping path.

```sh
cargo build --release --locked -p lodlets_cli --no-default-features \
  --features gpu,native-meshopt,profile-meshlets --example compare_bakers --bin lodlets
RAYON_NUM_THREADS=8 MESHOPT_PROFILE=1 gtimeout 300 target/release/examples/compare_bakers \
  assets/local/rami/TICO5.glb --config tools/quality/recipes/combined.yml \
  --gpu hardware --only hybrid,hybrid-spatial --runs 6 --output bakes/hybrid-fork
RAYON_NUM_THREADS=8 gtimeout 300 target/release/examples/compare_bakers \
  assets/local/rami/TICO5.glb --config tools/quality/recipes/meshlets.yml \
  --only rust-parallel,native --runs 4 --output bakes/meshlet-fork
cargo build --release --locked -p bevy_lodlets --example model
gtimeout 240 target/release/examples/model bakes/hybrid-fork/hybrid.lodlets \
  --quality max --mode meshlets --distances 0.25,0.5,1.5 --sample-at 352 \
  --capture /tmp/linden-fork
```

The scrambled cases are synthetic stress tests. In a copy of `TICO5.glb`,
permute the rows of index accessor 8 viewed as little-endian `u32` triples
using `numpy.random.default_rng(31).permutation(face_count)`. Keep each
triangle's winding. For the second case use a fresh seed of 56 to permute
both position and normal rows of accessors 6 and 7 together, remapping
the shuffled faces with the inverse permutation. The referenced positions
and normals should match exactly before and after the second step.

Run the standalone fork checks from the repository root. The final test
needs a native compute adapter.

```sh
cargo test --release --locked --manifest-path vendor/meshoptimizer-rs/Cargo.toml \
  --features clusterlod,parallel --lib --tests
cargo test --release --locked --manifest-path vendor/meshoptimizer-rs/Cargo.toml \
  --no-default-features --features clusterlod --lib batch::tests
cargo test --locked --manifest-path vendor/meshoptimizer-rs/Cargo.toml \
  --features gpu --lib --no-run
gtimeout 180 cargo test --locked --manifest-path vendor/meshoptimizer-rs/Cargo.toml \
  --features gpu --lib device_runs -- --ignored --test-threads=1
```
