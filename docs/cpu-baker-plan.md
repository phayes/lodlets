# Plan for a CPU model baker

Bake a glTF file or an in-memory `SourceModel` into a complete
`.lodlets` model on a machine with no GPU. Build meshlets on the CPU and
derive voxels directly from triangles, as proposed in
[issue 31](https://github.com/phayes/lodlets/issues/31). Make the CLI faster
and keep Studio responsive while it bakes.

Start with a correct CPU implementation. Measure it on real models, optimise
the expensive steps, then try Nibe on the GPU only where the measurements
justify it. **A small file format change is welcome if it saves bake time.**
Keep GPU baking available for geometry already on the device. Runtime
rendering and the far meshes built while drawing are outside this change.

**The CPU path must remain complete on headless servers.** Every supported
recipe for a CPU source must work without a GPU, graphics driver, display
or software graphics adapter. Every accelerated step keeps a tested CPU
implementation. Both paths produce files the same renderer can load.

## Implementation status

The [CPU baker](../crates/lodlets/src/cpu.rs) now produces complete models.
The CLI, Studio, Ridge cache and sample glTF use the parallel Rust builder.
Both Rust builders use bounded meshoptimizer workspaces. Use `--backend cpu`
for upstream grouping or `--backend native` for C++ with `native-meshopt`.
The optional `hybrid` backend bakes GPU voxel fields while the CPU builds
meshlets. `hybrid-spatial` can also use GPU sorting and clustering in the
[local meshoptimizer fork](meshoptimizer.md). The procedural tree stays on
the GPU. Bake fingerprints change independently of the readable file version.

- [x] Bake on servers without an adapter. The [headless test](../tools/model_bake/tests/headless.rs)
  exercises the CLI on a generated masked glTF, including a compact shared field.
- [x] Build both meshoptimizer variants and check the decoded triangles,
  winding, colours, grown vertices, full reads and streamed reads in
  [CPU tests](../crates/lodlets/tests/cpu_baker.rs).
- [x] Rasterise clipped triangles using the original projected edges for
  barycentrics. Each worker keeps a depth buffer for visibility. This covers
  alpha rejection and overlapping colours from the start. Compare against
  `Prepared::ray_level` on small inputs.
- [x] Verify that the GPU decodes a CPU-built model and that its decoded
  triangles cover the test sheet. Run `combined::device_decodes_cpu_meshlets`
  in the [GPU tests](../crates/lodlets_wgpu/tests/combined/mod.rs).
- [x] Check the sample bush, rock and pawn in the windowless Studio test.
  Save and reopen the preview and force the leaf handoff in both directions.
- [x] Compare the full CPU, hybrid and GPU paths on trees. See the
  [benchmark notes](cpu-baker-results.md) for the conditions and remaining tests.
  The original investigation plan below records proposed experiments, including
  ones beyond this implementation.

### Prepared comparison

The [comparison example](../tools/quality/compare_bakers.rs) reuses a loaded
model, balances run order, saves the latest file from each builder and
checks every readback outside the timer. It writes raw nanoseconds for
baking and saving. Iteration zero is the warmup. Use the
[meshlet](../tools/quality/recipes/meshlets.yml),
[voxel](../tools/quality/recipes/voxels.yml) and
[combined](../tools/quality/recipes/combined.yml) recipes separately.
All three plans were checked on both RAMI glTF files with `--dry-run`. The voxel comparison uses the
same prepared scene for geometry and reference rays at each size.

Build the example independently of running it. Use a fresh output directory for each run. Restrict the comparison with
`--only rust,rust-parallel,native` or `--only hybrid,gpu-rt` as appropriate.
For N jobs, pass `--runs` a multiple of N when N is even, or 2N when odd,
to balance the order of adjacent jobs.

```sh
cargo build --release --locked -p lodlets_cli --no-default-features --features native-meshopt --example compare_bakers
mkdir -p bakes/cpu-baker
asset=assets/local/rami/PISY5.glb
runner=target/release/examples/compare_bakers
RAYON_NUM_THREADS=1 "$runner" "$asset" --config tools/quality/recipes/meshlets.yml --output bakes/cpu-baker/pine-serial
RAYON_NUM_THREADS=8 "$runner" "$asset" --config tools/quality/recipes/meshlets.yml --output bakes/cpu-baker/pine-parallel
RAYON_NUM_THREADS=8 "$runner" "$asset" --config tools/quality/recipes/voxels.yml --output bakes/cpu-baker/pine-voxels --voxel-reference
RAYON_NUM_THREADS=8 "$runner" "$asset" --config tools/quality/recipes/combined.yml --output bakes/cpu-baker/pine-combined
```

For the GPU comparisons add `gpu` to the feature list, then pass
`--gpu hardware` or `--gpu compute` to the example. The hardware run
requires actual ray-query support. The [fork measurements](meshoptimizer.md)
include fresh CLI runs, peak memory and per-stage profiling. Studio frame
measurements remain separate work.

## Starting point

At `8f1c115`, the [CLI](../tools/model_bake/src/main.rs) and
[Studio](../tools/model_bake/src/studio/document.rs) shared `bake_model`.
It uploaded the source, built [meshlets and voxels](../crates/lodlets_wgpu/src/gpu/combined.rs)
and read them back for saving. The [CPU library](rust.md) already imported,
planned, converted materials, baked voxels with rays and read and wrote models.
At that revision it lacked a CPU meshlet builder and a complete model bake.

An exploratory run on the M1 Max gave these warm medians in milliseconds.
Each figure used three runs after a warmup. The triangle counts are before
instancing.

| Model | Triangles | C++ meshoptimizer, one thread | C++, parallel across surfaces | Current GPU bake |
| --- | ---: | ---: | ---: | ---: |
| Pawn | 49,440 | 99 | 102 | 630 |
| Scots pine | 107,755 | 337 | 297 | 1,190 |
| Linden | 2,637,007 | 4,049 | 3,609 | 2,650 |

These numbers motivate the experiment. The temporary C++ program timed LOD
construction, bounds and encoding. The GPU timer also covered upload, vertex
joining, textures and readback. Neither included voxels, growth or saving.
The first GPU pawn bake took 4.69 s even after device creation. The [new measurements](cpu-baker-results.md) use matching work.

## 1. Establish the baseline

- [ ] Add a repeatable release benchmark under `tools/quality/`. The existing
  [baker script](../tools/quality/baker.py) targets the voxel CLI. Cover the
  combined model path too. Record the revision, lockfile, hardware, driver,
  thread count, input identity, exact recipe and seed. Save raw runs, images
  and output files under `bakes/cpu-baker/`.
- [ ] Run three separate workloads. Use meshlets alone to compare the crates,
  voxels alone to compare geometry with the CPU ray reference and GPU ray baker,
  and combined models for the user-visible result. Include GPU ray queries
  on and off where supported. Force fresh bakes and verify every result.
- [ ] Measure cold process start through file close, warm loaded source to
  `ModelFile`, save time, batch throughput and Studio's request to first
  visible preview. Record peak RAM, GPU memory, file size and Studio frame
  times. Separate import, vertex joining, hierarchy building, growth, voxel
  preparation, candidate search, clipping, shading, packing, compression,
  transfers and waits. Time completed GPU work.
- [ ] Alternate run order. Start with one warmup and seven paired warm runs.
  Report medians, spread and paired differences per model. Repeat close
  results. Keep startup and device reuse visible separately.

| Fixture | What to exercise |
| --- | --- |
| [Pawn](../assets/test/README.md), sample bush and rock | Small surfaces, textures, repeated edits, startup |
| Rotated and translated cubes, sphere, trunk, thin branches | Holes, boundary ownership, silhouette thickness |
| Maple card, fir branch, crossed and stacked cards | Alpha rejection, hidden colour, normals and directional transmission |
| [Scots pine and linden](test-assets.md) | Repeated meshes versus one large surface, canopy alone and with wood |
| Synthetic seams, mirrored copies and hundreds of overlapping faces | Locks, winding, density, memory bounds and repeatability |

Use explicit recipes. Defaults bake only triangles. For trees start with
5, 10 and 20 cm voxels, then try 2.5 cm. Include split parts, merged and
shared fields, compact storage and the [foliage preset](models.md#part-presets).
Force the rock and trunk through the voxel path for the hole tests.

## 2. Benchmark both meshlet builders

- [ ] Pin both candidates in the benchmark. Enable the Rust port's
  `clusterlod` and `parallel` features. Check the published APIs and upstream
  revisions before assuming equivalent defaults. Include a headless Linux
  build and document compiler and runtime dependencies for each candidate.

| Candidate | Calls to exercise | Parallel work |
| --- | --- | --- |
| [`meshopt` 0.7.0](https://docs.rs/meshopt/latest/meshopt/clusterlod/index.html), C++ bindings | `clod_build`, `clod_local_indices`, [`encode_meshlet`](https://docs.rs/meshopt/latest/meshopt/encoding/index.html) | One thread, then independent surfaces on Rayon |
| [`meshoptimizer-rs` 0.2.20](https://docs.rs/meshoptimizer-rs/latest/meshoptimizer_rs/clusterlod/index.html), Rust port | `build`, `local_indices`, [meshlet codec](https://docs.rs/meshoptimizer-rs/latest/meshoptimizer_rs/codec/index.html) | Same two runs, then `build_parallel` within a large surface |

- [x] Give both crates the same indexed surfaces. Match the GPU importer's
  [corner comparison](../crates/lodlets_wgpu/shaders/gather.wesl), including
  unused attributes, signed zero and vertex colours. Lock positions shared
  across [neighbouring surfaces](../crates/lodlets/src/layout.rs). Build
  once per `ModelLayout::lods` entry. Preserve normal, UV and colour weights.
- [x] Match the current 128 vertices, 128 triangles and 16 meshlets per group,
  half-size simplification target and permissive retry. Exercise nondefault
  limits too. Guard unsupported values before calling native code. Use the
  same worker budget and avoid nested thread pools.
- [ ] Time the builder alone and the complete conversion to drawable meshlets.
  Map each emitted group and its `refined` link to `group` and `source`.
  Calculate boxes, spheres, cones, areas and conservative errors. Check that
  every finer group precedes its replacements. Validate hierarchy and list
  ranges, then actually decode the streams on CPU and GPU.
- [ ] Test `grow_to: 0` first. Then carry original area through each replacement
  so [`keep_area`](../crates/lodlets/src/selection/meshlets.rs) can limit LOD
  selection. For foliage, test `keep_area: 0.8` and `grow_to: 0.9`. Growing
  surviving pieces must handle closed needles, respect locks, retain source
  attributes and increase error by the movement. Pecania already computes
  [growth in Rust](https://github.com/phayes/pecania/blob/ba415a34b1bfed0e78be34a6948998702c39fcb2/src/workgroup/gpu/grow.rs).
  Its helpers are private. If the high-level callback cannot change the
  simplified geometry before regrouping, use the crates' lower-level
  partition, simplify and recluster calls for this case. Measure that path too.
- [ ] Choose the simplest builder that meets the quality checks and wins on
  representative complete bakes. Compare peak memory, build dependencies,
  meshlet counts, file size and triangles drawn at fixed error limits. Keep
  both in production only if distinct workloads justify the extra code.

## 3. Bake voxels directly from triangles

Keep the [current CPU ray baker](../crates/lodlets/src/voxels/bake/cpu.rs)
as a comparison in tests. The new path must finish every supported case
without tracing rays, including dense foliage and alpha cutouts.

- [x] Check the single-threaded CPU implementation. On a tiny scene
  compare rasterisation through the two trees with an exhaustive triangle loop. Reuse the aligned grids and process the original
  geometry at every level.
- [x] Query the [placement and mesh trees](../crates/lodlets/src/voxels/bake/accel.rs)
  with conservative boxes. Transform candidates with the original placement
  matrix. Keep the pine's 2,499 shoots instanced. Stream crowded cells in
  bounded chunks with no 32-triangle cutoff or fallback to rays.
- [x] Clip each triangle against the six voxel planes in cell-local coordinates.
  Evaluate barycentrics on the original projected triangle in model space. Give a face exactly on a
  grid plane one owner. Test zero-area contacts, thin slivers, shared edges,
  nearly flat transforms and mirrored placements.
- [x] Project the clipped polygon onto the three coordinate planes. Rasterise
  coverage with edge tests. Store the winning fragment per sample. Union
  coverage so overlap counts once. Handle the full 1–32 sample setting,
  odd counts, seeded sample positions and the existing split between forward
  and reverse views.
- [x] Use visible samples for colour and the SGGX normal moments.
  Test differently coloured overlapping surfaces. For visibility,
  interpolate projected depth and keep the nearest accepted fragment per
  sample, breaking ties by placement and face. Reject back faces and failed
  alpha tests before updating coverage or depth. Consider an area-only shortcut during profiling.
- [x] Reuse [material conversion](../crates/lodlets/src/textures.rs) and
  preserve texture wrapping and filtering, normal maps, tangents, vertex
  colours and placement tints. Reuse uniform, directional and mixed extinction
  fitting, finite half-precision limits, seeded thinning and sparse packing.
- [ ] Test the current [`keep_filled` policy](../crates/lodlets/src/voxels/bake/keep.rs)
  first. For closed opaque shells, test keeping every positive-area crossing
  even when no sample lands on it. Use the clipped surface for its shading.
  Keep the shell hollow. Compare the resulting thickness against triangles.
  Apply this experiment per source within shared fields. Many pine needles
  are closed too, so topology alone cannot identify wood. Honour explicit
  `keep_filled: off` and preserve thinning for foliage. If a separate rule
  proves necessary, expose it in the recipe and Studio together.

## 4. Finish the CPU baker and server CLI

- [x] In `lodlets`, join `SourceModel`, `ModelPlan`, `ModelLayout`, the chosen
  meshlet builder and `Part::source` into one operation returning a validated
  [`ModelFile`](../crates/lodlets/src/file.rs). Preserve ordered recipes,
  placement sharing, used textures, compact levels and per-part settings.
  The library API takes no device or queue.
- [x] Make `--no-default-features` build a CPU-only batch tool. Keep GPU
  baking an optional [CLI feature](../tools/model_bake/Cargo.toml). Keep Nibe and the GPU
  implementation in `lodlets_wgpu`. Check the server dependency tree for
  accidental GPU or windowing dependencies.
- [x] In a build with GPU support, provide an explicit CPU choice that skips
  adapter discovery entirely. Automatic acceleration must work on a machine
  with no adapter. Keep `--no-ray-tracing` distinct, since it still runs
  compute shaders in the existing GPU baker.
- [ ] Use the same CPU operation in Studio on a worker. Upload the result
  for preview and export that same result. Exercise edits during a bake,
  `keep_uvs` reimport, stale previews and error recovery.
- [ ] Record a complete CPU baseline before tuning. Include a save, a fresh
  full read, a streamed read, a preview and a rendered comparison. Retain
  this implementation as the reference for subsequent optimisations.

Run these checks in a clean headless Linux CI job after the feature split.

```sh
cargo build --release --locked -p lodlets_cli --no-default-features
cargo tree --locked -p lodlets_cli --no-default-features -e normal,build
cargo test --release --locked -p lodlets_cli --no-default-features
```

The integration test should invoke the built CLI on generated glTF models
with meshlets alone, voxels alone and both together. Include foliage growth,
cutouts and a compact shared field. Read, decode and validate the files on
the server, then load those outputs in a separate GPU test. Run this job
for every acceleration or format change.

## 5. Check correctness and image quality

**Judge the bake by how it looks at the distances where it will be drawn.**
Accept changes to geometry, coverage and light transmission when the model
still looks right. For example, a denser canopy can be closer to the original
tree even if it lets through less light than today's bake.

- [ ] Render the original triangles, today's bake and the candidate side by
  side with the same camera, lighting and resolution. Use the original as
  the visual reference. Review at normal display size, then move the camera
  through each LOD transition to catch popping, flicker and changes in shadow.
- [ ] Check that foliage keeps its characteristic density, gaps, colour and
  branch structure. Look for crowns turning into solid blobs or thinning
  out abruptly. Check rocks and trunks from several angles for visible
  holes, swollen outlines or lost features.
- [ ] Record light transmission, silhouette overlap and projected area to
  find views worth inspecting. Keep the 12 rock views for repeatability.
  These measurements have no pass/fail cutoffs. Save representative images
  and explain any visible trade-offs. Prefer the faster bake when both
  look good.

Keep automated correctness checks for both crates, the integrated baker
and each speedup.

| Check | Passing result |
| --- | --- |
| Meshlets | Finest level preserves all triangles, winding and attributes. No cracks or double draws at group boundaries. Sweep error thresholds and verify area limits, grown vertices and culling bounds. |
| Files and repeatability | Same CPU implementation, inputs and seed reproduce the result across runs and worker counts. Check decoded geometry and images across different builders. Reject corrupt data. |
| Rendering | Full and streamed models draw correctly in wgpu and Bevy. Record Metal, Vulkan and Direct3D 12 results separately, marking unavailable hardware as untested. |

Extend the [CPU tests](../crates/lodlets/tests/contract.rs),
[combined GPU tests](../crates/lodlets_wgpu/tests/combined/mod.rs) and
[streaming tests](../crates/lodlets_wgpu/tests/streaming.rs). Keep small
generated fixtures runnable without local assets. Save per-view masks and
differences so a good average cannot hide a broken view.

## 6. Optimise the measured costs, including the file format

- [ ] Profile the complete CPU bake. Change one expensive step at a time.
  Compare per-cell box queries with binning triangles into small voxel
  blocks. Reuse transformed vertices, material conversions, trees and worker
  scratch space. Test incremental edge evaluation, mask population counts
  and specialised opaque paths. Parallelise independent blocks with bounded
  memory and stable output order. Measure dense cells separately.
- [ ] Measure preview and export independently. The [writer](../crates/lodlets/src/file/container.rs)
  originally tried Zstandard level 9 on eligible sections. Compare lower levels, parallel
  section compression and skipping already compressed streams. Measure
  save time, peak memory, file size, load time and time to first draw.
- [ ] **Change the layout where it pays.** If converting the builder's
  hierarchy or repacking lists is expensive, try storing its natural group
  order or directly writable meshlet blocks. Compare one change at a time
  with the existing format. Keep changes that measurably shorten complete
  bakes. Report trade-offs in size, selection, decoding and range reads.
  The server must be able to write and validate the new layout unaided.
- [ ] An incompatible change can require a rebake. Distinguish the new
  layout by its file signature, update writers, readers, fixtures and upload
  together, and give old files a clear rebake message. Skip a legacy reader
  unless it has practical value. Independently update bake fingerprints for
  changed algorithms so CLI, Studio and Ridge invalidate stale results even
  when the layout stays the same.

## 7. Try Nibe only if profiling supports it

- [ ] Pick a measured bottleneck with enough work per batch. Candidates
  include sorting triangle-to-block pairs with [Nibe's radix sort](../crates/lodlets_wgpu/shaders/voxels/sort.wesl),
  compacting active cells or using [bounding volume hierarchies](../crates/lodlets_wgpu/shaders/voxels/tree.wesl)
  for overlap queries. The [previous tree experiment](baker-performance.md#experiment-pecanias-box-trees)
  sped up queries and slowed the whole bake. Check the new cost breakdown first.
- [ ] Benchmark against the optimised CPU implementation. Include device
  setup, compilation, uploads, buffer allocation, synchronisation, readback
  and CPU finishing work. Test a cold CLI, a warm batch and Studio while
  rendering. Record where the benefit starts by workload and device.
- [ ] Keep an optional GPU step only where the whole bake wins beyond run
  variation, quality holds, memory fits and frame stalls remain acceptable.
  In automatic mode, skip unavailable devices. Test device loss and buffer
  limits mid-bake. Discard incomplete output, rerun affected work on the CPU
  and check it against a fresh CPU bake before accepting the fallback.
  If nothing qualifies, ship the CPU path alone for these jobs.

## 8. Decide the defaults and record the results

- [ ] Repeat the original matrix against the current GPU baker. Report
  wins and regressions, including the largest linden surface. Aim for faster
  median warm bakes, lower cold CLI latency and smoother Studio previews.
  Choose desktop defaults from those results. Servers can always run the
  complete CPU baker independently.
- [ ] Run release tests with and without CPU parallelism, the native GPU
  suites on available adapters, and CLI and Studio smoke tests. Update
  [Rust](rust.md), [model baking](models.md) and [performance](baker-performance.md)
  guides with commands, measured results, any rebake instructions and
  remaining limitations. Record the chosen crate, discarded experiments
  and evidence for any GPU threshold.
