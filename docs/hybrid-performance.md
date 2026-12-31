# Overlapping triangle and voxel baking

`lodlets bake --backend hybrid` submits meshlet construction to the caller's
Rayon pool. On the calling thread it prepares, uploads and reads back each
voxel field, one at a time. Both jobs finish before texture compression and
file assembly. `hybrid-sequential` finishes the meshlets first. CPU-only
baking does the same and requires no graphics device.

These timings cover `issue-31-overlap`. The [meshoptimizer fork](meshoptimizer.md)
later changed the CPU builder and added `hybrid-spatial`. Use the newer
measurements when estimating current bake time.

## Preliminary comparison

31 December 2026, M1 Max, eight Rayon workers, release build, Metal ray
queries. A background renderer occupied a core and GPU activity fluctuated
between 7% and 27% outside the runs. Use these observations for planning.
Repeat on an idle machine before setting a performance target.

The [comparison tool](../tools/quality/compare_bakers.rs) reused the loaded
source, plan and open device. Each backend warmed up once, then ran six
times in alternating order. Times in ms include CPU work, transfers, GPU
work and readback. The last two columns include saving the complete file.
Every saved result matched the corresponding sequential file byte for byte
at the end of the comparison.

| Model | Sequential median (range) | Overlap median (range) | Sequential with save | Overlap with save |
| --- | ---: | ---: | ---: | ---: |
| Bush | 42.5 (42.1–43.0) | 35.1 (34.5–35.9) | 44.5 | 37.1 |
| Pawn | 965.6 (952–1,003) | 917.2 (908–1,034) | 991.2 | 946.6 |
| Pine | 564.6 (551–574) | 445.3 (443–454) | 580.6 | 461.6 |
| Linden | 2,045 (2,030–2,057) | 1,840 (1,821–1,858) | 2,215 | 2,015 |

The trees use [the combined recipe](../tools/quality/recipes/combined.yml).
The bush uses the Bevy model example's sample and recipe. For
`assets/test/pawn.glb` use [the pawn recipe](../tools/quality/recipes/pawn.yml).
The pawn ranges overlap, so that result is inconclusive.

### Starting from the command line

Separate processes include startup, source import, device and pipeline
creation and saving. Each used a fresh output path. After one warm-up
per backend, two runs in alternating order gave the following ranges with
`/usr/bin/time -l`. CPU seconds sum all threads. RSS is the process high
water mark, which can exclude GPU allocations.

| Model | Schedule | Wall seconds | CPU seconds | Peak RSS (MB) |
| --- | --- | ---: | ---: | ---: |
| Bush | Sequential | 4.26–4.28 | 4.22–4.24 | 131–133 |
| Bush | Overlap | 4.25–4.25 | 4.21–4.21 | 132–133 |
| Pine | Sequential | 4.77–4.78 | 4.71–4.73 | 220–221 |
| Pine | Overlap | 4.69–4.70 | 4.74–4.75 | 222–228 |
| Linden | Sequential | 6.47–6.49 | 9.81–9.84 | 1,025–1,066 |
| Linden | Overlap | 6.26–6.31 | 9.87–9.87 | 1,042–1,044 |

Linden saved about 0.2 s per launch in this sample. With only two runs
under background load, the smaller wall-time and memory differences are
inconclusive. A device shared across many models amortizes startup.

### Repeat the comparison

Use a fresh output directory for every invocation. Substitute the linden
`TICO5.glb` for the pine to exercise a large individual surface.

```sh
cargo build --release --locked -p lodlets_cli --no-default-features \
  --features gpu,native-meshopt --example compare_bakers --bin lodlets
RAYON_NUM_THREADS=8 gtimeout 300 target/release/examples/compare_bakers \
  assets/local/rami/PISY5.glb --config tools/quality/recipes/combined.yml \
  --gpu hardware --only hybrid,hybrid-sequential --runs 6 --output bakes/pair
cmp bakes/pair/hybrid.lodlets bakes/pair/hybrid-sequential.lodlets
```
