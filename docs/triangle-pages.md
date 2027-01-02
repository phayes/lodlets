# Triangle streaming on Wooded Ridge

On the M1 Max, [streaming](models.md#limit-streaming-memory) cut live triangle
data from 116.90 MB to **38.60 MB at Overlook** and **49.51 MB at Pines**.
Those are savings of 67% and 58%. Both fall short of the proposed 70%.
The three files together grew from 72.60 to 89.85 MB. MB here means a million
bytes. Page sizes and memory settings in the API use powers of two.

## What lives in memory

`ModelFile::open` keeps the hierarchy, bounds, page directory and coarse
fallbacks in memory. The GPU picks groups for each copy and writes the
largest projected error per page. Pending or damaged groups draw their
coarser replacements. Each group fits entirely in one page, even when the
group alone exceeds the target. Copies share residency. One tree and 4,000
copies with the same demand used identical bytes in the Metal test.

The baker groups consecutive whole groups at one level. It stores a vertex
once when a coarser page that must already be present has it. Border copies
use the exact same packed values. On Ridge, 3,059,169 references reuse rows
in coarser pages. Only **one extra 16-byte row** remained across all three
models. Most extra file space pays for lookups, including original indices
for lossless reconstruction, and compression restarting at each page.
Every page is a separate checked range. The startup ranges together take
7.78 MB. The three coarse payloads together take 1.04 MB on the GPU.

Unlike a model that lives entirely in voxels, a mixed model always retains
its coarsest triangles. This covers triangle-only parts, forced mesh views
and fast camera jumps. Models whose geometry fits one page load it inline.
In-memory bakes and complete file reads also keep their triangle buffers.
A streamed model uses one buffer plus a block directory. Moving
pages updates meshlet offsets and the directory without rounding positions
again. A new page uses the smallest free gap that fits. One that comes back
[can get its old place again](#how-pages-move). The per-model buffer
must fit one storage binding. If the entire model exceeds the binding limit,
the streamer normally leaves one eighth of the available space for turnover.
Such a model cannot reach full residency on that device. See
[how pages move](#how-pages-move) for what happens when no gap fits.
The triangle numbers count resident data, selection tables and page feedback.
They exclude spare capacity, temporary uploads, draw lists, shadows,
textures and voxels. Draw lists alone reached 342 MB at Pines.

The [loader](renderer.md#load-a-model) shares one budget. Explicit requests
to keep models loaded come first. Coarser voxel and texture steps, camera
pages, final voxel and texture detail, shadow pages and speculative loads
follow. Parents inherit priority and load before children become visible.
A camera approaching a group can ask for its pages 25% early. Unwanted
geometry expires after 24 reports, sooner under pressure. Stored shadows
keep their requests by view ID. Once selection reports which models needed
pages in a layer, unrelated updates stop invalidating that layer. Refreshes
use the existing staggered redraws.
The feedback mask groups shadow views from the 64th onward, so scenes with many lights may retain extra pages.

## How pages move

A page that arrives can need more room than any gap offers. Making room is
spread over several frames. All models together move at most `upload_bytes`
per frame, in addition to the same amount of uploads. The default is 16 MiB.
A single page larger than the limit still moves in one frame. Everything that
is loaded stays drawable. New pages that don't fit yet wait in memory, and
their coarser replacements stay visible. Setting `upload_bytes` to zero stops
moves as well as uploads. Models take turns, so one that keeps moving pages
can't hold up the others. Waiting pages don't use up
`LodStreaming::jobs`, so other models can go on reading.

A page that was dropped and comes back gets its old place again if that is
still free. Pages can then leave and return in any order without moves. Once
pages have moved within a buffer, its old places are forgotten, and pages that
come back use the smallest gap that fits.

- **Growing:** Once the wanted pages would fill more than seven eighths of the
  buffer, a new one is filled in the background. It has 50% to spare, up to
  16 MiB, or 25% if that is more. It is never larger than the whole model. Pages
  keep their offsets, so the switch only changes bindings. This starts when a
  view asks for the pages, often before they arrive. If the larger buffer
  doesn't fit the memory budget, it starts only once the wanted pages would
  overflow the current one. Filling pauses when the pages are no longer
  wanted, and the new buffer is dropped after eight such updates.
- **Packing:** A buffer at the binding limit can't grow, and a large page can
  also miss every gap in a smaller one. Then the fewest possible bytes move
  within the buffer to join neighbouring gaps. Later pages wait their turn, so
  a large page isn't passed over.
- **Shrinking:** A buffer shrinks after 120 updates in a row in which a new one,
  with its spare room, would be at most five eighths as large. If the wanted
  pages no longer fit the smaller buffer comfortably, the shrink stops at once
  and the count starts again.

Both buffers exist while one grows or shrinks. Across all models, only one
large replacement exists at a time. Several can overlap if they add up to at
most 8 MiB and fit the memory budget. The others wait in turn. A page that
arrives in the part that was already copied is copied again, within the same
limit. Packing uses one small temporary buffer for all models.
`resident_bytes` counts the temporary memory until the GPU is done with
it, so the figure can exceed the budget until the move finishes. New loads wait during that
time instead of dropping other detail. The spare room in the current buffer
isn't counted. `LodModelStats::streaming` lists the most that existed during
each update in `triangle_buffer_bytes`, together with totals of moved bytes and how often
buffers grew, shrank or packed.

Some work still depends on the size of the model. Each frame with arrivals or
evictions goes once through the model's list of pages and meshlets on the CPU.
Switching buffers creates new bindings for every mesh of the model.

### Moves in Ridge

These counts are from one run of each [camera path](#replay-a-camera-path) at
1920 × 1080, with files in memory, on the M1 Max. MB means a million bytes.
"Before" copied all loaded pages at once. Both versions loaded the same pages
within 1.5%. After a jump, all wanted pages were there in 15 to 24 frames
before, and in 14 to 20 after.

| Path | Frames with moves | Most moved in a frame, MB | Moved in total, MB | Grown / shrunk / packed | Peak page buffers, MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Jumps | 64 → 2 | 38.8 → 10.4 | 681 → 11 | 64 / 15 / 0 → 2 / 0 / 0 | 93.3 → 83.8 |
| Turns | 36 → 0 | 24.8 → 0 | 268 → 0 | 26 / 10 / 0 → 0 / 0 / 0 | 85.3 → 73.7 |
| Flight | 34 → 19 | 41.7 → 16.8 | 407 → 111 | 22 / 12 / 2 → 8 / 3 / 1 | 112.4 → 125.0 |
| Jumps, 192 MiB budget | 64 → 2 | 24.0 → 10.4 | 658 → 11 | 62 / 15 / 0 → 2 / 0 / 0 | 84.4 → 83.8 |

The first three paths ran one after another, so turns and the flight start with
the buffers that the path before them left. That is why the turns move nothing.
The 192 MiB run can't be repeated now, because LODlets raises smaller budgets to
[256 MiB](budgets.md#minimum-memory-budget).

Large buffers can cost more memory than before while they are replaced, because
both exist for several frames instead of one. In the flight, all memory for
models peaked at 172 MB instead of 130 MB. Jumps reach their peak in the first
frames, when the buffers first grow, and then stay at 73.7 MB.

**No frame times have been measured for this change yet.**

## Choices and caveats

| Target | Ridge pages | Files, MB | Overlook, MB | Pines, MB |
| ---: | ---: | ---: | ---: | ---: |
| 64 KiB | 3,640 | 90.40 | 36.59 | 47.78 |
| 128 KiB | 2,917 | 89.85 | 38.60 | 49.51 |
| 256 KiB | 2,526 | 88.31 | 39.73 | 51.97 |
| All pages, 128 KiB | 2,917 | 89.85 | 116.95 | 116.95 |

128 KiB remains the compromise. The smaller pages saved another 1.7–2.0 MB
but added 723 ranges. A rock with 71 KB of geometry fits inline at 128 KiB.
At 64 KiB it took six pages and the file grew from 38 to 49 KB. The sword
grew from 1.29 to 1.47 MB and the pawn from 10.49 to 10.68 MB at 128 KiB.
`Auto` uses spare room for full models up to 4 MiB, once per model. This
avoids late detail on small props. The threshold is a starting point. Try
`Stream` for a large catalogue of small, rarely visible models and `Keep`
for a hero prop. Use `load_all` before capturing when everything fits.

### Image checks

The reference uses full file reads of the same data, which round-trip
exactly in the page-size sweep. At 1920 × 1080 and maximum quality both
views drew exactly the same camera triangle counts in every configuration
(7,540,205 and 20,593,242). Resetting TAA at a fixed absolute frame also
synchronizes the longer temporal handoff pattern. Across the three page
sizes and all-pages mode, at most eight pixels per view changed by more
than 8/255 in any channel. Mean absolute RGB error was at most 0.0005 on
a 0–255 scale. Images were visually indistinguishable but not bit-identical.
The small Metal test comparing a mixed tree at three distances matched
both colour and normals exactly, including after holding back all reads.

### Preliminary timings under load

The machine never reached the quiet conditions in #39. Another renderer
used about one CPU core, background GPU activity was 9–19%, and backup
software was active during earlier runs. These are single-run diagnostics
for finding regressions. They cannot establish a speedup. These runs precede
two review fixes that reuse free gaps and skip unrelated shadow updates, and
the limit on [moving pages](#how-pages-move). The table gives
whole-frame GPU median / p95 / maximum in ms over 32 settled frames.

| Configuration | Overlook | Pines | Settling after jump to Pines | Slowest GPU frame during jump |
| --- | ---: | ---: | ---: | ---: |
| Before pages, `6148b4d` | 30.12 / 31.01 / 31.04 | 29.17 / 30.19 / 30.35 | 0.77 s | 56.63 ms |
| Complete file read | 29.93 / 31.07 / 31.93 | 29.53 / 39.01 / 43.27 | 1.02 s | 57.43 ms |
| 128 KiB, all loaded | 30.18 / 32.05 / 36.13 | 29.59 / 31.10 / 31.62 | 0.67 s | 59.04 ms |
| 128 KiB, streaming | 30.56 / 32.41 / 33.07 | 28.57 / 37.55 / 42.25 | 2.00 s | 51.18 ms |

Settling includes waiting for the queue to drain, at least 12 quiet frames
and alignment to the next eight-frame jitter cycle. The later absolute
frame alignment is excluded. During the jump, the slowest CPU update
was 22.21 ms streaming versus 14.09 ms reading everything first. Page
publication, growing buffers and refreshing shadows can add work. Neither
the 2 ms spike target nor a 5% selection-only limit is established.
The Metal run reported whole-frame timings only.

Opening the three models took 0.25 s before pages, 0.16 s streaming and
0.54 s reading the new files in full. The first view settled in 4.22 s
streaming and 7.97 s loading all pages. Peak process RSS during the new
capture was 612 MB streaming, 616 MB loading all pages and 809 MB reading
the whole file. These are process figures on unified memory, including the
engine. The earlier capture lacks RSS data. Baking all three took 51.38 s
before and 53.38 s after with peak process RSS of 1,124 and 1,082 MB.
The sword and pawn still baked in 0.14 and 0.88 s. Their settled median GPU
frames rose from 2.47 to 2.89 ms and 2.56 to 2.71 ms in the single-model
runs. The cause and repeatability need a quiet window.

No 50-million-triangle scan was available. This does not verify that
workload under 512 MiB, first visible frame latency, cold HTTP latency,
other GPU families or long flights. The GPU retains per-meshlet bounds
and selection metadata even when most data is unloaded.

## Reproduce

Use the [test assets](test-assets.md). Build first. Use the same page
files for the default stream, `--load-all` and `--resident` comparisons.
The last option reads the full file before rendering. Use a fresh folder for
each capture and raise `--sample-at` identically if a scene needs more frames.

```sh
cargo build --release --locked -p bevy_lodlets --example ridge
cargo build --release --locked -p lodlets --features parallel --example pages
gtimeout 300 target/release/examples/ridge --bake-only
target/release/examples/pages bakes/ridge/*.lodlets
gtimeout 240 target/release/examples/ridge --wooded --paused --no-hud \
    --size 1920x1080 --quality max --view overlook,pines --sample-at 240 \
    --capture /tmp/ridge-stream
```

Set `LODLETS_PAGE_TRIALS` to an empty directory when running `pages` to
save all three sets of repacked files. Place a set in `bakes/ridge` under
a separate `--root` with the same tree assets.

### Replay a camera path

`--replay` moves the camera along fixed paths after the last view. Each path has
480 frames. `flight` goes from Overlook to Pines and back, `turns` makes quick
half turns in the pines, and `jumps` alternates between the two views every 48
frames. Every path writes a file such as `replay-flight.csv` with one line per
frame: CPU and GPU time,
bytes loaded and moved, why buffers changed, memory and missing pages. Add
`--in-memory` to leave out the time for reading the disk.

More columns tell which step took the time. `cpu load: hand over arrivals`
prepares new data, `cpu load: copy pages` records and submits all copies, and
`cpu load: publish pages` tells the shaders where the pages are.
`cpu prepare: stored shadows` works out which shadows to draw again. Columns
that start with `gpu` only exist on devices that can put timestamps between
copies. Apple GPUs can't. There, `gpu_ms` covers the frame from its first pass
to post-processing and leaves out the copies, which come earlier.

```sh
gtimeout 200 target/release/examples/ridge --wooded --paused --no-hud \
    --size 1920x1080 --view overlook --in-memory \
    --replay jumps,turns,flight --capture /tmp/ridge-replay
```

### Cost of one small arrival

Each arrival goes once through all pages and meshlets of its model on the CPU,
however small the page is. This prints the time of such an update for a small
model and for a large one. It also prints the time without any changes:

```sh
LODLETS_PAGE_MODEL=$PWD/bakes/ridge/scenery.lodlets \
    gtimeout 300 cargo test --release --locked -p lodlets_wgpu --lib -- \
    --ignored --nocapture report_the_cost_of_one_small_arrival
```
