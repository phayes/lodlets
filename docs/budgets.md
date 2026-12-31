# Fitting a scene into a frame

[Set a budget in Bevy or Studio](models.md#let-the-renderer-adjust-quality)
or [use the wgpu API](renderer.md#optional-frame-budgets). Both controls
start off. The quality preset is the ceiling and the minimum defaults to
`LOW`. A time limit can be useful even when it cannot be met in every view.

## Which scenes benefit?

Preliminary development captures on 31 December 2026, Apple M1 Max,
Metal, 1920 × 1080, release build, `MAX`, one camera voxel pass. Another
renderer was busy. These are examples of how the settings behave. Repeat
in a quiet window before deciding on defaults or judging small differences.

Whole GPU frame in milliseconds, median / p95 for 16 grove or 32 Ridge
frames. These scenes only budget model draws and shadows. Enabling
[voxel lighting](voxel-shadows.md) adds its GPU intervals to participating views.

| Scene | Off | 16 ms | 10 ms | 6 ms |
| --- | ---: | ---: | ---: | ---: |
| Crowd of 4,096 trees | 13.2 / 14.1 | 12.8 / 13.4 | 11.1 / 12.3 | 11.0 / 12.0 |
| Landscape of 100,000 trees | 10.5 / 12.4 | 10.6 / 11.7 | 10.4 / 11.1 | 10.5 / 14.3 |
| Ridge pines | 26.6 / 27.2 | 14.5 / 15.4 | 14.2 / 15.0 | 14.0 / 15.0 |
| Ridge overlook | 28.9 / 30.4 | 20.3 / 21.5 | 20.0 / 20.9 | 20.3 / 21.7 |

At 16 ms both grove scenes stayed at maximum detail. The pines
reached step 22/32 and a last model sample of 12.5 ms. The overlook
hit the floor at 19.2 ms. On a 96-frame flight between them and back,
92 delayed model samples exceeded 17.6 ms. This is a demanding path even
at the floor. No list misses were reported. None of the views met 6 ms.

The controller takes a sample across model and shadow commands, including
all cameras. It uses viewport area and object count as a rough estimate
when the amount of work changes. Moving from a clearing into trees without
changing either still needs new measurements. It takes multiple observations
to react to a small miss and more to restore detail. Shadow detail moves in
four steps. A change in detail can require redrawing a cached map.

A lower limit asks for coarser voxels, particularly near the back of a
crowd. It can't shrink the number of screen pixels covered by overlapping
models. Rendering at reduced resolution would need to preserve deferred
depth and motion at full resolution. That remains untested. The floor
still draws the view and reports the miss. We haven't established the
settling and jump times on a quiet machine.

## Storage

MiB in the settled view. Each pair compares a 2 GiB target with a 192 MiB
target. The 1 GiB and 512 MiB cases kept the larger list sizes. At full
quality 512 MiB covered these scenes, including the 425 MiB high point
on the Ridge pair. Allow more for many different assets and cameras.

| Scene | Models | Lists | Payload | Shadows | Other | Peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Crowd | 0.2 | 4.5 | 3.1 | 0 | 2.5 | 17.4 |
| Forest | 0.2 | 20.0 | 7.8 | 10.1 | 46.1 | 76.5 |
| Pines | 66.3 | 325 → 49 | 217 → 206 | 8 | 8.7 → 8.9 | 408 → 132 |
| Overlook | 82.1 | 326 → 50 | 64 → 56 | 8 | 8.9 | 425 → 149 |

Here the best preset used no far mesh buffers in the settled views.
Pinned models accounted for 7.5 MiB in Ridge and 11 KiB in the other
two scenes. The pines went from 8 to 50 rounds. This saved substantial
space but missed the 2% time goal. The forest didn't halve its list space.
Keep enough room for full lists if speed matters.

A list's payload counts visible entries and indices across selection rounds
for the last camera. It excludes intermediate candidates. The same storage
can be used for many rounds, so payload can exceed capacity. With a small
allowance, shortening the lists increases the number of rounds. Index
storage can run out, in which case the renderer draws directly. A single
placement still has to fit. Occupied voxel boxes keep their full allocation.
The check example compares the rendered result even with a one-byte target.

The memory counter covers model buffers including streamed triangles,
textures and voxels, lists, cached shadow maps, far meshes and other
renderer tables. Peaks include loading. Driver storage and short-lived
scratch are outside this estimate. The target is shared by cameras and
replaces the separate streaming and far mesh allowances when set. The
original settings remain available with memory control off.

## Why skip ray reuse for now?

In the crowd, the same model, level and cell appeared at the same pixel
on 30.3% of hits while still, 10.5% walking and 0% turning. Even using the
new frame's motion vectors to find the old hit gave 30.3%, 29.2% and
25.5%. This counts hashed cell identities across 16 pairs at each pose.

A second probe discarded pixels before tracing, with shadows off and
still trees. Median additional GPU times over an empty scene were
8.06 and 8.27 ms for the normal renderer, 8.18 and 7.93 ms skipping
half the pixels, and 5.66 and 5.60 ms skipping nine in ten. The skipped
pixels were interleaved. Neighbouring shader lanes still had work to do.
Whole tiles might behave differently.

A repeated ID still needs fresh shading and a check for a newly visible
occluder. A retained random hit could hide a gap in foliage. Even the
optimistic match fraction falls short of the requested 40% saving if hits
have comparable cost. The example has probes only. The regular renderer
keeps tracing every pixel.

## Reproduce

Use [the test assets](test-assets.md) for the wooded Ridge scene and write
the following to `/tmp/crowd.yml`.

```yaml
voxlets: { finest: 0.1, levels: 3, samples_per_axis: 8, seed: 1 }
defaults: { lod: [voxlets], opaque: true }
```

```sh
cargo build --release --locked -p lodlets_cli --bin lodlets
cargo build --release --locked -p bevy_lodlets --example grove --example ridge
target/release/lodlets bake assets/local/rami/TICO5.glb --config /tmp/crowd.yml -o /tmp/crowd.lodlets
gtimeout 240 target/release/examples/grove /tmp/crowd.lodlets --count 4096 --pixels 88 --spacing 0.22 --passes 1 --pairs 16 --capture /tmp/crowd.png
gtimeout 240 target/release/examples/grove /tmp/crowd.lodlets --count 100000 --forest --passes 1 --pairs 16 --capture /tmp/forest.png
gtimeout 350 target/release/examples/ridge --wooded --paused --no-hud --size 1920x1080 --view pines,overlook --capture /tmp/ridge --flight 96
```

Repeat each view with `--target-ms 16`, `10` or `6`, or with
`--budget-mib 2048`, `1024`, `512` or `192`. Use different output folders.
The flight writes numbered frames and a CSV. The time in the model column
is the most recent available sample and can lag the whole-frame column.

For the crowd probe, omit `--capture` and add `--study 1`. To measure the
upper bound from skipping work, use `--still --no-shadows`, then repeat
with `--study 5` and `--study 9`. These two switches deliberately leave
holes in the image. Use them only for timing.
