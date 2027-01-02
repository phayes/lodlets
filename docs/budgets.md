# Fitting a scene into a frame

[Set a budget in Bevy or Studio](models.md#let-the-renderer-adjust-quality)
or [use the wgpu API](renderer.md#optional-frame-budgets). Both controls
start off. The quality preset is the ceiling and the minimum defaults to
`LOW`. A time limit can be useful even when it cannot be met in every view.

In the Ridge viewer, open **Quality** with **H** if hidden. Drag a number or
click it, type a value and press **Enter**. **GPU time, ms** updates while
dragging. **Memory, MiB** accepts values from 256 MiB, [the minimum](#minimum-memory-budget),
and applies when you release the mouse or finish typing.
Changing a number turns that budget on. Each **On/Off** button keeps the last
value. Without command-line limits the fields start at 16 ms and 512 MiB,
both off. **Streaming, MiB** only appears when the shared memory budget is off.
The readout shows the measured GPU work and quality step when timing is active,
and the estimated working set in MiB. **Lighting** is the part for
[sky occlusion and voxel shadows](#lighting). **Room for detail** is the most that
streamed models can use. If the working set can't fit, **over budget** says by how much.
**Selection rounds** go up when a small memory budget shortens the draw lists. Many
rounds make a frame slower.

## How does detail recover?

**Max** sets the best allowed quality. In the readout, **step 0/32** uses
your selected quality and **32/32** uses the configured minimum. The GPU
time controller restores detail when it has room, even while flying. At
the target it holds the current quality. When the GPU repeatedly goes
over, it reduces detail. The memory budget stays the same throughout.

With a 16 ms target, a steady 14 ms lets the controller try one finer step
after four measurements at the current step. It tries two steps below
12.8 ms and four below 8 ms. Near the target it leaves a 2% margin for
noise. It checks both the latest and smoothed costs. Delayed measurements
from other steps don't move the current one. A brief overrun after adding
detail can come from redrawing cached shadows. The controller lets small
overruns settle for a few measurements and reacts faster to a large miss.
If a finer step repeatedly goes over budget, the controller waits longer
between attempts to avoid repeated visible changes. A substantial drop in
measured cost at the same level lets it try again sooner.

To check what limits detail, pause with **Space** and switch **GPU time**
off to see the preset. Leave memory unchanged for the comparison. Give
streaming time to catch up. If **parts coarser than wanted** stays above
zero, try increasing **Memory** or, when that budget is off, **Streaming**.
Even at Max, distant objects can use voxels or far meshes.

## Sharpen

Enable **GPU time** and check **Sharpen** in Ridge, or use **Limit GPU time**
and **Sharpen** in Studio. Sharpen is off by default. Use it if you are
willing to trade some frame rate for extra detail when the view moves
slowly. The readout shows the active target, including the extra time.
Normal recovery works with Sharpen on or off.

* **Extra GPU** limits the additional time to a percentage of the ordinary
  target. At 25%, 16 ms can rise to 20 ms. The default is 100%, up to 32 ms
  in this example. The selected preset and memory budget still apply.
* **Delay** defaults to 500 ms of low screen motion in every participating
  camera. The extra allowance fades smoothly from full at 6 pixels per
  second or slower to zero at 96 pixels per second. Fast motion, a change
  of cameras or a viewport resize ends the allowance and restarts the delay.
  Small motions are averaged over 100 ms. After fast motion the estimate
  must fall below 84 pixels per second to start recovering extra time.
  Frequent changes of rendering resolution can keep restarting the delay.
* **Target ramp** defaults to 1000 ms. Enter a longer time to make the extra
  detail appear gradually during gameplay. The ramp slows near the active
  target and holds when there is no room. It can make up for up to 100 ms
  of delayed GPU measurements. Time spent over budget or in a pause longer
  than 250 ms adds no progress. Zero removes the rate limit. Detail can
  return sooner when it fits the ordinary target. When motion resumes,
  the renderer keeps improvements measured to fit that target. An instant
  ramp can skip intermediate settings, leaving less detail confirmed to fit.
  Baked levels and shadows can still change in steps.

The renderer estimates the fastest camera motion by reprojecting the
centre and four off-centre points at a representative scene depth. It
samples up to 128 object origins per moving view. Translation, rotation
and zoom count. Wind, moving lights, shadow cameras and temporal jitter
do not. This is one estimate per view. Individual objects still use the
same quality policy.

Try a five-second target ramp. Pan slowly, then quickly, watching the GPU
target and quality step. The same flags work in Grove.

```sh
cargo run --release --locked -p bevy_lodlets --example ridge -- --wooded --view overlook --target-ms 16 --budget-mib 512 --sharpen --sharpen-extra-percent 25 --sharpen-delay-ms 500 --sharpen-ramp-ms 5000
```

### Compare controller changes

The [comparison harness](../tools/quality/compare_sharpen.py) runs on
the CPU with Python 3, Git and Rust. Use trusted local revisions that
include Sharpen. To replay the controller simplification, run

```sh
python3 tools/quality/compare_sharpen.py 09f79e8 e466eb7
```

To check local edits against the latest commit, use
`python3 tools/quality/compare_sharpen.py HEAD`. The tool compiles each
controller in a temporary directory and leaves the checkout alone.

The 1,056 grid cases vary readback delay, motion, extra time and ramp speed.
Another 512 seeded traces vary workload, targets and missing measurements.
Across 8,364,032 decisions the tool compares the target, measured time,
integer and fractional steps, and pressure bit for bit. It exits with a
nonzero status at the first mismatch and prints the case, frame and both
results. The simulation supplies GPU timings and motion-dependent allowances
directly. Use the
[renderer checks](implementation.md#validation-commands) for image comparisons.

## Which scenes benefit?

Preliminary captures from before the recovery changes, 31 December 2026, Apple M1 Max,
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

## Minimum memory budget

**The smallest memory budget is 256 MiB, lighting included.** If you set
`LodBudget::memory_bytes` lower, LODlets uses 256 MiB. `None` means no limit.
`LodBudget::memory_limit()` and `LodModelStats::memory_limit` give the limit in use,
and `LodBudget::LEAST_MEMORY` is the minimum in bytes.

**It is a limit, not a reservation.** A small scene uses only what it needs. A scene can
also exceed the limit, because [some data is always needed](#storage) and draw lists
[can't get too short](#most-selection-rounds).

Smaller budgets leave so little room for draw lists that a frame needs many slow
[selection rounds](#most-selection-rounds). Lighting at 4K, with sky occlusion and
full-resolution sun shadows, takes about 204 MiB per camera before any models. Use a larger
budget there, or the lists can still get short.

The separate streaming limit, `LodStreaming::memory_bytes`, has no minimum. It only applies
without a shared budget.

## Storage

**The 192 MiB results below come from before the 256 MiB minimum.** You can't repeat them with
the normal options, because LODlets now raises that budget.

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
allowance, shortening the lists increases the number of rounds. This costs speed.
The smallest sizes that LODlets picks from a memory target are 4 MiB for the index
list and 2 MiB for a selection list, even if they exceed the target.
Index storage can run out, in which case the
renderer draws directly. A single placement still has to fit. Occupied voxel boxes keep their full allocation.
The check example compares the rendered result even with a one-byte target. Only the checks go below the minimum.

The memory counter covers model buffers including streamed triangles,
textures and voxels, lists, cached shadow maps, far meshes, lighting and other
renderer tables. Peaks include loading. Driver storage and short-lived
scratch are outside this estimate. The target is shared by cameras and
replaces the separate streaming and far mesh allowances when set. The
original settings remain available with memory control off.

### Most selection rounds

**All cameras of a frame share 128 selection rounds.** If a camera needs more than its share,
LODlets makes the selection lists longer. The image stays the same. This also applies to a small
`list_bytes` that your app sets, and on every graphics backend.

**Longer lists can exceed the memory budget.** They count in `memory.lists`, so models get less
room for detail from the next frame on. Each list can grow up to the most that the device can bind
at once, which is the smaller of wgpu's `max_storage_buffer_binding_size` and `max_buffer_size`.
The lists stay longer until the list size that the budget allows changes, or a camera is added or
removed.

**Without this limit, an app on macOS could lose its GPU device.** Metal needs a command buffer for
every pass and another one in front of it. wgpu allows 4,096 that haven't been submitted yet, and
reports the device as lost if there is one more. Everything in the frame counts, including your
app's own passes.

| Part of a round | Command buffers |
| --- | ---: |
| Choose meshlets | 2 |
| Draw them | 2 |
| Copy the depth and update the depth pyramid, with `SkipHiddenMeshlets` | 3 |
| Check hidden meshlets and draw those that show, with `SkipHiddenMeshlets` | 4 |

So 128 rounds take up to 1,408, and leave about 2,700 for everything else. Each shadow map adds a
few more, no matter how many rounds there are. A camera always gets at least 8 rounds. If many
cameras appear in the same frame, they can therefore exceed 128 together.

**Very many cameras or passes can still reach wgpu's limit.** LODlets doesn't count the passes of
your app. If you draw dozens of cameras, submit your work in several parts. Bevy hides wgpu's
warning about this. To see it, set `RUST_LOG=wgpu_hal=warn,bevy_render=info`.

**So can an extremely large scene.** If the lists are as long as the device allows and a camera
still needs more than its share of rounds, LODlets draws it anyway and logs one warning. Draw fewer
objects or lower the quality then. Without Bevy, you can also request a device with a higher
`max_storage_buffer_binding_size`.

### Lighting

[Sky occlusion](sky-occlusion.md) and [voxel shadows](voxel-shadows.md) share the memory
budget with models. LODlets sets their memory aside before it decides how much model
detail to load. Each camera with `LodLighting` has its own copy of everything below.

| `LodModelStats::memory.lighting` | Needed for | 1080p | 4K |
| --- | --- | ---: | ---: |
| `grids` | Any effect. All of a camera's effects share one | 13.5 MiB | 13.5 MiB |
| `sources` | Any effect | Depends on the scene | The same |
| `probes` | Sky occlusion | 1.0 MiB | 1.0 MiB |
| `scratch` | Sky occlusion | 31.6 MiB | 126.6 MiB |
| `shadows` | Sun shadows at full resolution | 15.8 MiB | 63.3 MiB |
| | Sun shadows at half resolution | 4.0 MiB | 15.8 MiB |

- **Turning an effect off keeps its memory while there is room,** so that comparing
  images doesn't allocate it again and again. `unused` says how much that is. Models can
  use that space: all unused lighting is freed if the total exceeds the budget when a frame
  loads its models. Draw lists can grow after that, so the total can stay over the budget
  until the next frame. [Moving triangle pages](triangle-pages.md) needs extra
  buffers until the move finishes. Those don't push out unused lighting, unless
  `LodStreaming::upload_bytes` is zero, which pauses moves. Without a budget, unused lighting stays until the camera or its
  `LodLighting` goes away.
- **Sun shadows need Bevy's deferred lighting pass.** A camera with `SkipDeferredLighting`
  doesn't draw them or set memory aside for them.
- **Images of another size are freed** when the viewport changes, even if they are unused.
- **Lighting is never turned off to save memory.** If lighting, draw lists and the base
  levels of models need more than the budget, the scene is still drawn, with less detail.
  `memory.over(limit)` is the shortfall.
- **Point lights need the grid** even with `point_rays` at zero.
- **Not counted:** small buffers that are replaced in every frame, such as the lists of
  point lights, and the few bytes for GPU timers. Compiled shaders and Bevy's own shadow
  maps and render targets aren't counted either.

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
`--budget-mib 2048`, `1024` or `512`. Use different output folders. The 192 MiB results
can't be repeated, because anything below 256 now counts as [256 MiB](#minimum-memory-budget).
The flight writes numbered frames and a CSV. The time in the model column
is the most recent available sample and can lag the whole-frame column.

For the crowd probe, omit `--capture` and add `--study 1`. To measure the
upper bound from skipping work, use `--still --no-shadows`, then repeat
with `--study 5` and `--study 9`. These two switches deliberately leave
holes in the image. Use them only for timing.
