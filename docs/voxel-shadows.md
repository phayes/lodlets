# Voxel shadows

A deferred HDR camera can use [the same static grid as sky occlusion](sky-occlusion.md)
for two more effects. Both are experimental and opt-in. Bevy renders the scene
and its usual near shadow maps. LODlets adds a lighting correction after deferred
shading and before forward opaque meshes. None of these effects require ray
query hardware.

## Try it in Ridge

[Prepare the two RAMI trees](test-assets.md#rebuild-the-pair). In the Ridge
viewer, pause with **Space** and toggle **Voxel shadows** in the **Quality**
panel. During the day or at sunset it switches the far shadows between voxels
and shadow maps. The near map stays in place. With `--sunset near`, unchecking
the box restores the near map alone. With the campfire or lanterns it switches
their shadows while keeping the lights on.

With GNU timeout and Bash, save the following comparisons outside the working
tree. Headless captures still advance the sun and fire when `--paused`.

```bash
cargo build --locked --release -p bevy_lodlets --example ridge --example grove --example check
CHECK_PARTS=lighting gtimeout 180 target/release/examples/check
ridge=(target/release/examples/ridge --wooded --paused --no-hud --size 1920x1080 --sample-at 160 --load-all --memory 768)
for rays in 0 2
do
  gtimeout 350 "${ridge[@]}" --night fire --view fire,slope,valley --point-rays "$rays" --capture "/tmp/fire-$rays" --flight 96
  gtimeout 350 "${ridge[@]}" --night town --view slope,valley --point-rays "$rays" --capture "/tmp/town-$rays"
done
gtimeout 350 "${ridge[@]}" --night town --view slope,valley --point-rays 1 --capture /tmp/town-one
for mode in maps near half full
do
  gtimeout 350 target/release/examples/ridge --wooded --paused --no-hud --size 1920x1080 --sample-at 240 --load-all --memory 768 --sunset "$mode" --view valley,overlook --capture "/tmp/ridge-$mode"
done
gtimeout 350 target/release/examples/ridge --wooded --paused --no-hud --size 1920x1080 --sample-at 320 --load-all --memory 768 --night town --view slope,valley --target-ms 7 --capture /tmp/town-budget
```

* `--night fire` clears a site, plants small trees around it and varies the position
  and intensity of the light. The camera descends to the fire and returns.
  `--night town` replaces the central stand with 50 buildings and 100 lanterns.
  `--no-lamps` keeps the emitters but suppresses their light. Use `--point-rays 0`
  to keep the light and disable only its shadows.
* The captures preload all assets so changing sun angles and camera jitter do
  not change what is resident. For interactive streaming, omit `--load-all`
  and `--memory 768`. If a capture settles late, raise `--sample-at` by a
  multiple of eight for every variant with the same moving light.
* `--sunset maps` draws the full range with two cascades. `near` keeps only the
  first 42 m. `half` and `full` extend it with ray shadows to 144 m in Ridge.
  Align capture frame numbers to compare the same sun angle.
* Use the [single-part tree](world-chunks.md) for the larger forest. Match its
  source geometry with `--light-source`. The default is `assets/local/rami/TICO5.glb`.
  Grove samples optical depths from that source instead of the randomly
  thinned display voxels. It uses one-metre cells in the finest grid and a
  256 m sun range. The flat plane receives shadows. An upward ray from the
  surface cannot hit the plane again.

```bash
for mode in maps half near full
do
  gtimeout 240 target/release/examples/grove /tmp/crowd.lodlets --count 100000 --forest --passes 1 --fixed --pairs 16 --sample-at 160 --sunset "$mode" --capture "/tmp/forest-$mode.png" --flight "/tmp/forest-$mode"
done
```

## Using the plugin

Create a `lodlets_wgpu::lighting::LightScene` with all static casters.
Call `add` on each model with its world transforms. Supply non-LODlets casters
too. Ridge includes densities for solid ground below the visible terrain
and fills boxes matching its Bevy buildings. Keep light sources outside
these volumes. The camera needs the normal LODlets prepasses, HDR
(`Rgba16Float`) and no MSAA. Use one component per camera.

```rust
use bevy::prelude::*;
use bevy_lodlets::{LodLighting, LodPointLight, LodSun};
use lodlets_wgpu::lighting::LightScene;
use std::sync::Arc;

fn lights(scene: Arc<LightScene>, toward_sun: Vec3) -> LodLighting {
    let mut cfg = LodLighting::new(scene);
    cfg.sky = 0.;
    cfg.points.push(LodPointLight {
        position: Vec3::new(0., 2., -10.),
        power: Vec3::new(12., 4., 1.),
        radius: 10.,
    });
    cfg.sun = Some(LodSun {
        direction: toward_sun,
        near: 42.,
        far: 144.,
        half_resolution: true,
    });
    cfg
}
```

* **Point lights** belong to the camera. Do not also create a Bevy light for
  them. Set exposure-adjusted RGB power at 1 m, divided by π. It falls with
  inverse squared distance, with a 0.5 m minimum, and fades to zero at the
  radius. A CPU projection bins the first 256 valid lights whose bounds
  intersect the camera into 32 × 32 pixel tiles. Lit materials that enable
  fog attenuate point lighting using the camera's distance fog settings.
  Only fragments inside the projected rectangle run the lighting shader.
  Each receiver selects its strongest one or two diffuse contributions by
  luminance. Finite rays attenuate those contributions. Other lights still
  contribute without shadows. This can leak light from lower-ranked sources.
  Close lights use the same grid. This avoids a transition but loses subcell
  detail. Bevy's own point and spot shadow maps are unchanged.
* **Sun** expects Bevy's first directional light, a matching direction toward
  it and `near` equal to its last cascade bound. Keep `near` below 92% of
  `far` so the two transitions stay separate. Update both directions when
  moving the sun. The compute shader traces from visible receivers toward it
  for up to 96 m. It stores visibility and receiver depth. At half resolution
  the composite rejects samples across depth edges. A second pass uses Bevy's
  view bindings, directional BRDF and fog functions to add the signed difference
  between the estimate and the mapped light. It samples the last cascade
  again across the final 22% of its range and blends smoothly. Beyond that
  cascade the previous visibility is one. The effect fades out over the last
  8% of the chosen reach. Prefer an ordinary opaque deferred material. Extra
  lobes, custom deferred routes, contact shadows and transmission can differ.
* **Cost** is included in the [GPU time budget](budgets.md) for views that
  draw models. At step 12 the sun switches to half resolution. At 16 the point
  limit drops to one ray. Quality returns below steps 9 and 13 respectively.
  Views outside the time budget keep their requested settings. The
  [memory budget](budgets.md#lighting) includes the grid and the extra sun
  image, which uses 8 bytes per trace pixel. When the time budget switches from
  full to half resolution, the smaller trace reuses a quarter of the image. Enable
  `measure` to read delayed intervals from `LodLightStats` in the render world.
  Separate GPU intervals can overlap other work. Use whole frames as well.
* **Limits** include static geometry, bias near a surface, finite grid coverage,
  coarse or thin casters and unresolved visibility beyond the last box.
  Choose a grid edge that covers the intended reach. From the eye to the
  closest outer face is at least 336 finest cells. A light pointing out of
  the grid can miss casters. Point lights approximate diffuse light only.
  Neither pass sees forward-only receivers.

## First observations on Metal

These are development captures at 1920 × 1080 on an Apple M1 Max.
Background GPU activity makes small differences inconclusive. Each row
shows median / p95 in milliseconds after warmup. The point interval includes
unshadowed lighting and the ray work. Grid updates are separate. The pixel
count is the scissor rectangle at the end of the interval, an upper bound.

| Ridge, 32 frames | Pixels | Light only | Up to two rays | Whole frame with rays |
| --- | ---: | ---: | ---: | ---: |
| Fire from valley view | 535,824 | 0.141 / 0.156 | 0.262 / 0.281 | 24.41 / 24.99 |
| Fire from slope | 2,073,600 | 0.292 / 0.548 | 1.055 / 1.089 | 13.10 / 13.54 |
| Fire close up | 2,073,600 | 0.301 / 0.544 | 1.097 / 1.110 | 12.18 / 12.82 |
| Town from valley view | 2,073,600 | 0.918 / 0.932 | 1.989 / 2.569 | 13.48 / 14.04 |
| Town from slope | 2,073,600 | 1.800 / 2.487 | 3.221 / 3.247 | 11.54 / 12.28 |

The distant fire pass came in below 0.3 ms with a 0.292 ms maximum in this
run. The whole frame went from 24.78 ms with light alone to 24.41 ms with
shadows. That difference is within the observed variation. A backup process
was active during the checks. Against the same view with only the emitter,
the light changed 77,130 pixels by over 2% of display range in at least
one RGB channel. Shadows changed 38,056 pixels relative to light alone. Over the 96-frame
flight, including capture work, the median / p95 rose from 37.40 / 48.84 ms
to 38.59 / 49.12 ms. The grid changed in 38 frames.

For 100 lanterns, a one-ray limit took 1.40 / 1.67 ms from the
valley. At a 7 ms target, both town views reached minimum quality and one
ray per receiver. The final measured model intervals were still 9.05 ms
from the valley and 7.88 ms from the slope.

| Moving low sun, whole frame | Two maps | Near + half | Near + full | Near only |
| --- | ---: | ---: | ---: | ---: |
| 100,000 trees, 16 frames | 14.16 / 15.34 | 12.96 / 14.63 | 15.16 / 16.55 | 11.73 / 12.65 |
| Valley, 32 frames | 42.62 / 45.48 | 38.04 / 40.80 | 40.70 / 42.97 | 36.58 / 40.60 |
| Overlook, 32 frames | 46.20 / 48.88 | 41.89 / 43.89 | 42.56 / 45.34 | 41.53 / 44.19 |

In the large forest, subtracting the near-only median gives an estimated
2.43 ms for the extra map and 1.23 ms for half-resolution shadows. That is
about 49% lower, or 8.5% off the whole frame. This does not establish the
proposed 50% reduction. The isolated ray intervals were 0.44 / 1.30 ms
at half resolution and 2.52 / 4.39 ms at full. A separate half-resolution
check after changing the allocation policy drew the identical forest
image and took 13.70 / 14.91 ms, with more background work. The same
check on the two Ridge views changed seven pixels in total by over 2%
of display range. The voxel estimate darkens the forest floor and loses
detail under individual trees. The grid can
miss thin trunks, and the darkening behind a lamp is subtle at a distance.
Leave these effects opt-in pending visual review and a [repeat on a faster
GPU](https://github.com/phayes/lodlets/issues/65).
