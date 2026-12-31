# Lighting leaves from behind

A material with a positive diffuse transmission factor selects deferred
lighting pass 2. The plugin draws that pass before the standard pass releases
the ID texture. It uses Bevy's view bindings, lighting functions and post-lighting
processing. No scene with only ordinary materials queues or draws the shader.
The camera waits for the lighting pipeline before drawing a transmitting model.

Triangles and voxels pass eight bits of transmission through the G-buffer.
Four use the clearcoat roughness bits and four use spare flags. Clearcoat
strength stays zero for screen space reflections. White leaves retain the full
glow encoding. A coloured transmission tint takes four bits of each RGB9E5
mantissa and keeps the five high bits for glow. For this case the shader
evaluates the lighting with and without transmission, then mixes each channel
by the tint. White uses one lighting evaluation. Far meshes store the amount
times the tint's luminance, with six bits of precision.

## Reproduce the lighting check

```sh
cargo build --release --locked --example check
CHECK_PARTS=leaves gtimeout 240 target/release/examples/check
```

On an M1 Max, a directional light behind a two-sided grey card with transmission
0.6 and shadow maps enabled gave the following results. The mean is per covered
pixel, in linear HDR units before display conversion. A voxel or far mesh can
cover a different number of pixels, so the test checks total light as well.

| Shape | Pixels | Green mean |
| --- | ---: | ---: |
| Wood, transmission 0 | 10,404 | 0.0186 |
| Triangles | 10,404 | 0.965 |
| Compact voxels | 10,132 | 0.953 |
| Far mesh | 8,960 | 0.971 |

The far mesh lost 13% of the total green light on this thin card. With a green
tint, red and blue returned to 0.0186 on both triangles and voxels. In a shared
field the leaf averaged 0.456 green and the wood 0.0091. Bevy's shadow handling
worked without an extra offset. At zero transmission the two passes differed by
0.0006% of total RGB in summed absolute differences on a separate rounded mesh.

## Dense crowd

For a backlit stress test, use the same one-part tree twice. Bake a copy with
`KHR_materials_diffuse_transmission` set to 0.6 on Foliage only, leaving Wood
alone. The TICO5 check used three voxel levels starting at 0.1, with
`opaque: false`. Run each version at each quality setting.

```sh
cargo build --release --locked -p bevy_lodlets --example grove
gtimeout 240 target/release/examples/grove tree.lodlets --backlit --count 4096 \
  --pixels 88 --spacing 0.22 --passes 4 --quality max --pairs 24
```

For an untimed picture replace `--pairs 24` with `--capture /tmp/tree.png`.
All eight 1920 × 1080 captures on Metal showed 4,096 trees with no missed
instances. Transmission left the draw lists and resident voxel bytes unchanged.
The background backup and 14–21% GPU activity before these runs ruled out
a quiet frame-time comparison.

| Quality | Resident voxel bytes | Mean green, ordinary | Mean green, transmitting |
| --- | ---: | ---: | ---: |
| Max | 276,188 | 106.84 | 140.79 |
| High | 276,188 | 106.95 | 140.79 |
| Medium | 75,104 | 105.15 | 140.72 |
| Low | 75,104 | 105.15 | 140.72 |

Means are over the whole captured image on a 0 to 255 scale.
