# Meshlet vertices

The baker works on full precision [input vertices](models.md#bake-a-model-already-on-the-gpu).
Once it has finished simplifying a surface, it writes a `PackedVertices` buffer.
An inline file holds the original vertices and a separate list of the positions and
source indices of any larger leaves. Loading appends those positions with the
attributes of their source vertices. A GPU bake packs directly into the drawing buffer.

| Attributes | Bytes per vertex | With repeating UVs |
| --- | ---: | ---: |
| Position and normal | 16 | 16 |
| Plus UV | 20 | 24 |
| Plus UV and tangent | 24 | 28 |

One 32-bit header per surface gives the row length in words (low four bits),
whether UVs use two floats (bit 4), and whether the last word is a tangent
(bit 5). Every row starts with three unchanged `f32` position values. An
octahedral normal follows, with two signed 16-bit coordinates. Where present,
the tangent uses the same encoding with 15 bits for the second coordinate and
the high bit set for negative handedness. `0x80008000` means no direction.
An absent normal asks the shader for a flat face normal.

UVs in the unit square use two unsigned 16-bit fractions. A single value outside
that square makes the whole surface keep both floats. An opacity mask also
keeps both floats so rounding cannot move a hole or change its shadow. Models baked on the GPU
always keep full precision when they need UVs, saving a round trip to the CPU.
With `keep_uvs` the baker includes full precision UVs and packed tangents, so
a replacement material can add a mask.

When present, linear RGB colours use a separate word per vertex with nine bits
per channel and a shared five-bit exponent. In an inline model the colours follow the
last vertex, including any grown leaves. [Streamed pages](triangle-pages.md)
interleave an optional colour word with each row, including grown vertices. They
use the same packed attributes and carry the format in the batch flags. Read them with the
[vertex shader helpers](renderer.md) or `VertexColor::unpack` in Rust.

## Measurements on the M1 Max

These comparisons use the CPU baker from `da59f19` and the packed layout with
the same inputs and eight workers. The GPU columns include grown leaves, the
format word where present and any vertex colours. The file columns include
the compressed vertex and leaf growth sections. All sizes are in bytes.

| Model | GPU before | GPU after | Saved | Vertex sections before | After | Whole file before | After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ridge linden | 96,570,528 | 32,190,188 | 66.7% | 32,393,216 | 24,205,527 | 41,336,333 | 33,148,644 |
| Ridge pine | 9,982,560 | 3,327,536 | 66.7% | 1,702,913 | 1,340,332 | 2,751,400 | 2,388,819 |
| Rock from the bush scene | 81,216 | 27,076 | 66.7% | 29,309 | 20,056 | 47,259 | 38,006 |
| Ridge scenery | 48,194,160 | 20,003,572 | 58.5% | 19,807,709 | 13,724,435 | 43,165,698 | 37,082,424 |
| Pawn with normal maps | 1,302,192 | 651,104 | 50.0% | 988,042 | 516,135 | 13,772,468 | 13,300,561 |
| Sword with repeating UVs | 1,111,440 | 638,704 | 42.5% | 601,601 | 365,962 | 1,335,912 | 1,100,273 |

All three position words matched bit for bit on every vertex in these rebakes,
as did every decompressed section outside the vertex buffers. The same checks
passed for the first 384-triangle suspension ring isolated from the scabbard.

At MAX quality and 1920 × 1080, the largest mean absolute RGB difference
across eleven views was 0.0161 on the 0–255 scale. The original pawn capture
clipped the model at the camera's near plane. The replacement used a uniform
scale of 40 on the root node in both bakes and a distance of 0.45 in both
renderers. It showed 220 pixels with a channel difference above eight. The
other ten views had means at or below 0.0036. The two Ridge views had
five and eighteen pixels respectively where any channel changed by more than
eight. A small seam at the top of the scabbard ring was present in both
versions. Each original ring had sixteen boundary edges there after welding
equal positions, with 0.000444 model units between the outer tips.

For a timing comparison, build the release `model` and `ridge` examples with
both layouts and rebake their inputs separately. Use `--quality max` in both,
`--distances 0.5,1.5` for the pine and `--wooded --paused --no-hud --size
1920x1080 --view overlook,pines` for Ridge. Pass `--capture` with a directory.
After sixteen warmup frames the examples print the median, p95 and maximum
of the next 32 GPU and CPU update times. The CPU value excludes the wait for
timestamp readback. Background backup and scanning activity prevented a
quiet comparison on this machine.
