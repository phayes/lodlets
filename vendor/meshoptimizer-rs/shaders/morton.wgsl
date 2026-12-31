struct Params {
    low: vec3f,
    scale: f32,
    count: u32,
    vertices: u32,
    triangles: u32,
    by_vertex: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> indices: array<u32>;
@group(0) @binding(2) var<storage, read> positions: array<f32>;
@group(0) @binding(3) var<storage, read_write> keys: array<u32>;

fn position(i: u32) -> vec3f {
    let v = indices[i] * 3u;
    return vec3f(positions[v], positions[v + 1u], positions[v + 2u]);
}

// Spread ten bits of each coordinate over a thirty-bit Morton key.
fn spread(x: u32) -> u32 {
    var v = (x | (x << 16u)) & 0x030000ffu;
    v = (v | (v << 8u)) & 0x0300f00fu;
    v = (v | (v << 4u)) & 0x030c30c3u;
    return (v | (v << 2u)) & 0x09249249u;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= params.count { return; }
    let i = id.x * 3u;
    if params.by_vertex != 0u {
        keys[id.x] = min(indices[i], min(indices[i + 1u], indices[i + 2u]));
        return;
    }
    let centroid = (position(i) + position(i + 1u) + position(i + 2u)) / 3.;
    let xyz = vec3u(clamp((centroid - params.low) * params.scale, vec3f(0.), vec3f(1023.)));
    keys[id.x] = spread(xyz.x) | (spread(xyz.y) << 1u) | (spread(xyz.z) << 2u);
}
