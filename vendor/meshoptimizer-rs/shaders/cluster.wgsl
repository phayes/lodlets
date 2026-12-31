struct Params {
    low: vec3f,
    scale: f32,
    count: u32,
    vertices: u32,
    triangles: u32,
    pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> indices: array<u32>;
@group(0) @binding(2) var<storage, read> order: array<u32>;
@group(0) @binding(3) var<storage, read_write> runs: array<u32>;

// Each invocation owns one column. The vertex limit is at most 128, so
// even after a trial insertion of three new vertices the table has room.
var<workgroup> seen: array<u32, 4096>;

fn clear_column(lane: u32) {
    for (var i = lane; i < 4096u; i += 16u) {
        seen[i] = 0xffffffffu;
    }
}

fn add_face(lane: u32, triangle: u32) -> u32 {
    var added = 0u;
    for (var j = 0u; j < 3u; j++) {
        let vertex = indices[triangle * 3u + j];
        var bucket = (vertex * 0x9e3779b9u) >> 24u;
        for (var i = 0u; i < 132u; i++) {
            let slot = bucket * 16u + lane;
            let prev = seen[slot];
            if prev == vertex { break; }
            if prev == 0xffffffffu {
                seen[slot] = vertex;
                added++;
                break;
            }
            bucket = (bucket + 1u) & 255u;
        }
    }
    return added;
}

// Return one word per triangle. The last triangle in a meshlet carries its
// vertex count in the high byte. Its low 24 bits retain the original face ID.
@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
    let start = id.x * 512u;
    if start >= params.count { return; }
    let end = min(params.count, start + 512u);
    var first = start;
    var vertices = 0u;
    clear_column(lane);
    for (var i = start; i < end; i++) {
        let triangle = order[i];
        var added = add_face(lane, triangle);
        if vertices + added > params.vertices || i - first == params.triangles {
            runs[i - 1u] = order[i - 1u] | (vertices << 24u);
            first = i;
            clear_column(lane);
            vertices = 0u;
            added = add_face(lane, triangle);
        }
        vertices += added;
        runs[i] = triangle;
    }
    runs[end - 1u] = order[end - 1u] | (vertices << 24u);
}
