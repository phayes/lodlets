// Mark the meshlets of a new mesh that can't be drawn with an index buffer.
import pecania::meshlets::layout::Meshlet;
import lodlets::layout::vertex::{row, FLAT_NORMAL};
import lodlets::layout::drawing::FLAT;

@group(0) @binding(0) var<storage, read> meshlets: array<Meshlet>;
@group(0) @binding(1) var<storage, read> lists: array<u32>;
@group(0) @binding(2) var<storage, read> vertices: array<u32>;
@group(0) @binding(3) var<storage, read_write> triangles: array<u32>;

const THREADS: u32 = 64u;
// Maximum workgroups per row.
const ROW: u32 = 32768u;

// Whether any vertex of the meshlet has no normal.
var<workgroup> flat_: atomic<u32>;

// One workgroup per meshlet.
@compute @workgroup_size(THREADS)
fn mark_flat(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) thread: u32) {
    let m = id.y * ROW + id.x;
    let exists = m < arrayLength(&meshlets);
    if exists {
        for (var v = thread; v < meshlets[m].vertex_count; v += THREADS) {
            let at = row(vertices[0], lists[meshlets[m].first_vertex + v]);
            if vertices[at + 3u] == FLAT_NORMAL { atomicStore(&flat_, 1u); }
        }
    }
    workgroupBarrier();
    if thread == 0u && exists && atomicLoad(&flat_) != 0u {
        triangles[meshlets[m].first_triangle] |= FLAT;
    }
}
