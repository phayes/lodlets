// Read the vertices of the meshlets that `pick.wesl` selected. Any vertex shader that draws
// them can use this.
import pecania::meshlets::draw::{corner_vertex, triangle_vertices};
import pecania::meshlets::indices::unpack_index;
import pecania::meshlets::layout::Meshlet;
import package::layout::vertex::{row, stride, wide, tangents, direction, FLAT_NORMAL};
import nibe_gpu::encoding::texture_format::unpack_rgb9e5ufloat;
import package::layout::drawing::{Batch, INDEXED, LEFT_OUT, PAGED, Placed};

@if(!materials) @group(0) @binding(0) public var<uniform> batch: Batch;
@if(!materials) @group(0) @binding(1) var<storage, read> placed: array<Placed>;
@if(!materials) @group(0) @binding(2) public var<storage, read> visible: array<vec2u>;
// Materials with their own pipelines use groups 0 and 3 themselves.
@if(materials) @group(2) @binding(1) public var<uniform> batch: Batch;
@if(materials) @group(2) @binding(2) var<storage, read> placed: array<Placed>;
@if(materials) @group(2) @binding(3) public var<storage, read> visible: array<vec2u>;

@group(1) @binding(1) var<storage, read> meshlets: array<Meshlet>;
@group(1) @binding(2) var<storage, read> lists: array<u32>;
@group(1) @binding(3) var<storage, read> triangles: array<u32>;
// One format word, vertex rows, then one RGB9E5 word per vertex if coloured.
@group(1) @binding(4) var<storage, read> vertices: array<u32>;

// Placement, its row in `placed`, vertex index and meshlet index for one triangle corner.
// `triangle` is only known if one of the meshlet's vertices has no normal.
public struct Source { own: Placed, place: u32, vertex: u32, meshlet: u32, triangle: u32 }

// Each 8192-word block starts at the physical word given by the page table.
fn address(vertex: u32) -> u32 {
    if (batch.flags & PAGED) == 0u || vertex == 0xffffffffu { return vertex; }
    return lists[vertex >> 13u] + (vertex & 8191u);
}

fn header() -> u32 {
    if (batch.flags & PAGED) != 0u { return batch.flags >> 16u; }
    return vertices[0];
}

fn offset(h: u32, vertex: u32) -> u32 {
    return select(row(h, vertex), vertex, (batch.flags & PAGED) != 0u);
}

// Pass the vertex shader's instance index and vertex index.
public fn source(instance: u32, index: u32) -> Source {
    if (index & INDEXED) != 0u {
        // The index buffer already names a vertex that several triangles can share.
        let at = unpack_index(index & ~INDEXED);
        let own = visible[batch.first_visible + at.slot];
        let vertex = lists[meshlets[own.y].first_vertex + at.vertex];
        return Source(placed[own.x], own.x, address(vertex), own.y, 0u);
    }
    let first = select(batch.first_visible, batch.first_left_out, (index & LEFT_OUT) != 0u);
    let own = visible[first + instance];
    let corner = index & ~LEFT_OUT;
    // Swap the last two corners to restore front faces after a reflection.
    var k = corner;
    if placed[own.x].mirrored != 0u && k % 3u != 0u { k = 3u * (k / 3u) + 3u - k % 3u; }
    let vertex = corner_vertex(&lists, &triangles, meshlets[own.y], k);
    return Source(placed[own.x], own.x, address(vertex), own.y, corner / 3u);
}

public fn position_at(index: u32) -> vec3f {
    let i = offset(header(), index);
    return bitcast<vec3f>(vec3u(vertices[i], vertices[i + 1u], vertices[i + 2u]));
}

public fn normal_at(index: u32) -> vec3f {
    return direction(vertices[offset(header(), index) + 3u], false);
}

public fn uv_at(index: u32) -> vec2f {
    let h = header();
    if stride(h) == 4u { return vec2f(0.); }
    let i = offset(h, index) + 4u;
    if wide(h) { return bitcast<vec2f>(vec2u(vertices[i], vertices[i + 1u])); }
    return unpack2x16unorm(vertices[i]);
}

public fn tangent_at(index: u32) -> vec4f {
    let h = header();
    if !tangents(h) { return vec4f(0.); }
    let word = vertices[offset(h, index) + stride(h) - 1u];
    if word == FLAT_NORMAL { return vec4f(0.); }
    return vec4f(direction(word, true), select(1., -1., (word >> 31u) != 0u));
}

// Returns the vertex's linear RGB multiplier, or white to leave the material unchanged.
public fn vertex_color(vertex: u32) -> vec3f {
    if batch.first_vertex_color == 0u { return vec3f(1.); }
    let start = select(batch.first_vertex_color, stride(header()), (batch.flags & PAGED) != 0u);
    return unpack_rgb9e5ufloat(vertices[start + vertex]);
}

fn largest(v: vec3f) -> f32 { return max(abs(v.x), max(abs(v.y), abs(v.z))); }

// Face normal in mesh coordinates. Only its direction matters.
public fn facing(meshlet: u32, triangle: u32) -> vec3f {
    var corners = triangle_vertices(&lists, &triangles, meshlets[meshlet], triangle);
    // Always start at the lowest original index, including vertices shared with other pages.
    if (batch.flags & PAGED) != 0u {
        let first = (triangles[meshlets[meshlet].first_triangle + triangle] >> 24u) & 3u;
        if first == 1u { corners = corners.yzx; } else if first == 2u { corners = corners.zxy; }
        corners = vec3u(address(corners.x), address(corners.y), address(corners.z));
    } else {
        let first = min(corners.x, min(corners.y, corners.z));
        if corners.y == first { corners = corners.yzx; } else if corners.z == first { corners = corners.zxy; }
    }
    let a = position_at(corners.x);
    let x = position_at(corners.y) - a;
    let y = position_at(corners.z) - a;
    // Scale short edges before taking their cross product to avoid underflow.
    return cross(x / max(largest(x), 1e-37), y / max(largest(y), 1e-37));
}
