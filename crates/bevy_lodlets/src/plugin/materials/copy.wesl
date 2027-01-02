// Call these helpers from a deferred fragment shader to read data for one copy of a model. The same
// material works on ordinary Bevy meshes, where the helpers return zero values and preserve the
// input colour.
import bevy_pbr::{
    prepass::io::VertexOutput,
    render::mesh_bindings::mesh,
};
@if(LODLETS_RECOLOR)
import bevy_lodlets::recolor::{LodSurface, recolor};

// Keep this buffer layout in sync with `Row` in `lodlets::scene`.
@if(LODLETS)
struct Row { transforms: array<vec4f, 11>, custom: vec4u, seed: u32, place: u32 }
@if(LODLETS)
@group(2) @binding(4) var<storage, read> rows: array<Row>;

// Returns the four unsigned integers stored in this copy's `LodModel::custom`.
fn custom(in: VertexOutput) -> vec4u {
    @if(LODLETS)
    return rows[mesh[in.instance_index].first_vertex_index].custom;
    @if(!LODLETS)
    return vec4u(0u);
}

// Returns the ID assigned to this material name by `LodColorPlugin::with_material`, or 0.
fn material_number(in: VertexOutput) -> u32 {
    @if(LODLETS)
    return mesh[in.instance_index].metadata_index;
    @if(!LODLETS)
    return 0u;
}

// Pass a linear RGB colour and a unit surface normal in world coordinates. This applies the same
// `recolor` function as voxels and far meshes. Without `LodColorPlugin`, the colour passes through
// unchanged.
fn recolored(color: vec3f, normal: vec3f, in: VertexOutput) -> vec3f {
    @if(LODLETS_RECOLOR)
    return max(recolor(LodSurface(
        // Limit the input to the same maximum as baked colours.
        min(color, vec3f(1.)), in.world_position.xyz, normal, custom(in), material_number(in),
    )), vec3f(0.));
    @if(!LODLETS_RECOLOR)
    return color;
}
