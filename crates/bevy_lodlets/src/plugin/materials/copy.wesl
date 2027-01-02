// What a material can read about the copy of a LODlets model that it draws. Call these functions
// from a deferred fragment shader. On Bevy's ordinary meshes they return zeros and leave colours
// as they are, so one material can serve both.
import bevy_pbr::{
    prepass::io::VertexOutput,
    render::mesh_bindings::mesh,
};
@if(LODLETS_RECOLOR)
import bevy_lodlets::recolor::{LodSurface, recolor};

// Must match `Row` in `lodlets::scene`.
@if(LODLETS)
struct Row { transforms: array<vec4f, 11>, custom: vec4u, seed: u32, place: u32 }
@if(LODLETS)
@group(2) @binding(4) var<storage, read> rows: array<Row>;

// The four numbers in `LodModel::custom`.
fn custom(in: VertexOutput) -> vec4u {
    @if(LODLETS)
    return rows[mesh[in.instance_index].first_vertex_index].custom;
    @if(!LODLETS)
    return vec4u(0u);
}

// The number from `LodColorPlugin::with_material` for the name of this surface's material, or 0.
fn material_number(in: VertexOutput) -> u32 {
    @if(LODLETS)
    return mesh[in.instance_index].metadata_index;
    @if(!LODLETS)
    return 0u;
}

// Changes a linear colour with the app's `recolor` function, as for voxels and far meshes.
// Returns the same colour without a `LodColorPlugin`. Pass the surface's unit normal.
fn recolored(color: vec3f, normal: vec3f, in: VertexOutput) -> vec3f {
    @if(LODLETS_RECOLOR)
    return max(recolor(LodSurface(
        // Baked colours stop at one.
        min(color, vec3f(1.)), in.world_position.xyz, normal, custom(in), material_number(in),
    )), vec3f(0.));
    @if(!LODLETS_RECOLOR)
    return color;
}
