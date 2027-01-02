// A custom material for the checks: `StandardMaterial` with its base colour multiplied, and then
// changed by the app's colour function.
import bevy_pbr::prepass::io::VertexOutput;
import bevy_lodlets::fade::fade;
@if(DEFERRED_PREPASS)
import bevy_lodlets::copy::recolored;
@if(PREPASS_FRAGMENT)
import bevy_pbr::prepass::io::FragmentOutput;
@if(DEFERRED_PREPASS)
import bevy_pbr::{
    render::pbr_fragment::pbr_input_from_standard_material,
    render::pbr_functions::alpha_discard,
    deferred::functions::deferred_output,
};
@if(!DEFERRED_PREPASS)
import bevy_pbr::render::pbr_prepass_functions::prepass_sample_color_and_alpha_discard;

@if(DEFERRED_PREPASS)
@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> tint: vec4f;

@if(DEFERRED_PREPASS)
@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) front: bool) -> FragmentOutput {
    @if(!FORGETS_CAMERA)
    fade(in);
    var pbr = pbr_input_from_standard_material(in, front);
    pbr.material.base_color = alpha_discard(
        pbr.material.flags, pbr.material.alpha_cutoff, pbr.material.base_color * tint);
    pbr.material.base_color = vec4f(
        recolored(pbr.material.base_color.rgb, pbr.N, in), pbr.material.base_color.a);
    return deferred_output(in, pbr);
}

@if(!DEFERRED_PREPASS && PREPASS_FRAGMENT)
@fragment
fn fragment(in: VertexOutput) -> FragmentOutput {
    @if(!FORGETS_SHADOWS)
    fade(in);
    prepass_sample_color_and_alpha_discard(in);
    var out: FragmentOutput;
    @if(UNCLIPPED_DEPTH_ORTHO_EMULATION)
    out.frag_depth = in.unclipped_depth;
    return out;
}

@if(!PREPASS_FRAGMENT)
@fragment
fn fragment(in: VertexOutput) {
    @if(!FORGETS_SHADOWS)
    fade(in);
    prepass_sample_color_and_alpha_discard(in);
}
