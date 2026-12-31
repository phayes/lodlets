// Match Bevy's StandardMaterial shaders, adding fades and transmission.
import bevy_pbr::prepass::io::VertexOutput;
import bevy_lodlets::fade::fade;
@if(STANDARD_MATERIAL_DIFFUSE_TRANSMISSION)
import bevy_lodlets::transmission::{encode_transmission,LEAF_PASS};
@if(PREPASS_FRAGMENT)
import bevy_pbr::prepass::io::FragmentOutput;
@if(DEFERRED_PREPASS)
import bevy_pbr::{
    render::pbr_fragment::pbr_input_from_standard_material,
    render::pbr_functions::alpha_discard,
    deferred::functions::deferred_output,
    decal::clustered::apply_decals,
};
@if(!DEFERRED_PREPASS)
import bevy_pbr::render::pbr_prepass_functions::prepass_sample_color_and_alpha_discard;

@if(DEFERRED_PREPASS)
@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) front: bool) -> FragmentOutput {
    fade(in);
    var pbr = pbr_input_from_standard_material(in, front);
    pbr.material.base_color = alpha_discard(
        pbr.material.flags, pbr.material.alpha_cutoff, pbr.material.base_color);
    apply_decals(&pbr);
    var out=deferred_output(in, pbr);
    @if(STANDARD_MATERIAL_DIFFUSE_TRANSMISSION)
    if pbr.material.diffuse_transmission>0. && (out.deferred.w & (1u << 24u))==0u {
        out.deferred=encode_transmission(out.deferred,pbr.material.diffuse_transmission,pbr.material.attenuation_color.rgb);
        out.deferred_lighting_pass_id=LEAF_PASS;
    }
    return out;
}

// Shadows need a fragment output only on GPUs that can't turn off depth clipping.
@if(!DEFERRED_PREPASS && PREPASS_FRAGMENT)
@fragment
fn fragment(in: VertexOutput) -> FragmentOutput {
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
    fade(in);
    prepass_sample_color_and_alpha_discard(in);
}
