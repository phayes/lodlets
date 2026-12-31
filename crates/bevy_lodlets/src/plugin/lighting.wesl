// Use Bevy's deferred vertex and ID test. Light only the pixels assigned to this pass.
import bevy_lodlets::transmission::{transmission_tint, TINTED, TINT_MASK};
import bevy_pbr::{
    prepass::utils::prepass_depth,
    render::{
        pbr_types::STANDARD_MATERIAL_FLAGS_UNLIT_BIT,
        pbr_functions::{apply_pbr_lighting,main_pass_post_lighting_processing},
        mesh_view_bindings::deferred_prepass_texture,
    },
    deferred::functions::pbr_input_from_deferred_gbuffer,
};
@if(SCREEN_SPACE_AMBIENT_OCCLUSION)
import bevy_pbr::{
    render::{
        mesh_view_bindings::{view,screen_space_ambient_occlusion_texture},
        pbr_lighting::perceptualRoughnessToRoughness,
    },
    ssao::utils::ssao_multibounce,
};

@fragment
fn fragment(@builtin(position) at:vec4f, @location(0) uv:vec2f)->@location(0) vec4f {
    let words=textureLoad(deferred_prepass_texture,vec2i(at.xy),0);
    let frag=vec4f(at.xy,prepass_depth(at,0u),0.);
    let tinted = (words.w & TINTED) != 0u;
    var regular = words;
    regular.z &= 0x00ffffffu;
    regular.w &= 0x07ffffffu;
    if tinted { regular.y &= ~TINT_MASK; }
    var pbr = pbr_input_from_deferred_gbuffer(frag,regular);
    if (pbr.material.flags & STANDARD_MATERIAL_FLAGS_UNLIT_BIT) != 0u {
        return main_pass_post_lighting_processing(pbr, pbr.material.base_color);
    }
    pbr.material.diffuse_transmission = f32((words.z >> 28u) | ((words.w >> 28u) << 4u)) / 255.;

    @if(SCREEN_SPACE_AMBIENT_OCCLUSION) {
        let pixel=vec2i(at.xy-view.main_pass_viewport.xy);
        let ao=textureLoad(screen_space_ambient_occlusion_texture,pixel,0).r;
        pbr.diffuse_occlusion=min(pbr.diffuse_occlusion,ssao_multibounce(ao,pbr.material.base_color.rgb));
        let facing=clamp(dot(pbr.N,pbr.V),0.0001,1.);
        let roughness=perceptualRoughnessToRoughness(pbr.material.perceptual_roughness);
        pbr.specular_occlusion=saturate(pow(facing+ao,exp2(-16.*roughness-1.))-1.+ao);
    }
    var lit=apply_pbr_lighting(pbr);
    if tinted {
        // Bevy takes a scalar. Interpolate per channel between no transmission
        // and full transmission at this amount. White tint costs one evaluation.
        var opaque=pbr;
        opaque.material.diffuse_transmission=0.;
        let front=apply_pbr_lighting(opaque);
        lit=vec4f(mix(front.rgb,lit.rgb,transmission_tint(words.y)),lit.a);
    }
    return main_pass_post_lighting_processing(pbr,lit);
}
