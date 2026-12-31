// Apply only the change in direct light from the first directional light.
import bevy_pbr::{
    prepass::utils::prepass_depth,
    render::{
        mesh_view_bindings::{deferred_prepass_texture, view, lights},
        mesh_view_types::DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT,
        pbr_functions::{main_pass_post_lighting_processing,calculate_F0_dielectric},
        pbr_lighting::{LightingInput,directional_light,F_AB,perceptualRoughnessToRoughness},
        shadows::fetch_directional_shadow,
    },
    deferred::functions::pbr_input_from_deferred_gbuffer,
};

@group(2) @binding(0) var visibility:texture_2d<f32>;
@group(2) @binding(1) var<uniform> transition:vec4f;

@vertex
fn vertex(@builtin(vertex_index) v:u32)->@builtin(position) vec4f{
    return vec4f(vec2f(f32((v<<1u)&2u),f32(v&2u))*2.-1.,0.,1.);
}

fn reconstruct(pixel:vec2i,dist:f32)->f32{
    if transition.w<1.5 {return textureLoad(visibility,pixel,0).x;}
    let q=vec2f(pixel)*0.5;
    let hi=(vec2i(view.main_pass_viewport.zw)+1)/2-1;
    var sum=0.;
    var weight=0.;
    for(var i=0u;i<4u;i++){
        let step=vec2i(vec2u(i&1u,i>>1u));
        let v=textureLoad(visibility,min(vec2i(q)+step,hi),0).xy;
        let bilinear=1.-abs(fract(q)-vec2f(step));
        let dz=abs(v.y-dist)/max(0.5,0.025*dist);
        let w=bilinear.x*bilinear.y/(1.+dz*dz);
        weight+=w;
        sum+=v.x*w;
    }
    return sum/max(weight,0.000001);
}

@fragment
fn fragment(@builtin(position) pos:vec4f)->@location(0) vec4f{
    if lights.n_directional_lights==0u {discard;}
    let xy=vec2i(pos.xy);
    let data=textureLoad(deferred_prepass_texture,xy,0);
    if (data.w&0x05000000u)!=0x04000000u {discard;}
    let z=prepass_depth(pos,0u);
    if z<=0. {discard;}
    let pbr=pbr_input_from_deferred_gbuffer(vec4f(pos.xy,z,0.),data);
    let view_z=(view.view_from_world*pbr.world_position).z;
    let dist=-view_z;
    if dist<transition.x || dist>=transition.z {discard;}
    let value=reconstruct(xy-vec2i(view.main_pass_viewport.xy),dist);
    var before=1.;
    if dist<transition.y && (lights.directional_lights[0].flags&DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT)!=0u {
        before=fetch_directional_shadow(0u,pbr.world_position,pbr.world_normal,view_z,pos.xy);
    }
    let fade=smoothstep(transition.x,transition.y,dist)*(1.-smoothstep(transition.z*0.92,transition.z,dist));
    let delta=(value-before)*fade;
    if abs(delta)<0.0001 {discard;}
    var info:LightingInput;
    let material=pbr.material;
    let ndv=clamp(dot(pbr.N,pbr.V),0.0001,1.);
    info.layers[0].N=pbr.N;
    info.layers[0].R=reflect(-pbr.V,pbr.N);
    info.layers[0].NdotV=ndv;
    info.layers[0].perceptual_roughness=material.perceptual_roughness;
    info.layers[0].roughness=perceptualRoughnessToRoughness(material.perceptual_roughness);
    info.layers[1]=info.layers[0];
    info.layers[1].perceptual_roughness=material.clearcoat_perceptual_roughness;
    info.layers[1].roughness=perceptualRoughnessToRoughness(material.clearcoat_perceptual_roughness);
    info.clearcoat_strength=material.clearcoat;
    info.P=pbr.world_position.xyz;
    info.V=pbr.V;
    info.diffuse_color=material.base_color.rgb*(1.-material.metallic);
    info.metallic=material.metallic;
    info.F0_dielectric=calculate_F0_dielectric(material.reflectance);
    info.F0_metallic=material.base_color.rgb;
    info.F_ab=F_AB(material.perceptual_roughness,ndv);
    let lit=directional_light(0u,&info,true)*view.exposure;
    // Subtract the fog colour itself, keeping only attenuation of the sun.
    let with_sun=main_pass_post_lighting_processing(pbr,vec4f(lit,1.));
    let without=main_pass_post_lighting_processing(pbr,vec4f(0.,0.,0.,1.));
    return vec4f((with_sun.rgb-without.rgb)*delta,0.);
}
