// Bevy's G-buffer.
import lodlets::surface::Surface;
import package::transmission::{encode_transmission, LEAF_PASS};
import nibe_gpu::encoding::texture_format::pack_rgb9e5ufloat;

// Locations match the order of Bevy's G-buffer targets.
struct Output {
    @location(2) g: vec4u,
    @location(3) route: u32,
    @location(0) normal: vec4f,
    @location(1) motion: vec2f,
}
// The same, for a shader that chooses its own depth.
struct DepthOutput {
    @builtin(frag_depth) z:f32, @location(2) g:vec4u,
    @location(3) route:u32, @location(0) n:vec4f, @location(1) motion:vec2f,
}

// Encode a surface normal in the two 12-bit components Bevy expects for deferred lighting.
fn oct(n:vec3f)->u32{
    let a=n.xy/dot(abs(n),vec3f(1.));
    let b=(1.-abs(a.yx))*select(vec2f(-1.),vec2f(1.),a>=vec2f(0.));
    let v=vec2u(round((select(a,b,n.z<0.)*0.5+0.5)*4095.));
    return v.x|(v.y<<12u);
}
// Use Bevy's conversion to bytes, including its rounding at half steps.
fn properties(surface:Surface)->u32 {
    let channels=vec3f(surface.reflectance,surface.metallic,surface.occlusion);
    let v=vec3u(saturate(channels)*255.+0.5);
    let strength=u32(round(saturate(surface.clearcoat)*15.));
    let roughness=u32(round(clamp(surface.clearcoat_roughness,0.,0.5)*30.));
    return v.x|(v.y<<8u)|(v.z<<16u)|(strength<<24u)|(roughness<<28u);
}
// The desktop deferred pass reads colour and roughness, glow, surface properties,
// then a 24-bit normal and the flags for receiving shadows.
fn lighting_id(surface: Surface) -> u32 {
    return select(1u, LEAF_PASS, surface.diffuse_transmission > 0. && !surface.unlit);
}
fn gbuffer(color:vec3f, surface:Surface)->vec4u{
    let lit=select(pow(color,vec3f(1./2.2)),vec3f(0.),surface.unlit);
    let base=pack4x8unorm(vec4f(lit,surface.roughness));
    let glow=select(surface.glow,color,surface.unlit);
    let flags=6u|u32(surface.unlit);
    let words=vec4u(base,pack_rgb9e5ufloat(glow),properties(surface),oct(surface.normal)|(flags<<24u));
    if lighting_id(surface)==LEAF_PASS {
        return encode_transmission(words, surface.diffuse_transmission, surface.transmission_color);
    }
    return words;
}
