// Bevy's G-buffer.
import lodlets::surface::Surface;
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
    return v.x|(v.y<<8u)|(v.z<<16u);
}
// The desktop deferred pass reads colour and roughness, glow, surface properties,
// then a 24-bit normal and the flags for receiving shadows.
fn gbuffer(color:vec3f, surface:Surface)->vec4u{
    let base=pack4x8unorm(vec4f(pow(color,vec3f(1./2.2)),surface.roughness));
    let props=properties(surface);
    return vec4u(base,pack_rgb9e5ufloat(surface.glow),props,oct(surface.normal)|(6u<<24u));
}
