// What this app stores for every pixel, before `light.wgsl` lights it.
import lodlets::surface::Surface;

struct Output {
    // Colour, then roughness.
    @location(0) color: vec4f,
    // Normal, then how much light shines through from behind.
    @location(1) normal: vec4f,
    // How far the point moved across the image, for temporal anti-aliasing or motion blur.
    @location(2) motion: vec2f,
}

fn store(own: Surface, motion: vec2f) -> Output {
    // This renderer has one channel for transmitted light, just like far meshes.
    let thin = own.diffuse_transmission * dot(own.transmission_color, vec3f(0.2126, 0.7152, 0.0722));
    return Output(vec4f(own.color, own.roughness), vec4f(0.5 * own.normal + 0.5, thin), motion);
}
