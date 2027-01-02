import lodlets::draw::voxlets::object_words;
// Store the first `custom` value in the red channel of the normal output, and the material's
// number in the green channel.
// Set blue to distinguish voxel pixels from triangle pixels.
import lodlets::draw::voxlets::{Box, box_corner, camera_hit, shadow_hit};

struct Output {
    @location(0) color: vec4f,
    @location(1) normal: vec4f,
    @location(2) motion: vec2f,
    @builtin(frag_depth) depth: f32,
}

@vertex
fn vertex(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> Box {
    return box_corner(instance, index);
}

@fragment
fn camera(in: Box) -> Output {
    let hit = camera_hit(in, 0.);
    let own = vec2f(f32(object_words(in).x), f32(hit.surface.material));
    return Output(vec4f(0.), vec4f(own, 255., 255.) / 255., vec2f(0.), hit.depth);
}

// The object with the number 1 casts no shadow.
@fragment
fn shadow(in: Box) -> @builtin(frag_depth) f32 {
    if object_words(in).x == 1u { discard; }
    return shadow_hit(in);
}
