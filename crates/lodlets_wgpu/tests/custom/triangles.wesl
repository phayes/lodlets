// Store the first `custom` value in the red channel of the normal output, and the material's
// number in the green channel.
import lodlets::draw::meshlets::{Corner, corner, given_away, object_words, surface};

struct Output { @location(0) color: vec4f, @location(1) normal: vec4f, @location(2) motion: vec2f }

@vertex
fn vertex(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> Corner {
    return corner(instance, index);
}

@fragment
fn camera(in: Corner, @builtin(front_facing) front: bool) -> Output {
    let own = vec2f(f32(object_words(in).x), f32(surface(in, front).material));
    if given_away(in) { discard; }
    return Output(vec4f(0.), vec4f(own, 0., 255.) / 255., vec2f(0.));
}
