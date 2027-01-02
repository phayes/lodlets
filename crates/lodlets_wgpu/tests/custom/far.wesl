// Store two of the `custom` values of a far mesh in the red and green channels of the normal
// output. Set blue if the material says that it's a blend.
import lodlets::draw::far::{FarCorner, far_corner, far_surface, object_words};
import lodlets::surface::MIXED;

struct Output { @location(0) color: vec4f, @location(1) normal: vec4f, @location(2) motion: vec2f }

@vertex
fn vertex(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> FarCorner {
    return far_corner(instance, index);
}

@fragment
fn camera(in: FarCorner) -> Output {
    let mixed = select(0., 255., far_surface(in).material == MIXED);
    let own = vec2f(object_words(in).xw);
    return Output(vec4f(0.), vec4f(own, mixed, 255.) / 255., vec2f(0.));
}
