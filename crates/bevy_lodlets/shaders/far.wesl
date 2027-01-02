// Draw far meshes into Bevy's G-buffer.
import package::bevy::{Output, gbuffer, lighting_id};
import lodlets::draw::far::{FarCorner, far_corner, far_motion, far_surface};
import lodlets::layout::fetch::batch;
@if(recolor) import lodlets::draw::far::object_words;
@if(recolor) import lodlets::layout::drawing::PAINTED;

@vertex
fn corner(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> FarCorner {
    return far_corner(instance, index);
}

@fragment
fn far(in: FarCorner) -> Output {
    let own = far_surface(in);
    let n = own.normal;
    @if(!recolor)
    let color = own.color;
    @if(recolor)
    var color = own.color;
    @if(recolor)
    if (batch.flags & PAINTED) == 0u {
        // Use the same colour function as voxels, with one set of custom values for the whole mesh.
        color = max(recolor(LodSurface(
            color, in.world, n, object_words(in), own.material)), vec3f());
    }
    return Output(gbuffer(color, own), lighting_id(own), vec4f(n * 0.5 + 0.5, 1.), far_motion(in));
}
