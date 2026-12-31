// Draw meshlets into Bevy's G-buffer with a plain matte surface.
import package::bevy::{Output, gbuffer};
import lodlets::surface::{Surface, matte};
import lodlets::draw::meshlets::{
    Corner, ShadowCorner, casts_no_shadow, clamped_shadow_corner, corner, given_away, is_hole, motion,
    plain_normal, shadow_corner, surface,
};
import lodlets::layout::fetch::batch;
import lodlets::layout::drawing::WIREFRAME;

@vertex
fn camera_corner(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> Corner {
    var v = corner(instance, index);
    if (batch.flags & WIREFRAME) != 0u {
        v.color = select(vec3f(0.), vec3f(1.), vec3u(index % 3u) == vec3u(0u, 1u, 2u));
    }
    return v;
}

@vertex
fn shadow_only(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> ShadowCorner {
    return shadow_corner(instance, index);
}

// Pair this with `shadow_depth` on GPUs that always clip triangles at the near plane.
@vertex
fn shadow_clamped(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> ShadowCorner {
    return clamped_shadow_corner(instance, index);
}

// Solid surfaces allow an early depth check to skip hidden pixels.
@fragment
fn camera(in: Corner, @builtin(front_facing) front: bool) -> Output {
    return output(in, front, shade(in, front));
}

@fragment
fn camera_holes(in: Corner, @builtin(front_facing) front: bool) -> Output {
    let own = shade(in, front);
    if is_hole(own.alpha) || given_away(in) { discard; }
    return output(in, front, own);
}

// Compute derivatives before any pixel can discard. In wire mode the vertex
// colour carries the distances from all three edges in barycentric coordinates.
fn shade(in: Corner, front: bool) -> Surface {
    var own = surface(in, front);
    if (batch.flags & WIREFRAME) != 0u {
        let width = max(fwidth(in.color), vec3f(0.000001));
        let fill = smoothstep(vec3f(0.2), vec3f(1.1), in.color / width);
        own.color = mix(vec3f(0.015, 0.032, 0.045), vec3f(0.64, 0.76, 0.80), min(fill.x, min(fill.y, fill.z)));
    }
    return own;
}

fn output(in: Corner, front: bool, own: Surface) -> Output {
    // Ambient occlusion uses the original surface normal without normal map detail.
    let plain = plain_normal(in, front);
    return Output(gbuffer(own.color, matte(own.color, own.normal)), 1u, vec4f(plain * 0.5 + 0.5, 1.), motion(in));
}

@fragment
fn shadow_holes(in: ShadowCorner) {
    if casts_no_shadow(in) { discard; }
}

@fragment
fn shadow_depth(in: ShadowCorner) -> @builtin(frag_depth) f32 {
    if casts_no_shadow(in) { discard; }
    return in.depth;
}
