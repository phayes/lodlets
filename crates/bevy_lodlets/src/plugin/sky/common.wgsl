struct Frame {
    world_from_clip:mat4x4f,
    viewport:vec4u,
    low:vec3i,
    strength:f32,
}
@group(0) @binding(2) var<uniform> frame:Frame;

struct Probe { at:vec3i, count:u32, sky:f32, level:u32 }
const DIMS=vec3u(40,20,40);
const SPACING=2.;

fn slot(p:vec3i)->u32{
    let s=vec3i(DIMS);
    let q=vec3u(((p%s)+s)%s);
    return q.x+DIMS.x*(q.y+DIMS.y*q.z);
}
