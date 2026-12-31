@group(0) @binding(4) var source:texture_2d<u32>;
@group(0) @binding(5) var depth:texture_depth_2d;

@vertex
fn triangle(@builtin(vertex_index) v:u32)->@builtin(position) vec4f{
    return vec4f(vec2f(f32((v<<1u)&2u),f32(v&2u))*2.-1.,0.,1.);
}

fn unproject(p:vec2f,z:f32)->vec3f{
    let uv=(p-vec2f(frame.viewport.xy))/vec2f(frame.viewport.zw);
    let h=frame.world_from_clip*vec4f(uv*vec2f(2.,-2.)+vec2f(-1.,1.),z,1.);
    return h.xyz/h.w;
}
