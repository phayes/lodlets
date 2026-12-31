struct Sun {
    direction:vec3f, begin:f32,
    eye:vec3f, stop:f32,
    forward:vec3f, stride:u32,
}
@group(0) @binding(6) var<uniform> sun:Sun;
@group(0) @binding(7) var solar:texture_storage_2d<rgba16float,write>;

// Store linear depth for rejection across silhouette edges during reconstruction.
@compute @workgroup_size(8,8)
fn sunlight(@builtin(global_invocation_id) id:vec3u){
    let extent=(frame.viewport.zw+sun.stride-1u)/sun.stride;
    if any(id.xy>=extent){return;}
    let xy=frame.viewport.xy+min(id.xy*sun.stride,frame.viewport.zw-1u);
    var result=vec4f(1.,0.,0.,0.);
    let z=textureLoad(depth,xy,0);
    if z>0. {
        let p=unproject(vec2f(xy)+0.5,z);
        let dist=dot(p-sun.eye,sun.forward);
        let flags=textureLoad(source,xy,0).w;
        if dist>=sun.begin && dist<sun.stop && (flags&0x05000000u)==0x04000000u {
            let n=surface_normal(flags);
            if dot(n,sun.direction)>0. {
                let h=width(p);
                let start=p+h*(0.58*n+0.44*sun.direction);
                let tr=light_path(start,sun.direction,96.,0.024).transmission;
                result.x=tr*tr;
            }
            result.y=dist;
        }
    }
    textureStore(solar,id.xy,result);
}
