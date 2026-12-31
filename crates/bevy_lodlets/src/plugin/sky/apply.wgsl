@group(0) @binding(3) var<storage,read> probes:array<Probe>;

fn visibility(p:vec3f)->f32{
    let q=(p+vec3f(0.,1.15,0.))/SPACING;
    let cell=vec3i(floor(q));
    let local=cell-frame.low;
    if any(local<vec3i(0)) || any(local>=vec3i(DIMS)-1){return 1.;}
    var value=0.;
    for(var i=0u;i<8u;i++){
        let bit=vec3u(i,i>>1u,i>>2u)&vec3u(1u);
        let probe=probes[slot(cell+vec3i(bit))];
        let w=select(1.-fract(q),fract(q),bit==vec3u(1));
        value+=probe.sky/f32(max(probe.count,1u))*w.x*w.y*w.z;
    }
    let a=q-vec3f(frame.low);
    let dist=min(a,vec3f(DIMS)-1.-a);
    let fade=smoothstep(0.,3.,min(min(dist.x,dist.y),dist.z));
    return mix(1.,value,fade*frame.strength);
}

@fragment
fn shade(@builtin(position) pos:vec4f)->@location(0) vec4u{
    let xy=vec2i(pos.xy);
    var data=textureLoad(source,xy,0);
    let z=textureLoad(depth,xy,0);
    if z>0. && (data.w&0x01000000u)==0u {
        let ao=f32((data.z>>16u)&255u);
        let k=u32(round(ao*saturate(visibility(unproject(pos.xy,z)))));
        data.z=(data.z&0xff00ffffu)|(k<<16u);
    }
    return data;
}
@fragment
fn restore(@builtin(position) pos:vec4f)->@location(0) vec4u{
    return textureLoad(source,vec2i(pos.xy),0);
}
