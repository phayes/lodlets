@group(0) @binding(3) var<storage,read_write> probes:array<Probe>;

@compute @workgroup_size(4,4,4)
fn gather(@builtin(global_invocation_id) id:vec3u){
    let at=frame.low+vec3i(id);
    let i=slot(at);
    var sample=probes[i];
    let p=vec3f(at)*SPACING;
    let level=light_level(p,0.);
    if any(sample.at!=at) || level<sample.level {sample=Probe(at,0u,0.,level);}
    if sample.count>=64u {return;}
    var sum=0.;
    for(var j=0u;j<8u;j++){
        let k=f32(sample.count/8u+j*8u);
        let h=(k+0.5)/64.;
        let a=f32(j)*2.3999632+f32(sample.count/8u)*3.883222;
        let r=sqrt(1.-h*h);
        let dir=vec3f(cos(a)*r,h,sin(a)*r);
        sum+=light_path(p,dir,56.,0.055).transmission;
    }
    sample.sky+=sum;
    sample.count+=8u;
    probes[i]=sample;
}
