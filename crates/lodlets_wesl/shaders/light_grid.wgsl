// Four nested camera boxes. Each vec4 is a minimum corner and a cell width.
struct LightBoxes {
    origin: array<vec4f,4>,
    side:u32,
}
@group(0) @binding(0) var<uniform> light_boxes: LightBoxes;
@group(0) @binding(1) var<storage,read> extinction:array<u32>;

struct LightPath {
    transmission:f32,
    half_distance:f32,
}

fn light_level(p:vec3f, diameter:f32)->u32{
    for(var i=0u;i<4u;i++){
        let box=light_boxes.origin[i];
        let q=p-box.xyz;
        if (i==3u || diameter<=box.w) && all(q>=vec3f(0.)) && all(q<vec3f(box.w*f32(light_boxes.side))) {
            return i;
        }
    }
    return 4u;
}

// Outside the last box there are no casters. Start in the volume.
// March in cell lengths, with a short final segment for a finite light.
fn light_path(origin:vec3f, direction:vec3f, distance:f32, spread:f32)->LightPath{
    let n=light_boxes.side;
    var t=0.;
    var optical=0.;
    var half_distance=distance;
    for(var step=0u;step<512u;step++){
        if t>=distance || optical>=6. { break; }
        let at=origin+t*direction;
        let level=light_level(at,t*spread);
        if level==4u { break; }
        let box=light_boxes.origin[level];
        let ds=min(distance-t,box.w);
        let q=clamp(vec3u((at+direction*(0.5*ds)-box.xyz)/box.w),vec3u(0),vec3u(n-1u));
        let slot=q.x+n*(q.y+n*(q.z+n*level));
        optical+=f32(extinction[slot])*(ds/box.w)/65536.;
        if optical>=0.693147 && half_distance==distance {half_distance=t+0.5*ds;}
        t+=ds;
    }
    return LightPath(exp(-optical),half_distance);
}
