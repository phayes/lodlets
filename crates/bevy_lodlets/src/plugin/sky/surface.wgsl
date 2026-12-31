fn surface_normal(word:u32)->vec3f{
    let oct=vec2f(vec2u(word,word>>12u)&vec2u(4095u))*(2./4095.)-1.;
    var n=vec3f(oct,1.-abs(oct.x)-abs(oct.y));
    let t=saturate(-n.z);
    n.x+=select(t,-t,n.x>=0.);
    n.y+=select(t,-t,n.y>=0.);
    return normalize(n);
}

fn diffuse(data:vec4u)->vec3f{
    let c=pow(unpack4x8unorm(data.x).rgb,vec3f(2.2));
    return c*(1.-unpack4x8unorm(data.z).y);
}

fn width(p:vec3f)->f32{
    let i=light_level(p,0.);
    return light_boxes.origin[min(i,3u)].w;
}
