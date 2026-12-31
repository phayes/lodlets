struct LightFrame {
    eye:vec3f, rays:u32,
    fog:vec3f, columns:u32,
    opacity:f32, mode:u32,
}
@group(0) @binding(6) var<uniform> settings:LightFrame;

struct Point { center:vec3f, radius:f32, power:vec3f, pad:f32 }
@group(0) @binding(7) var<storage,read> points:array<Point>;
@group(0) @binding(8) var<storage,read> tiles:array<u32>;

// The fog colour and scattering have already been added by deferred lighting.
fn transmission(p:vec3f)->vec3f{
    let d=distance(settings.eye,p);
    let f=settings.fog;
    var tr=vec3f(1.);
    if settings.mode==1u {
        tr=vec3f(saturate((f.y-d)/(f.y-f.x)));
    }else if settings.mode==2u {
        tr=exp(-d*f);
    }else if settings.mode==3u {
        let x=d*f.x;
        tr=vec3f(exp(-x*x));
    }
    return mix(vec3f(1.),tr,settings.opacity);
}

fn point_shadow(p:vec3f,normal:vec3f,lamp:u32)->f32{
    let h=width(p);
    let to=points[lamp].center-p;
    let start=p+normal*(0.66*h)+normalize(to)*(0.35*h);
    let ray=points[lamp].center-start;
    let len=length(ray);
    if len<h || dot(to,ray)<=0. {return 1.;}
    let tr=light_path(start,ray/len,len-0.22*h,0.).transmission;
    return tr*tr;
}

@fragment
fn lamps(@builtin(position) pos:vec4f)->@location(0) vec4f{
    let tile=(vec2u(pos.xy)-frame.viewport.xy)/32u;
    let t=tile.x+settings.columns*tile.y;
    let end=tiles[t+1u];
    if tiles[t]==end {discard;}
    let xy=vec2i(pos.xy);
    let z=textureLoad(depth,xy,0);
    if z==0. {discard;}
    let data=textureLoad(source,xy,0);
    if (data.w&0x01000000u)!=0u {discard;}
    let normal=surface_normal(data.w);
    let p=unproject(pos.xy,z);
    var sum=vec3f(0.);
    var best=vec2f(0.);
    var keep=vec2u(0u);
    var first=vec3f(0.);
    var second=vec3f(0.);
    for(var i=tiles[t];i<end;i++){
        let k=tiles[i];
        let point=points[k];
        let v=point.center-p;
        let d2=dot(v,v);
        let a=d2/(point.radius*point.radius);
        if a>=1. || d2<0.0001 {continue;}
        let falloff=1.-a*a;
        let direct=point.power*(max(dot(v,normal),0.)*inverseSqrt(d2)*falloff*falloff/max(d2,0.25));
        let score=dot(direct,vec3f(0.2126,0.7152,0.0722));
        sum+=direct;
        if score>best.x {
            best=vec2f(score,best.x);
            keep=vec2u(k,keep.x);
            second=first;
            first=direct;
        }else if score>best.y{
            best.y=score;
            keep.y=k;
            second=direct;
        }
    }
    if best.x<=0. {discard;}
    if (data.w&0x04000000u)!=0u {
        if settings.rays>0u {sum-=first*(1.-point_shadow(p,normal,keep.x));}
        if settings.rays>1u && best.y>0. {sum-=second*(1.-point_shadow(p,normal,keep.y));}
    }
    if settings.mode!=0u && (data.w&0x02000000u)!=0u {
        sum*=transmission(p);
    }
    return vec4f(diffuse(data)*max(sum,vec3f(0.)),0.);
}
