// One thread per source voxel. Place each source centre on the common grid.
// Weight the projected area by opacity, so gaps in a crown survive coarsening.
struct Grid { lower: vec3f, edge:f32, dims:vec3u, mode:u32 }
struct Model { grid:Grid, palette:array<u32,256> }
struct Object { world:mat4x4f, rotation:mat3x3f, size:vec4f }
struct Bin {
    mass:atomic<u32>, r:atomic<u32>, g:atomic<u32>, b:atomic<u32>,
    xx:atomic<u32>, yy:atomic<u32>, zz:atomic<u32>, finish:atomic<u32>
}
@group(0) @binding(0) var<uniform> dest: Grid;
@group(0) @binding(1) var<storage,read_write> bins:array<Bin>;
@group(0) @binding(2) var<storage,read> records:array<u32>;
@group(0) @binding(3) var<storage,read> instances:array<Object>;
@group(0) @binding(4) var<storage,read> model:Model;
@group(0) @binding(5) var<storage,read_write> output:array<u32>;
@group(0) @binding(6) var<storage,read_write> counter:atomic<u32>;
fn coords(i:u32,d:vec3u)->vec3u {
    return vec3u(i%d.x,(i/d.x)%d.y,i/(d.x*d.y));
}
fn index(p:vec3u,d:vec3u)->u32 { return p.x+d.x*(p.y+d.y*p.z); }
fn block_pos(q:u32, lane:u32, dims:vec3u)->vec3u {
    return 4u*coords(q,dims/4u)+coords(lane,vec3u(4u));
}
fn before(mask:u32,bit:u32)->u32 {
    return countOneBits(mask & ((1u<<bit)-1u));
}
@compute @workgroup_size(64)
fn splat(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32) {
    let q=id.x;
    let m=records[3u*q+lane/32u];
    let bit=lane%32u;
    if (m & (1u<<bit))==0u { return; }
    let rank=records[3u*q+2u]+before(m,bit)+select(0u,countOneBits(records[3u*q]),lane>=32u);
    let g=model.grid;
    let base=3u*(g.dims.x*g.dims.y*g.dims.z/64u)+(5u+g.mode)*rank;
    let obj=instances[id.y];
    let center=g.lower+(vec3f(block_pos(q,lane,g.dims))+0.5)*g.edge;
    let world=(obj.world*vec4f(center,1.)).xyz;
    let p=vec3i(floor((world-dest.lower)/dest.edge));
    if any(p<vec3i(0)) || any(vec3u(p)>=dest.dims) { return; }
    let at=index(vec3u(p),dest.dims);
    let colour=records[base];
    var rate=bitcast<f32>(records[base+4u]);
    if g.mode==1u {
        let rates=vec3f(unpack2x16float(records[base+4u]),unpack2x16float(records[base+5u]).x);
        rate=length(rates)*0.57735027;
    }
    let size=obj.size.x*g.edge/dest.edge;
    if rate<=0. {return;}
    let weight=max(1u,u32(round(1024.*size*size*(1.-exp(-rate*g.edge)))));
    let rgb=vec3u(round(unpack4x8unorm(colour).xyz*255.));
    let a=unpack2x16float(records[base+1u]);
    let b=unpack2x16float(records[base+2u]);
    let c=unpack2x16float(records[base+3u]);
    let f=obj.rotation*mat3x3f(vec3f(a,b.x),vec3f(0.,b.y,c.x),vec3f(0.,0.,c.y));
    let variance=f[0]*f[0]+f[1]*f[1]+f[2]*f[2];
    let axes=vec3u(round(variance*255./max(1e-7,dot(variance,vec3f(1.)))));
    atomicAdd(&bins[at].mass,weight);
    atomicAdd(&bins[at].r,weight*rgb.x);
    atomicAdd(&bins[at].g,weight*rgb.y);
    atomicAdd(&bins[at].b,weight*rgb.z);
    atomicAdd(&bins[at].xx,weight*axes.x);
    atomicAdd(&bins[at].yy,weight*axes.y);
    atomicAdd(&bins[at].zz,weight*axes.z);
    atomicMax(&bins[at].finish,(weight<<8u)|model.palette[colour>>24u]);
}
var<workgroup> bits:array<atomic<u32>,2>;
var<workgroup> start:u32;
@compute @workgroup_size(64)
fn pack(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32) {
    let q=id.x;
    let p=block_pos(q,lane,dest.dims);
    let at=index(p,dest.dims);
    let m=atomicLoad(&bins[at].mass);
    let half=lane/32u;
    let b=lane%32u;
    if m>0u {atomicOr(&bits[half],1u<<b);}
    workgroupBarrier();
    let lo=atomicLoad(&bits[0]);
    let hi=atomicLoad(&bits[1]);
    let base=4u+3u*q;
    let payload=4u+3u*(dest.dims.x*dest.dims.y*dest.dims.z/64u);
    if lane==0u {
        let count=countOneBits(lo)+countOneBits(hi);
        if count>0u {start=atomicAdd(&counter,count);}
        output[base]=lo;
        output[base+1u]=hi;
        output[base+2u]=start;
        if q==0u {
            output[0]=520u;
            output[1]=bitcast<u32>(8./(255.*dest.edge));
            output[2]=payload;
            output[3]=0u;
        }
    }
    workgroupBarrier();
    if m==0u { return; }
    let rank=start+before(select(lo,hi,half==1u),b)+select(0u,countOneBits(lo),half==1u);
    let i=payload+2u*rank;
    let scale=1./(255.*f32(m));
    let rgb=vec3f(vec3u(atomicLoad(&bins[at].r),atomicLoad(&bins[at].g),atomicLoad(&bins[at].b)))*scale;
    let axes=sqrt(vec3f(vec3u(atomicLoad(&bins[at].xx),atomicLoad(&bins[at].yy),atomicLoad(&bins[at].zz)))*scale);
    let material=atomicLoad(&bins[at].finish)&255u;
    // Convert average projected coverage to an optical depth per destination cell.
    let opacity=min(f32(m)/1024.,0.99966);
    let tau=max(1./255.,-log(1.-opacity)/8.);
    output[i]=pack4x8unorm(vec4f(select(rgb,vec3f(0.95,0.32,0.10),dest.mode!=0u),0.))|(material<<24u);
    output[i+1u]=pack4x8unorm(vec4f(axes,tau));
}
