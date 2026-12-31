struct Source {
    lower:vec3f,
    width:f32,
    dims:vec3u,
    count:u32,
    corner:vec3f,
    edge:f32,
    side:u32,
    start:u32,
    groups:u32,
    level:u32,
}
struct Pose {
    world:mat4x4f,
    size:vec4f,
}
struct Cell { index:u32, depth:f32 }
@group(0) @binding(0) var<uniform> src:Source;
@group(0) @binding(1) var<storage,read> cells:array<Cell>;
@group(0) @binding(2) var<storage,read> poses:array<Pose>;
@group(0) @binding(3) var<storage,read_write> grid:array<atomic<u32>>;

// Divide a coarse source cell before projecting it. For a subcell smaller than
// the target, its projected area sets its contribution to optical depth.
@compute @workgroup_size(64)
fn merge(@builtin(global_invocation_id) id:vec3u){
    let i=id.x+id.z*src.groups*64u;
    if i>=src.count {return;}
    let sample=cells[i];
    let s=sample.index;
    let c=vec3f(vec3u(s%src.dims.x,(s/src.dims.x)%src.dims.y,s/(src.dims.x*src.dims.y)));
    let pose=poses[id.y];
    let size=pose.size.xyz*src.width/src.edge;
    let steps=clamp(vec3u(ceil(size-0.15)),vec3u(1),vec3u(4));
    let weight=pose.size.w*src.width*src.width/(src.edge*src.edge);
    let units=u32(round(65536.*sample.depth*weight/f32(steps.x*steps.y*steps.z)));
    let n=src.side;
    for(var z=0u;z<steps.z;z++){
        for(var y=0u;y<steps.y;y++){
            for(var x=0u;x<steps.x;x++){
                let uv=(vec3f(vec3u(x,y,z))+0.5)/vec3f(steps);
                let world=(pose.world*vec4f(src.lower+(c+uv)*src.width,1.)).xyz;
                let q=vec3i(floor((world-src.corner)/src.edge));
                if all(q>=vec3i(0)) && all(q<vec3i(i32(n))){
                    let slot=src.level*n*n*n+u32(q.x)+n*(u32(q.y)+n*u32(q.z));
                    // Bound additions so many overlapping copies cannot wrap.
                    if atomicLoad(&grid[slot])<1048576u {
                        atomicAdd(&grid[slot],min(units,1048576u));
                    }
                }
            }
        }
    }
}
