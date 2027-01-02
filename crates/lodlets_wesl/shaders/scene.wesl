// What all views read about an object.
public struct Row {
    // Transforms from object space to world space and back.
    world:mat4x4f, inverse:mat4x4f,
    // First three rows of the previous frame's `world` matrix. See `previous_world`.
    previous:mat3x4f,
    // `custom` holds the object's four app-defined unsigned integers. `seed` varies the
    // pattern of missing pixels. `place` is where views remember the voxel size of the first part.
    custom:vec4u, seed:u32, place:u32,
}
// Returns the previous frame's transform from object to world coordinates.
public fn previous_world(object:Row)->mat4x4f {
    let m=transpose(object.previous);
    return mat4x4f(vec4f(m[0],0.),vec4f(m[1],0.),vec4f(m[2],0.),vec4f(m[3],1.));
}
// One box of voxels in one view.
public struct Instance {
    // `object` indexes the row for the object that owns these voxels.
    model:mat4x4f, inv:mat4x4f, old:mat3x4f, shift:u32, nearest:f32, object:u32, unused:u32,
    rect:vec4f, lower:vec3f, edge:f32, dims:vec3u, flags:u32,
    // Set `field` to the start of this instance's voxel data in the buffer, in 32-bit words.
    // Use `pack_margins` to tell rays how much empty space to skip at the edges of the grid.
    // Set `margins` to zero to search the entire grid.
    seed:u32, field:u32, margins:vec2u,
}
const MOST_MARGIN:u32=1023u;
// For each axis, pass the number of empty cells at the low end (`below`) and high end (`above`).
// Each count is capped at 1023. Rays still check any empty cells beyond that limit.
public fn pack_margins(below:vec3u,above:vec3u)->vec2u {
    let a=min(below,vec3u(MOST_MARGIN));
    let b=min(above,vec3u(MOST_MARGIN));
    return vec2u(a.x|(a.y<<10u)|(a.z<<20u),b.x|(b.y<<10u)|(b.z<<20u));
}
// Minimum and maximum corners of a box, measured in object units from `Instance.lower`.
public struct Extent { low:vec3f, high:vec3f }
// Return the box left after removing the empty margins from all six sides of the grid.
public fn extent(item:Instance)->Extent {
    let below=(item.margins.xxx>>vec3u(0u,10u,20u))&vec3u(MOST_MARGIN);
    let above=(item.margins.yyy>>vec3u(0u,10u,20u))&vec3u(MOST_MARGIN);
    return Extent(item.edge*vec3f(below),item.edge*vec3f(item.dims-above));
}
// Set in an instance's flags to show its voxels in `VOXEL_PAINT`.
public const PAINTED_VOXELS:u32=2u;
// Set this flag to draw the samples left over after another set of voxels takes its share.
public const REST:u32=4u;
// Marks a shadow map instance. Its rays can start on the light side of the near plane.
public const CASTS:u32=8u;
// Optimise for rays that usually stop at the first voxel. This hint leaves the image unchanged.
public const SOLID:u32=16u;
// Camera shaders can show voxel boundaries.
public const WIREFRAME:u32=32u;
// Give each part a distinct pattern during the switch to voxels.
public fn part_seed(seed:u32,part:u32)->u32 { return seed^(part*0x9e3779b9u); }
// Use a different multiplier so equal part and placement indices don't cancel out.
public fn placement_seed(seed:u32,placement:u32)->u32 { return seed^(placement*0x85ebca6bu); }
// Match the far mesh's pixel pattern in `owns`. Must agree with `far_seed` in `rules.rs`.
public fn far_seed(seed:u32,tag:u32)->u32 {
    let high=(seed*0x9e3779b9u)>>16u;
    return (high<<16u)|(high^((tag>>1u)&32767u));
}
// Match the pixel pattern of `leader` in `owns` but sample each part independently.
public fn follow(seed:u32,leader:u32)->u32 { return far_seed(seed,(leader^(leader>>16u))<<1u); }
