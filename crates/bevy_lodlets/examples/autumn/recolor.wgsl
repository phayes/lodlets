// Gives leaves their autumn colours and covers them with snow. Trunks stay as they are.

// The number that the example gives to the material "Leaf".
const AUTUMN_LEAF = 1u;

// `custom` holds the tree's species and the brightness of its leaves.
//
// The first row of `lod_table` holds the amounts of autumn and snow, from 0 to 1. Each species
// has one of the rows after it, which says how autumn changes the colour of its leaves.
fn recolor(surface: LodSurface) -> vec3f {
    // Far meshes blend wood and leaves, but most of what you see there is leaves.
    if surface.material != AUTUMN_LEAF && surface.material != LOD_MIXED { return surface.color; }

    let season = lod_table[0];
    let species = lod_table[1u + surface.custom.x].rgb;
    let bright = bitcast<f32>(surface.custom.y);
    let leaf = surface.color * bright * mix(vec3f(1.), species, season.x);

    // Snow lies on what faces up.
    let snow = season.y * smoothstep(0.1, 0.7, surface.normal.y);
    return mix(leaf, vec3f(0.85), snow);
}
