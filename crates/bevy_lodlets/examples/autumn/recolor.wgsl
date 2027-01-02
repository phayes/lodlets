// Apply autumn colour and snow to leaves. Preserve the colour of identifiable wood surfaces.

// Material ID assigned to "Leaf" in `main.rs`.
const AUTUMN_LEAF = 1u;

// `custom.x` selects the species. `custom.y` stores leaf brightness as the bits of an f32.
//
// In row zero of `lod_table`, x controls autumn colour and y controls snow cover, both from 0 to 1.
// Each following row holds one species' autumn tint.
fn recolor(surface: LodSurface) -> vec3f {
    // Treat the whole far mesh as foliage because leaves cover most of the visible surface.
    if surface.material != AUTUMN_LEAF && surface.material != LOD_MIXED { return surface.color; }

    let season = lod_table[0];
    let species = lod_table[1u + surface.custom.x].rgb;
    let bright = bitcast<f32>(surface.custom.y);
    let leaf = surface.color * bright * mix(vec3f(1.), species, season.x);

    // Give upward-facing surfaces more snow.
    let snow = season.y * smoothstep(0.1, 0.7, surface.normal.y);
    return mix(leaf, vec3f(0.85), snow);
}
