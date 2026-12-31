// A detail drawn by the example's custom meshlet shader.
struct Leaf {
    // How much lighter the vein is than the rest of the leaf.
    vein: f32,
}

@group(3) @binding(0) var<uniform> leaf: Leaf;
