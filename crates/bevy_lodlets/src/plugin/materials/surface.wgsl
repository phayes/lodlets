// What an app's `recolor` function gets for each pixel.
struct LodSurface {
    // Linear colour without light.
    color: vec3f,
    // Position in the world.
    world: vec3f,
    // Direction that the surface faces, with a length of one.
    normal: vec3f,
    // The copy's `LodModel::custom`.
    custom: vec4u,
    // The number from `LodColorPlugin::with_material`, 0 for other materials, or `LOD_MIXED`.
    material: u32,
}
