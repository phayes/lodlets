// Surface data passed to `recolor` for each pixel.
struct LodSurface {
    // Linear RGB colour before lighting.
    color: vec3f,
    // Position in the world.
    world: vec3f,
    // Unit vector pointing out from the surface in world coordinates.
    normal: vec3f,
    // Custom values for this copy or the shared values for a combined mesh.
    custom: vec4u,
    // Material ID from `LodColorPlugin::with_material`, 0 if unassigned, or `LOD_MIXED` for far
    // meshes.
    material: u32,
}
