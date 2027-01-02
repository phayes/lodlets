// Preserve the original colour when the app hasn't installed `LodColorPlugin`.
fn recolor(surface: LodSurface) -> vec3f {
    return surface.color;
}
