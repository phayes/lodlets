use super::*;

/// Two adjacent cards with a crisp boundary at a stratum edge.
pub fn verify_finishes(mut level: impl FnMut(&Prepared, Grid, Settings) -> Level) {
    for (width, boost, dim, want) in [
        (0.5, 1., 0, 0), // tied
        (0.5, 2., 0, 1),
        (0.875, 1., 0, 0),
        (0.875, 7., 0, 0), // tied after weighting
        (0.875, 20., 0, 1),
        (0.875, 20., 2, 2), // a dimmer version of the second finish
    ] {
        let mut scene = cards(true, false);
        for (i, mesh) in scene.meshes.iter_mut().enumerate() {
            let mut m = Material::opaque(if i == 0 { Vec3::X } else { Vec3::Y });
            m.vote.priority = if i == 0 { 1. } else { boost };
            m.vote.dim = if i == 0 { 0 } else { dim };
            scene.materials[i] = m;
            for v in &mut mesh.vertices {
                v.position.z = 0.5;
                v.position.x = if i == 0 {
                    width * v.uv.x
                } else {
                    width + (1. - width) * v.uv.x
                };
            }
        }
        let scene = scene.prepare().unwrap();
        let opts = Settings {
            samples: 8,
            ..settings()
        };
        let result = level(&scene, grid(), opts);
        let [red, green, blue, finish] = result.record(UVec3::ZERO).unwrap()[0].to_le_bytes();
        assert_eq!(finish, want, "width {width}, priority {boost}, dim {dim}");
        assert_eq!(blue, 0);
        assert!(red.abs_diff((width * 255.).round() as u8) <= 1);
        assert!(green.abs_diff(((1. - width) * 255.).round() as u8) <= 1);
    }
}
