//! Night lighting and the path into the valley.
use super::*;
use bevy::light::Skybox;
use bevy_lodlets::{LodLighting, LodPointLight};
use lodlets::{
    lighting::{Field, LightCopy, Sample},
    voxels::Grid,
};
use lodlets_wgpu::lighting::LightScene;

#[derive(Clone, Copy, PartialEq, clap::ValueEnum)]
pub(super) enum Night {
    Fire,
    Town,
}

fn focus() -> Vec3 {
    Vec3::new(0., terrain::height(0., 54.) + 1.45, -54.)
}
pub(super) fn approach(t: f32) -> Transform {
    let p = focus();
    let eye = p + Vec3::new(4. + 6. * t, 44. - 41. * t, 36. - 29. * t);
    Transform::from_translation(eye).looking_at(p, Vec3::Y)
}

// Closed ground below the visible surface, contributed by the application.
fn ground() -> Result<LightCopy> {
    let mut fields = vec![];
    for edge in [0.5, 1., 2., 4.] {
        let grid = Grid::covering(Vec3::new(-88., -20., -144.), Vec3::new(88., 68., 8.), edge)?;
        let mut cells = vec![];
        let d = grid.dims;
        for z in 0..d.z {
            for x in 0..d.x {
                let c = grid.lower + (Vec3::new(x as f32, 0., z as f32) + 0.5) * edge;
                let top = ((terrain::height(c.x, -c.z) - grid.lower.y) / edge).floor() as u32;
                for y in top.saturating_sub(3)..top.saturating_sub(1).min(d.y) {
                    cells.push(Sample {
                        index: x + d.x * (y + d.y * z),
                        depth: 12.,
                    });
                }
            }
        }
        cells.sort_unstable_by_key(|c| c.index);
        fields.push(Field::new(grid, cells)?);
    }
    LightCopy::new(fields)
}

pub(super) fn clear(trees: &mut Vec<stand::Placement>, mode: Night) {
    trees.retain(|p| {
        let inside = (p.x.abs() < 37.) && ((p.s - 54.).abs() < 37.);
        match mode {
            Night::Fire => {
                p.x.hypot(p.s - 54.) >= 8.
                    && !(p.s < 54. && p.s > 29. && (p.x - 0.31 * (54. - p.s)).abs() < 6.5)
            }
            Night::Town => !inside,
        }
    });
    if mode == Night::Fire {
        for (i, (x, s)) in [
            (-5., 50.),
            (-7., 55.),
            (-3., 60.),
            (5., 57.),
            (7.5, 52.),
            (0., 46.),
        ]
        .into_iter()
        .enumerate()
        {
            trees.push(stand::Placement {
                x,
                s,
                scale: 0.4 + (i % 3) as f32 * 0.06,
                pine: false,
                yaw: 1.77 * i as f32,
            });
        }
    }
}
fn box_copy() -> Result<LightCopy> {
    let grid = Grid {
        lower: Vec3::splat(-2.),
        edge: 0.5,
        dims: UVec3::splat(8),
    };
    let cells = (0..grid.cells())
        .map(|index| Sample { index, depth: 8. })
        .collect();
    LightCopy::new(vec![Field::new(grid, cells)?])
}

pub(super) fn night(
    world: &mut World,
    camera: Entity,
    mode: Night,
    scene: &mut LightScene,
) -> Result<Vec<LodPointLight>> {
    scene.add(ground()?.into(), [Mat4::IDENTITY])?;
    let mut ambient = world.resource_mut::<GlobalAmbientLight>();
    ambient.brightness = 630.;
    ambient.color = Color::srgb(0.52, 0.66, 1.);
    for mut sun in world.query::<&mut DirectionalLight>().iter_mut(world) {
        sun.illuminance = 3600.;
        sun.color = Color::srgb(0.46, 0.68, 1.);
    }
    world.get_mut::<Skybox>(camera).unwrap().brightness = 330.;
    world.get_mut::<DistanceFog>(camera).unwrap().color = Color::srgba(0.035, 0.062, 0.14, 0.8);
    let mesh = world.resource_mut::<Assets<Mesh>>().add(Sphere::new(1.));
    let fire = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            emissive: LinearRgba::rgb(240000., 24500., 1900.),
            ..default()
        });
    let cube = world
        .resource_mut::<Assets<Mesh>>()
        .add(Cuboid::from_length(4.));
    let wall = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::srgb(0.58, 0.43, 0.32),
            perceptual_roughness: 1.,
            ..default()
        });
    let mut points = vec![];
    let mut buildings = vec![];
    for i in 0..if mode == Night::Fire { 1 } else { 100 } {
        let (position, radius, power, size) = if mode == Night::Fire {
            (focus(), 16., 100., 0.36)
        } else {
            let x = (i % 10) as f32 * 7. - 31.5;
            let s = (i / 10) as f32 * 7. + 22.5;
            let center = Vec3::new(x, terrain::height(x, s) + 2.6, -s);
            if (i % 10 + i / 10) % 2 == 0 {
                let x = x + 3.5;
                let s = s + 3.5;
                let pose = Transform::from_xyz(x, terrain::height(x, s) + 1., -s)
                    .with_scale(Vec3::new(1., 1. + 0.32 * (i % 4) as f32, 1.));
                world.spawn((Mesh3d(cube.clone()), MeshMaterial3d(wall.clone()), pose));
                buildings.push(pose.to_matrix());
            }
            (center, 12., 12., 0.14)
        };
        if mode == Night::Fire {
            let base = position - Vec3::Y * 1.45;
            let wood = world
                .resource_mut::<Assets<StandardMaterial>>()
                .add(StandardMaterial {
                    base_color: Color::srgb(0.14, 0.047, 0.021),
                    ..default()
                });
            let cone = world
                .resource_mut::<Assets<Mesh>>()
                .add(Cone::new(0.29, 1.));
            for n in 0..9 {
                let a = n as f32 * 2.3999632;
                let v = Vec3::new(a.sin(), 0., a.cos());
                let height = 0.73 + 0.9 * (1. - n as f32 / 9.);
                world.spawn((
                    Mesh3d(cone.clone()),
                    MeshMaterial3d(fire.clone()),
                    Transform::from_translation(
                        base + v * 0.041 * n as f32 + Vec3::Y * (height * 0.5 + 0.12),
                    )
                    .with_rotation(Quat::from_rotation_z(a.sin() * 0.25))
                    .with_scale(Vec3::new(1., height, 1.)),
                ));
                world.spawn((
                    Mesh3d(cube.clone()),
                    MeshMaterial3d(wood.clone()),
                    Transform::from_translation(base + v * 0.51 + Vec3::Y * 0.14)
                        .with_scale(Vec3::new(0.055, 0.063, 0.24))
                        .with_rotation(Quat::from_rotation_y(a) * Quat::from_rotation_x(0.22)),
                ));
            }
        } else {
            world.spawn((
                Mesh3d(mesh.clone()),
                MeshMaterial3d(fire.clone()),
                Transform::from_translation(position).with_scale(Vec3::new(
                    size,
                    1.65 * size,
                    size,
                )),
            ));
        }
        points.push(LodPointLight {
            position,
            radius,
            power: Vec3::new(1., 0.32, 0.085) * power,
        });
    }
    if !buildings.is_empty() {
        scene.add(box_copy()?.into(), buildings)?;
    }
    Ok(points)
}

pub(super) fn flicker(
    frame: Res<bevy::diagnostic::FrameCount>,
    controls: Option<Res<compare::Controls>>,
    mut views: Query<&mut LodLighting>,
) {
    for mut v in &mut views {
        if v.points.len() == 1 {
            let t = controls.as_ref().map_or(frame.0, |c| c.frame) as f32;
            let p = &mut v.points[0];
            p.power = Vec3::new(1., 0.32, 0.085)
                * (100. + 16. * (t * 0.315).sin() + 8. * (t * 0.93).cos());
            p.position =
                focus() + Vec3::new((t * 0.54).sin(), (t * 0.35).cos(), (t * 0.72).sin()) * 0.12;
        }
    }
}
