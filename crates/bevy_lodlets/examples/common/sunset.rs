//! The same moving low sun for short maps, full maps and both ray resolutions.
use bevy::{light::CascadeShadowConfigBuilder, prelude::*};
use bevy_lodlets::{LodLighting, LodSun};

pub const NEAR: f32 = 42.;
#[derive(Clone, Copy, PartialEq, clap::ValueEnum)]
pub enum Mode {
    Maps,
    Near,
    Full,
    Half,
}
impl Mode {
    pub fn rays(self) -> bool {
        matches!(self, Self::Full | Self::Half)
    }
}
fn direction(frame: u32) -> Vec3 {
    let a = frame as f32 * 0.013;
    Vec3::new(
        0.91 * a.cos(),
        0.24 + 0.09 * (a * 0.72).sin(),
        0.91 * a.sin(),
    )
    .normalize()
}

pub fn install(world: &mut World, camera: Entity, mode: Mode, far: f32) {
    let long = mode == Mode::Maps;
    let id = world
        .query_filtered::<Entity, With<DirectionalLight>>()
        .single(world)
        .unwrap();
    world.entity_mut(id).insert((
        DirectionalLight {
            illuminance: 35000.,
            color: Color::srgb(1., 0.67, 0.38),
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_translation(direction(0)).looking_at(Vec3::ZERO, Vec3::Y),
        CascadeShadowConfigBuilder {
            num_cascades: if long { 2 } else { 1 },
            minimum_distance: 0.08,
            first_cascade_far_bound: NEAR,
            maximum_distance: if long { far } else { NEAR },
            ..default()
        }
        .build(),
    ));
    if mode.rays() {
        world.get_mut::<LodLighting>(camera).unwrap().sun = Some(LodSun {
            direction: direction(0),
            near: NEAR,
            far,
            half_resolution: mode == Mode::Half,
        });
    }
}

pub fn step(world: &mut World, camera: Entity, frame: u32) {
    let d = direction(frame);
    for mut light in world
        .query_filtered::<&mut Transform, With<DirectionalLight>>()
        .iter_mut(world)
    {
        *light = Transform::from_translation(d).looking_at(Vec3::ZERO, Vec3::Y);
    }
    if let Some(mut settings) = world.get_mut::<LodLighting>(camera)
        && let Some(sun) = &mut settings.sun
    {
        sun.direction = d;
    }
}
