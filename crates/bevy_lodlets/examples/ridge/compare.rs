//! Live comparisons keep the camera, light direction and light sources in place.
use super::{Args, Walk, sunset};
use bevy::{
    feathers::{controls::FeathersCheckbox, display::caption},
    light::CascadeShadowConfig,
    prelude::*,
    ui::Checked,
    ui_widgets::ValueChange,
};
use bevy_lodlets::{LodLighting, LodSun};

#[derive(Resource)]
pub(super) struct Controls {
    sky: f32,
    point_rays: u32,
    sunset: Option<sunset::Mode>,
    pub frame: u32,
}

impl Controls {
    pub fn new(args: &Args) -> Self {
        Self {
            sky: if args.sky_strength > 0. {
                args.sky_strength
            } else {
                0.68
            },
            point_rays: if args.point_rays == 0 {
                2
            } else {
                args.point_rays
            },
            sunset: args.sunset,
            frame: 0,
        }
    }
}

/// Animation continues from the held frame when the viewer resumes.
pub(super) fn tick(walk: Res<Walk>, mut controls: ResMut<Controls>) {
    if !walk.paused {
        controls.frame = controls.frame.wrapping_add(1);
    }
}

#[derive(Component, Clone, Copy, Default)]
pub(super) enum Effect {
    #[default]
    Sky,
    Shadows,
}

impl Effect {
    fn enabled(self, light: &LodLighting) -> bool {
        match self {
            Self::Sky => light.sky > 0.,
            Self::Shadows if light.points.is_empty() => light.sun.is_some(),
            Self::Shadows => light.point_rays > 0,
        }
    }
}

fn checkbox(effect: Effect, name: &'static str) -> impl Scene {
    bsn! {
        @FeathersCheckbox {
            @caption: bsn! { @caption(name) }
        }
        AccessibleLabel(name)
        ~{effect}
        on(change)
    }
}

pub(super) fn row() -> impl Scene {
    bsn! {
        Node { justify_content: JustifyContent::SpaceBetween, column_gap: px(8) }
        Children [
            @checkbox(Effect::Sky, "Sky occlusion")
            --
            @checkbox(Effect::Shadows, "Voxel shadows")
        ]
    }
}

pub(super) fn refresh(
    lighting: Single<&LodLighting>,
    boxes: Query<(Entity, &Effect, Has<Checked>)>,
    mut commands: Commands,
) {
    for (id, effect, checked) in &boxes {
        if effect.enabled(&lighting) != checked {
            if checked {
                commands.entity(id).remove::<Checked>();
            } else {
                commands.entity(id).insert(Checked);
            }
        }
    }
}

fn change(
    event: On<ValueChange<bool>>,
    controls: Res<Controls>,
    boxes: Query<&Effect>,
    mut light: Single<&mut LodLighting>,
    sun: Single<(&Transform, &mut CascadeShadowConfig), With<DirectionalLight>>,
) {
    let effect = *boxes.get(event.source).unwrap();
    let enabled = event.value;
    if enabled == effect.enabled(&light) {
        return;
    }
    match effect {
        Effect::Sky => light.sky = if enabled { controls.sky } else { 0. },
        Effect::Shadows if !light.points.is_empty() => {
            light.point_rays = if enabled { controls.point_rays } else { 0 };
        }
        Effect::Shadows => {
            let (pose, mut maps) = sun.into_inner();
            if let Some(rays) = light.sun.take() {
                if controls.sunset != Some(sunset::Mode::Near) {
                    maps.bounds.push(rays.far);
                }
            } else {
                // Keep the near map for the blend into ray shadows.
                let far = if maps.bounds.len() > 1 {
                    maps.bounds.pop().unwrap()
                } else {
                    super::SUN_REACH
                };
                light.sun = Some(LodSun {
                    direction: -*pose.forward(),
                    near: maps.bounds[0],
                    far,
                    half_resolution: controls.sunset != Some(sunset::Mode::Full),
                });
            }
        }
    }
}
