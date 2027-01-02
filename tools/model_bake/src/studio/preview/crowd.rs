//! Copies of the baked model, for looking at a busy scene. They never change the recipe or the file.
use super::{Document, Studio, placement};
use bevy::{
    light::{CascadeShadowConfig, CascadeShadowConfigBuilder},
    prelude::*,
    time::Real,
};
use bevy_lodlets::LodModel;

/// The most copies to offer.
pub const MOST: u32 = 10_000;
/// Stop adding copies while frames take longer than this many seconds.
pub const SLOWEST: f32 = 0.1;
/// Copies are between this much smaller and larger than the model.
const VARIATION: f32 = 0.15;

/// How many copies to show and how to arrange them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crowd {
    pub copies: u32,
    /// Distance between neighbours in widths of the model. They overlap below 1.
    pub spacing: f32,
    /// Give all copies the same size and direction.
    pub aligned: bool,
}

impl Default for Crowd {
    fn default() -> Self {
        Self {
            copies: 1,
            spacing: 1.,
            aligned: false,
        }
    }
}

/// Finds a place on a square grid. Places wind around the first one, which is at zero, so more
/// copies never move the others.
fn cell(i: u32) -> IVec2 {
    if i == 0 {
        return IVec2::ZERO;
    }
    let ring = ring(i + 1) as i32;
    let side = 2 * ring;
    let along = i as i32 - (side - 1) * (side - 1);
    let (edge, along) = (along / side, along % side);
    match edge {
        0 => IVec2::new(ring, 1 - ring + along),
        1 => IVec2::new(ring - 1 - along, ring),
        2 => IVec2::new(-ring, ring - 1 - along),
        _ => IVec2::new(1 - ring + along, -ring),
    }
}

/// Counts the rings around the first copy that this many copies need.
fn ring(copies: u32) -> u32 {
    (((copies as f32).sqrt() - 1.) / 2.).ceil() as u32
}

/// Returns a number from 0 to 1 that looks random but is always the same for these arguments.
fn random(i: u32, salt: u32) -> f32 {
    let mut x = i.wrapping_mul(0x9e37_79b9) ^ salt.wrapping_mul(0x85eb_ca6b);
    for _ in 0..2 {
        x = (x ^ (x >> 16)).wrapping_mul(0x045d_9f3b);
    }
    (x >> 8) as f32 / (1 << 24) as f32
}

impl Crowd {
    /// World units from one copy to the next.
    fn step(&self, doc: &Document) -> f32 {
        self.spacing * size(doc).xz().max_element().max(0.05)
    }

    /// Where to put copy `i`. The first copy stands where a single model does. All of them stand
    /// on the same ground.
    pub fn place(&self, i: u32, doc: &Document) -> Transform {
        let model = placement(doc);
        if i == 0 {
            return model;
        }
        let (turn, scale) = if self.aligned {
            (0., 1.)
        } else {
            let turn = std::f32::consts::TAU * random(i, 1);
            (turn, 1. + VARIATION * (2. * random(i, 2) - 1.))
        };
        let at = cell(i).as_vec2() * self.step(doc);
        let ground = -0.5 * size(doc).y;
        let copy = Transform::from_xyz(at.x, ground, at.y)
            .with_rotation(Quat::from_rotation_y(turn))
            .with_scale(Vec3::splat(scale));
        copy * Transform::from_xyz(0., -ground, 0.) * model
    }

    /// Distance from the first copy to the far corner of the crowd, in world units. Zero for a
    /// single copy.
    pub fn reach(&self, doc: &Document) -> f32 {
        if self.copies <= 1 {
            return 0.;
        }
        let model = 0.5 * (1. + VARIATION) * size(doc).xz().length();
        std::f32::consts::SQRT_2 * (ring(self.copies) as f32 * self.step(doc) + model)
    }
}

/// Size of a single model in world units.
pub fn size(doc: &Document) -> Vec3 {
    (doc.bounds.1 - doc.bounds.0) * placement(doc).scale
}

/// Spreads the shadow maps over a crowd that `reach`es this far, for a camera at this distance
/// from its centre. Pass a reach of zero for a single model.
pub fn shadows(distance: f32, reach: f32) -> CascadeShadowConfig {
    let (near, far) = (distance - reach, distance + reach);
    let mut shadows = CascadeShadowConfigBuilder {
        num_cascades: 2,
        first_cascade_far_bound: 12.,
        maximum_distance: 72.,
        ..default()
    };
    if reach > 0. {
        // Double the distances instead of following every small move, which would draw all
        // stored shadows again.
        let double = |x: f32| x.log2().floor().exp2() * 2.;
        let first = if near > 12. { double(near) } else { 12. };
        shadows.num_cascades = 4;
        shadows.first_cascade_far_bound = first;
        shadows.maximum_distance = double(far).max(72.).max(2. * first);
    }
    shadows.build()
}

/// The number of a copy. They always count up from zero without gaps.
#[derive(Component)]
pub struct Member(pub u32);

/// How much of the crowd is there.
#[derive(Resource, Default)]
pub struct Progress {
    pub shown: u32,
    /// Seconds per frame, smoothed so that one slow frame doesn't count as a heavy scene.
    pace: f32,
    arranged: Option<(u64, Crowd)>,
}

impl Progress {
    /// Whether frames take too long to add more copies.
    pub fn slow(&self) -> bool {
        self.pace > SLOWEST
    }
}

/// Adds copies in small steps, as long as frames stay fast enough. Removes extra ones at once.
pub fn fill(
    studio: Res<Studio>,
    mut commands: Commands,
    mut progress: ResMut<Progress>,
    mut members: Query<(Entity, &Member, &LodModel, &mut Transform)>,
    time: Res<Time<Real>>,
) {
    let progress = &mut *progress;
    progress.pace += 0.3 * (time.delta_secs() - progress.pace);
    progress.shown = members.iter().len() as u32;
    let Some(doc) = studio.doc.as_ref().filter(|_| studio.view.baked) else {
        return;
    };
    let Some(model) = members.iter().next().map(|(_, _, model, _)| model.clone()) else {
        return;
    };
    let crowd = studio.view.crowd;

    // Move the copies that are already there when the arrangement changes.
    let arranged = Crowd { copies: 0, ..crowd };
    let arranged = Some((studio.opened, arranged));
    if progress.arranged != arranged {
        progress.arranged = arranged;
        for (_, member, _, mut place) in &mut members {
            *place = crowd.place(member.0, doc);
        }
    }

    if progress.shown > crowd.copies {
        for (entity, member, ..) in &members {
            if member.0 >= crowd.copies {
                commands.entity(entity).despawn();
            }
        }
        progress.shown = crowd.copies;
    } else if progress.shown < crowd.copies && !progress.slow() {
        // A step grows with the crowd. A heavy scene then stops soon after it gets too slow.
        let end = progress.shown + (progress.shown / 8).max(16);
        let new = progress.shown..end.min(crowd.copies);
        progress.shown = new.end;
        let copies = new.map(|i| {
            let mut model = model.clone();
            model.seed = Some(i);
            (Member(i), model, crowd.place(i, doc))
        });
        commands.spawn_batch(copies.collect::<Vec<_>>());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn places_wind_outwards_without_gaps() {
        for rings in [1, 2, 7, 50] {
            let side = 2 * rings + 1;
            let cells: HashSet<_> = (0..side * side).map(cell).collect();
            assert_eq!(cells.len(), (side * side) as usize);
            assert!(cells.iter().all(|c| c.abs().max_element() <= rings as i32));
            assert_eq!(ring(side * side), rings);
            assert_eq!(ring(side * side + 1), rings + 1);
        }
        assert_eq!((ring(1), ring(2)), (0, 1));
    }

    #[test]
    fn shadow_maps_cover_the_crowd_and_stay_as_they_were_for_one_model() {
        assert_eq!(shadows(8., 0.).bounds, [12., 72.]);
        for reach in [3., 40., 1200.] {
            for distance in [0.5, 11., 30., 900., 7000.] {
                let config = shadows(distance, reach);
                assert_eq!(config.bounds.len(), 4);
                assert!(config.bounds[0] > distance - reach);
                assert!(*config.bounds.last().unwrap() >= distance + reach);
                assert!(config.bounds.is_sorted());
            }
        }
        // Small moves keep the same shadow maps.
        assert_eq!(shadows(20., 9.).bounds, shadows(20.5, 9.).bounds);
    }
}
