//! Preview many copies of a baked model without changing the recipe or saved file.
use super::{Document, Studio, placement};
use bevy::{
    light::{CascadeShadowConfig, CascadeShadowConfigBuilder},
    prelude::*,
    time::Real,
};
use bevy_lodlets::LodModel;

/// Maximum copy count in the preview controls, including the centre model.
pub const MOST: u32 = 10_000;
/// Pause new copies when the smoothed frame duration exceeds 100 ms (0.1 seconds).
pub const SLOWEST: f32 = 0.1;
/// Unaligned copies can vary in size by up to 15% in either direction.
pub const VARIATION: f32 = 0.15;

/// Requested copy count and layout for the baked preview.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crowd {
    pub copies: u32,
    /// Grid spacing as a multiple of the model's larger horizontal dimension. Copies may overlap.
    pub spacing: f32,
    /// Keep every copy at the centre model's size and orientation.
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

/// Place copy `i` on a square spiral starting at the centre. Adding copies leaves existing
/// positions unchanged.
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

/// Count the square rings needed around the centre, including a partially filled outer ring.
fn ring(copies: u32) -> u32 {
    (((copies as f32).sqrt() - 1.) / 2.).ceil() as u32
}

/// Give each copy a repeatable value in `[0, 1)` for a given `salt`.
fn random(i: u32, salt: u32) -> f32 {
    let mut x = i.wrapping_mul(0x9e37_79b9) ^ salt.wrapping_mul(0x85eb_ca6b);
    for _ in 0..2 {
        x = (x ^ (x >> 16)).wrapping_mul(0x045d_9f3b);
    }
    (x >> 8) as f32 / (1 << 24) as f32
}

impl Crowd {
    /// Distance between adjacent grid centres in world units, using a base width of at least 0.05.
    fn step(&self, doc: &Document) -> f32 {
        self.spacing * size(doc).xz().max_element().max(0.05)
    }

    /// Position, turn and scale copy `i` around its base so it stays on the ground.
    /// Copy zero keeps the single model's placement.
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

    /// Estimate the horizontal radius in world units for the full requested layout, allowing
    /// for rotation and size variation. Returns zero for one copy or fewer.
    pub fn reach(&self, doc: &Document) -> f32 {
        if self.copies <= 1 {
            return 0.;
        }
        let model = 0.5 * (1. + VARIATION) * size(doc).xz().length();
        std::f32::consts::SQRT_2 * (ring(self.copies) as f32 * self.step(doc) + model)
    }
}

/// Width, height and depth of the centre model in preview world units.
pub fn size(doc: &Document) -> Vec3 {
    (doc.bounds.1 - doc.bounds.0) * placement(doc).scale
}

/// Set shadow ranges using the camera's distance from the origin and the crowd's horizontal
/// radius, both in world units. Pass zero for `reach` to keep the single model's ranges.
pub fn shadows(distance: f32, reach: f32) -> CascadeShadowConfig {
    let (near, far) = (distance - reach, distance + reach);
    let mut shadows = CascadeShadowConfigBuilder {
        num_cascades: 2,
        first_cascade_far_bound: 12.,
        maximum_distance: 72.,
        ..default()
    };
    if reach > 0. {
        // Change shadow ranges at powers of two so small camera moves can reuse stored shadows.
        let double = |x: f32| x.log2().floor().exp2() * 2.;
        let first = if near > 12. { double(near) } else { 12. };
        shadows.num_cascades = 4;
        shadows.first_cascade_far_bound = first;
        shadows.maximum_distance = double(far).max(72.).max(2. * first);
    }
    shadows.build()
}

/// Zero-based copy number, starting with the centre model.
#[derive(Component)]
pub struct Member(pub u32);

/// Current copy count and frame pace as Studio fills the preview.
#[derive(Resource, Default)]
pub struct Progress {
    pub shown: u32,
    /// Seconds per frame. Rises at once after a slow frame and then falls by 30% per frame at most.
    pace: f32,
    arranged: Option<(u64, Crowd)>,
}

impl Progress {
    /// Returns whether frames have recently taken longer than 100 ms.
    pub fn slow(&self) -> bool {
        self.pace > SLOWEST
    }
}

/// Add copies in batches while the preview is responsive. Remove surplus copies in one update.
pub fn fill(
    studio: Res<Studio>,
    mut commands: Commands,
    mut progress: ResMut<Progress>,
    mut members: Query<(Entity, &Member, &LodModel, &mut Transform)>,
    time: Res<Time<Real>>,
) {
    let progress = &mut *progress;
    progress.pace = time.delta_secs().max(0.7 * progress.pace);
    progress.shown = members.iter().len() as u32;
    let Some(doc) = studio.doc.as_ref().filter(|_| studio.view.baked) else {
        return;
    };
    let Some(model) = members.iter().next().map(|(_, _, model, _)| model.clone()) else {
        return;
    };
    let crowd = studio.view.crowd;

    // Changing only the count leaves existing copies in place.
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
        // Frame times lag a few frames behind, so keep each batch small compared with what is there.
        let end = progress.shown + progress.shown / 8 + 1;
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
        // These two camera positions fall within the same shadow ranges.
        assert_eq!(shadows(100., 9.).bounds, shadows(101., 9.).bounds);
        assert_ne!(shadows(100., 9.).bounds, shadows(200., 9.).bounds);
    }
}
