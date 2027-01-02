//! Keeps objects from frame to frame, so that those that stay the same cost no uploads.
use super::{ids::ObjectId, view::Seen};
use crate::rules::HandoffMode;
use glam::Mat4;
use std::{
    collections::HashMap,
    sync::atomic::{AtomicU64, Ordering},
};

/// An object in its slot.
#[derive(Clone, Copy, Debug)]
pub struct Entry {
    pub object: Object,
    /// Where the object was in the last frame.
    pub previous: Mat4,
    /// [`Object::strength`] in the last frame.
    pub last_strength: f32,
    /// [`Object::mode`] in the last frame. Voxels didn't move then, whatever the strength.
    pub last_mode: HandoffMode,
    /// The number of the first frame with this object. What cameras remember about the slot from
    /// earlier frames belongs to another one.
    pub born: u64,
    /// The object as the last frame showed it, or `None` if it's new.
    shown: Option<Object>,
    /// True if the last update to this object changed only its custom values.
    recolored: bool,
    /// Whether the slot is already in [`Scene::edited`].
    edited: bool,
}

/// Objects that stay until you remove them.
///
/// Each object keeps its slot, a number that shaders use too. The slot of a removed object goes
/// to one that is added later.
pub struct Scene {
    slots: Vec<Option<Entry>>,
    numbers: HashMap<ObjectId, u32>,
    free: Vec<u32>,
    /// Slots with changes since the last call to [`Self::advance`].
    edited: Vec<u32>,
    /// Slots of objects whose place, strength or mode changed in the current frame. In the next one,
    /// the same values belong to the last frame too, unless they change again.
    moving: Vec<u32>,
    /// Slots that differ from the last frame in any way, in increasing order.
    changed: Vec<u32>,
    /// Those that shaders can tell apart from the last frame.
    redrawn: Vec<u32>,
    /// Slots in `redrawn` with changes beyond the object's custom values.
    reshaped: Vec<u32>,
    pending: bool,
    frame: u64,
    id: u64,
}

impl Default for Scene {
    fn default() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self {
            slots: vec![],
            numbers: HashMap::new(),
            free: vec![],
            edited: vec![],
            moving: vec![],
            changed: vec![],
            redrawn: vec![],
            reshaped: vec![],
            pending: false,
            frame: 0,
            id: NEXT.fetch_add(1, Ordering::Relaxed),
        }
    }
}

impl Scene {
    /// Adds an object, or changes the one with the same ID.
    ///
    /// To show another model at once, without motion from where the old one was, call
    /// [`Self::remove`] first.
    pub fn insert(&mut self, object: Object) {
        if self.edit(object.id, |own| *own = object) {
            return;
        }
        let slot = self.free.pop().unwrap_or(self.slots.len() as u32);
        if slot as usize == self.slots.len() {
            self.slots.push(None);
        }
        self.pending = true;
        self.numbers.insert(object.id, slot);
        self.slots[slot as usize] = Some(Entry {
            object,
            previous: object.world,
            last_strength: object.strength,
            last_mode: object.mode,
            born: self.frame + 1,
            shown: None,
            recolored: false,
            edited: true,
        });
        self.edited.push(slot);
    }

    /// Changes an object, but never its ID. Returns false if there is no such object.
    pub fn edit(&mut self, id: ObjectId, change: impl FnOnce(&mut Object)) -> bool {
        let Some(&slot) = self.numbers.get(&id) else {
            return false;
        };
        let own = self.slots[slot as usize].as_mut();
        let own = own.expect("numbers point to objects");
        let old = own.object;
        change(&mut own.object);
        own.object.id = id;
        if own.object == old {
            return true;
        }
        self.pending = true;
        if !std::mem::replace(&mut own.edited, true) {
            self.edited.push(slot);
        }
        true
    }

    /// Returns false if there is no such object.
    pub fn remove(&mut self, id: ObjectId) -> bool {
        let Some(slot) = self.numbers.remove(&id) else {
            return false;
        };
        self.pending = true;
        self.slots[slot as usize] = None;
        self.free.push(slot);
        self.edited.push(slot);
        true
    }

    /// Whether anything has changed since the last call to [`Self::advance`]. Cameras can't draw
    /// the scene then, because they would show different versions of it.
    pub fn pending(&self) -> bool {
        self.pending
    }

    /// Starts a frame with all changes so far. Call this once per frame, before preparing any
    /// camera.
    pub fn advance(&mut self) {
        self.pending = false;
        self.frame += 1;
        self.changed.clear();
        self.changed.append(&mut self.edited);
        self.changed.append(&mut self.moving);
        // A slot can be here several times, for example if its object moved and was then replaced.
        self.changed.sort_unstable();
        self.changed.dedup();
        self.redrawn.clear();
        self.reshaped.clear();
        let (slots, moving) = (&mut self.slots, &mut self.moving);
        for &slot in &self.changed {
            let Some(own) = &mut slots[slot as usize] else {
                self.redrawn.push(slot);
                self.reshaped.push(slot);
                continue;
            };
            let now = own.object;
            own.edited = false;
            let shown = own.shown.replace(now);
            let last = shown.unwrap_or(now);
            let old_previous = std::mem::replace(&mut own.previous, last.world);
            let old_last = (own.last_strength, own.last_mode);
            (own.last_strength, own.last_mode) = (last.strength, last.mode);
            let moved = last.world != now.world;
            if moved || (last.strength, last.mode) != (now.strength, now.mode) {
                moving.push(slot);
            }
            let same =
                (last.world, old_previous) == (now.world, own.previous) && last.seed == now.seed;
            let reshaped = shown.is_none() || !same;
            if reshaped {
                self.reshaped.push(slot);
            }
            if reshaped || last.custom != now.custom {
                self.redrawn.push(slot);
            }
            let alike = Object {
                custom: now.custom,
                ..last
            };
            own.recolored = last.custom != now.custom
                && alike == now
                && !reshaped
                && old_last == (last.strength, last.mode);
        }
    }

    /// Returns the views that may need new shadows since the last frame.
    /// Adding or removing an object selects all views. Changes to custom values alone
    /// do not select any views. For other changes, `see` checks the current transform
    /// and, if it differs, the previous one so the old shadow can be cleared.
    pub fn touched(&self, see: impl Fn(&Object, Mat4) -> Seen) -> Seen {
        let mut all = Seen::NONE;
        for &slot in &self.changed {
            let own = self.get(slot).filter(|own| own.born != self.frame);
            let Some(own) = own.filter(|_| all != Seen::ALL) else {
                return Seen::ALL;
            };
            if own.recolored {
                continue;
            }
            all = all.or(see(&own.object, own.object.world));
            if own.previous != own.object.world {
                all = all.or(see(&own.object, own.previous));
            }
        }
        all
    }

    /// Tells scenes apart. No two scenes have the same number.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The number of the current frame, which counts calls to [`Self::advance`].
    pub fn frame(&self) -> u64 {
        self.frame
    }

    /// Slots that differ from the last frame, in increasing order. Some can be empty now.
    pub fn changed(&self) -> &[u32] {
        &self.changed
    }

    /// Those of [`Self::changed`] whose object row differs, apart from the
    /// place for voxel sizes. A change of strength, for example, needs no new row.
    pub fn redrawn(&self) -> &[u32] {
        &self.redrawn
    }

    /// Slots in [`Self::redrawn`] added or removed this frame, or whose current transform, previous
    /// transform or seed changed. Changing only an object's custom values leaves its cached shadows
    /// in place.
    pub fn reshaped(&self) -> &[u32] {
        &self.reshaped
    }

    /// The number of slots, including empty ones.
    pub fn slots(&self) -> usize {
        self.slots.len()
    }

    pub fn len(&self) -> usize {
        self.numbers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.numbers.is_empty()
    }

    /// Finds an object's slot.
    pub fn slot(&self, id: ObjectId) -> Option<u32> {
        self.numbers.get(&id).copied()
    }

    /// Returns `None` for an empty slot.
    pub fn get(&self, slot: u32) -> Option<&Entry> {
        self.slots.get(slot as usize)?.as_ref()
    }

    /// All objects with their slots.
    pub fn iter(&self) -> impl Iterator<Item = (u32, &Entry)> {
        let slots = (0..).zip(&self.slots);
        slots.filter_map(|(slot, own)| Some((slot, own.as_ref()?)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    fn at(x: f32) -> Mat4 {
        Mat4::from_translation(Vec3::new(x, 0., 0.))
    }

    fn object(id: u64, x: f32) -> Object {
        Object {
            id: ObjectId(id),
            look: Some(0),
            world: at(x),
            mode: HandoffMode::Auto,
            seed: 0,
            shadows: true,
            error_scale: 1.,
            voxel_scale: 1.,
            reach: 0.,
            strength: 0.,
            custom: [0; 4],
        }
    }

    fn scene(count: u64) -> Scene {
        let mut scene = Scene::default();
        (0..count).for_each(|id| scene.insert(object(id, id as f32)));
        scene.advance();
        scene
    }

    #[test]
    fn still_objects_change_only_once() {
        let mut scene = scene(3);
        assert_eq!(scene.changed(), [0, 1, 2]);
        for _ in 0..100 {
            // Setting the same values again changes nothing.
            scene.insert(object(1, 1.));
            assert!(scene.edit(ObjectId(2), |own| own.world = at(2.)));
            scene.advance();
            assert!(scene.changed().is_empty());
        }
        assert!(
            scene
                .iter()
                .all(|(_, own)| own.previous == own.object.world)
        );
    }

    #[test]
    fn motion_ends_in_the_frame_after_a_move() {
        let mut scene = scene(2);
        let id = ObjectId(1);
        // Only the last of several moves in one frame counts.
        scene.edit(id, |own| own.world = at(7.));
        scene.edit(id, |own| own.world = at(5.));
        scene.advance();
        let own = |scene: &Scene| {
            let own = scene.get(1).unwrap();
            (own.previous, own.object.world)
        };
        assert_eq!((scene.changed(), own(&scene)), (&[1][..], (at(1.), at(5.))));

        scene.edit(id, |own| own.world = at(6.));
        scene.advance();
        assert_eq!((scene.changed(), own(&scene)), (&[1][..], (at(5.), at(6.))));

        scene.advance();
        assert_eq!((scene.changed(), own(&scene)), (&[1][..], (at(6.), at(6.))));
        scene.advance();
        assert!(scene.changed().is_empty());
    }

    #[test]
    fn only_some_changes_need_a_new_row() {
        let mut scene = scene(2);
        assert_eq!(scene.redrawn(), [0, 1]);
        let mut found = |change: fn(&mut Object)| {
            scene.edit(ObjectId(1), change);
            let frames = [0; 3].map(|_| {
                scene.advance();
                let (redrawn, reshaped) = (scene.redrawn().len(), scene.reshaped().len());
                (scene.changed().len(), redrawn, reshaped)
            });
            let own = scene.get(1).unwrap();
            assert_eq!(own.last_strength, own.object.strength);
            frames
        };
        let none = (0, 0, 0);
        // The next frame changes too when something depends on the last one.
        let twice = [(1, 0, 0), (1, 0, 0), none];
        assert_eq!(found(|own| own.strength = 0.5), twice);
        assert_eq!(found(|own| own.mode = HandoffMode::Mesh), twice);
        let moved = [(1, 1, 1), (1, 1, 1), none];
        assert_eq!(found(|own| own.world = at(5.)), moved);
        let once = [(1, 0, 0), none, none];
        assert_eq!(found(|own| own.reach = 1.), once);
        assert_eq!(found(|own| own.shadows = false), once);
        assert_eq!(found(|own| own.error_scale = 2.), once);
        assert_eq!(found(|own| own.seed = 4), [(1, 1, 1), none, none]);
        // Updating custom values rewrites the object row while preserving cached shadows.
        let custom = [(1, 1, 0), none, none];
        assert_eq!(found(|own| own.custom = [0, 0, 0, 2]), custom);
        scene.edit(ObjectId(1), |own| own.strength = 0.25);
        scene.advance();
        assert_eq!(scene.get(1).unwrap().last_strength, 0.5);
        scene.remove(ObjectId(1));
        scene.advance();
        assert_eq!((scene.redrawn(), scene.reshaped()), (&[1][..], &[1][..]));
    }

    #[test]
    fn new_custom_values_touch_no_shadows() {
        let mut scene = scene(2);
        let id = ObjectId(1);
        let touched = |scene: &mut Scene| {
            scene.advance();
            scene.touched(|_, _| Seen::which(1, |_| true)) != Seen::NONE
        };
        assert!(!touched(&mut scene));
        scene.edit(id, |own| own.custom[3] = 1);
        assert!(!touched(&mut scene));

        // Other changes still trigger a shadow check, even when custom values change too.
        scene.edit(id, |own| own.shadows = false);
        assert!(touched(&mut scene));
        scene.edit(id, |own| (own.custom[3], own.error_scale) = (2, 2.));
        assert!(touched(&mut scene));

        // Moving the object or changing its strength also triggers a shadow check in the
        // next frame, even if only custom values change then.
        let changes: [fn(&mut Object); 2] = [|own| own.world = at(5.), |own| own.strength = 0.5];
        for change in changes {
            scene.edit(id, change);
            assert!(touched(&mut scene));
            scene.edit(id, |own| own.custom[3] += 1);
            assert!(touched(&mut scene));
            scene.edit(id, |own| own.custom[3] += 1);
            assert!(!touched(&mut scene));
        }
    }

    #[test]
    fn a_reused_slot_starts_again() {
        let mut scene = scene(2);
        scene.edit(ObjectId(0), |own| own.world = at(9.));
        scene.advance();
        assert!(scene.remove(ObjectId(0)));
        assert!(!scene.remove(ObjectId(0)));
        scene.insert(object(5, 3.));
        assert_eq!(scene.slot(ObjectId(5)), Some(0));
        assert_eq!((scene.len(), scene.slots()), (2, 2));
        scene.advance();
        let own = scene.get(0).unwrap();
        assert_eq!((own.previous, own.born), (at(3.), scene.frame()));
        assert_eq!(scene.changed(), [0]);
        assert_eq!(scene.get(1).unwrap().born, 1);

        scene.remove(ObjectId(5));
        scene.advance();
        assert!(scene.changed() == [0] && scene.get(0).is_none());
        scene.advance();
        assert!(scene.changed().is_empty());
        assert!(!scene.edit(ObjectId(5), |_| ()));
    }

    #[test]
    fn changes_wait_for_the_next_frame() {
        let mut scene = scene(3);
        assert!(!scene.pending());
        scene.insert(object(1, 1.));
        assert!(!scene.pending(), "nothing is different");
        scene.edit(ObjectId(1), |own| own.seed = 5);
        assert!(scene.pending());
        scene.advance();
        assert!(!scene.pending());
        scene.remove(ObjectId(1));
        assert!(scene.pending());
        scene.advance();
        assert!(!scene.pending());
    }

    #[test]
    fn slots_depend_only_on_the_order_of_changes() {
        let mut scene = scene(4);
        for id in [2, 0] {
            scene.remove(ObjectId(id));
        }
        for id in [7, 8, 9] {
            scene.insert(object(id, 0.));
        }
        let slots = [7, 8, 9].map(|id| scene.slot(ObjectId(id)));
        assert_eq!(slots, [Some(0), Some(2), Some(4)]);
        scene.advance();
        assert_eq!(scene.changed(), [0, 2, 4]);
    }

    #[test]
    fn only_removal_forgets_the_past() {
        let mut scene = scene(1);
        scene.edit(ObjectId(0), |own| (own.look, own.world) = (Some(1), at(4.)));
        scene.advance();
        let own = scene.get(0).unwrap();
        assert_eq!((own.previous, own.born), (at(0.), 1));

        scene.remove(ObjectId(0));
        scene.insert(object(0, 6.));
        scene.advance();
        let own = scene.get(0).unwrap();
        assert_eq!((own.previous, own.born), (at(6.), 3));

        // Nothing can change the ID.
        scene.edit(ObjectId(0), |own| {
            (own.id, own.custom) = (ObjectId(8), [1, 2, 3, 4])
        });
        scene.advance();
        let own = scene.get(0).unwrap();
        assert_eq!((own.object.id, own.born), (ObjectId(0), 3));
        assert_eq!(scene.changed(), [0]);
    }
}

/// A model placed in the world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Object {
    pub id: ObjectId,
    /// Index into the list of looks that you pass to the renderer. Give a look the same
    /// number in every frame. An object without a look isn't drawn.
    pub look: Option<usize>,
    /// Transform from object to world coordinates. It must be finite and invertible. Translation,
    /// rotation, scaling, reflection and shear are supported. Omit objects with zero scale and keep
    /// projection out of this transform.
    pub world: Mat4,
    pub mode: HandoffMode,
    /// Varies the pattern of samples between objects.
    pub seed: u32,
    pub shadows: bool,
    /// Multiplies [`crate::ViewQuality::triangle_error`].
    pub error_scale: f32,
    /// Multiplies [`crate::ViewQuality::voxel_size`].
    pub voxel_scale: f32,
    /// The furthest that your shader moves any vertex with `moved_corner`, in world units. Zero
    /// if it moves none. Nothing moves if it's negative or not finite.
    ///
    /// Larger values draw more meshlets than are in view, so keep it small. Voxels don't move,
    /// so the movement gets weaker and stops before any part of the object turns into them.
    /// Shadows of moving triangles are never stored.
    pub reach: f32,
    /// Multiplies the movement, from 0 to 1. You can change it from frame to frame, for example
    /// when the wind dies down.
    pub strength: f32,
    /// Four unsigned integers for your shaders. For example, store a tint or an object ID to
    /// identify which object a user clicked. Set unused values to zero. To pass a floating-point
    /// value, use `f32::to_bits` and read it with `bitcast<f32>` in the shader.
    ///
    /// Read the values with `object_words(in)` in triangle, voxel and far mesh shaders. You can
    /// update them every frame without baking the model again.
    ///
    /// Far meshes and world chunks share four values across all their objects. Your app can choose
    /// these values. Otherwise, far meshes read zeros and objects with nonzero values draw
    /// separately from world chunks.
    ///
    /// If your shader uses these values to change shadows, update the look version as well so the
    /// renderer refreshes cached shadows.
    pub custom: [u32; 4],
}
