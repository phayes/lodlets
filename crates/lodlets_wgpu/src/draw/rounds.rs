//! When a scene won't fit in the meshlet lists, the renderer selects and draws it in rounds,
//! reusing the lists each time. Larger lists let cameras finish in fewer rounds.
use super::ids::ViewId;

/// Target number of rounds across all cameras in a frame. On Metal, wgpu reports a lost device
/// when more than 4,096 command buffers await submission. At up to 11 buffers per round, this
/// target leaves more than half for other work.
const FRAME: usize = 128;
/// Minimum share per camera, even when earlier cameras have used all of [`FRAME`].
const LEAST: usize = 8;

/// Divides the remaining rounds among cameras and tracks how large to make the shared lists.
#[derive(Default)]
pub struct Rounds {
    /// Rounds planned so far this frame, by camera.
    used: Vec<(ViewId, usize)>,
    /// Last size tried when growing the lists, in bytes per list. Zero means no size is saved.
    longer: u64,
    /// Whether a new camera has appeared this frame.
    grown: bool,
    /// Whether this renderer has already warned that a camera exceeded its share of rounds.
    warned: bool,
}

impl Rounds {
    /// Resets the round count after submission. Set `fewer` if any camera was removed.
    /// If cameras came or went, clears the saved list size. Returns `true` when it cleared
    /// a size so the caller can release the enlarged lists.
    pub fn end_frame(&mut self, fewer: bool) -> bool {
        self.used.clear();
        let changed = std::mem::take(&mut self.grown) || fewer;
        changed && self.forget()
    }

    /// Clears the saved list size and returns whether one was saved.
    pub fn forget(&mut self) -> bool {
        std::mem::take(&mut self.longer) > 0
    }

    /// Returns the round target for `camera`. Pass all known camera IDs in `known`. Cameras
    /// still waiting to be prepared get an equal share of the remaining rounds.
    pub fn share(&mut self, camera: ViewId, known: impl Iterator<Item = ViewId>) -> usize {
        // Preparing the same camera twice marks a new submission, even without `end_frame`.
        if self.used.iter().any(|own| own.0 == camera) {
            self.used.clear();
        }
        let (mut waiting, mut new) = (0, true);
        for view in known {
            new &= view != camera;
            let done = view == camera || self.used.iter().any(|own| own.0 == view);
            waiting += usize::from(!done);
        }
        self.grown |= new;
        let used = self.used.iter().map(|own| own.1).sum::<usize>();
        (FRAME.saturating_sub(used) / (waiting + 1)).max(LEAST)
    }

    /// Plans the camera's rounds, starting with the larger of `bytes` and the saved list
    /// size, capped at the device limit `most`. The callback takes the size in bytes per
    /// list and returns a plan and its round count.
    ///
    /// If the count exceeds `share`, retries with larger lists until the plan fits or the
    /// lists reach `most`. The final count can still exceed the camera's share.
    /// The renderer logs a warning only for the first such camera across all frames.
    pub fn plan<T>(
        &mut self,
        (camera, share): (ViewId, usize),
        (bytes, most): (u64, u64),
        plan: impl Fn(u64) -> (T, usize),
    ) -> T {
        let mut bytes = bytes.max(self.longer).min(most);
        loop {
            let (made, rounds) = plan(bytes);
            if rounds <= share || bytes >= most {
                if rounds > share && !std::mem::replace(&mut self.warned, true) {
                    tracing::warn!(
                        "a camera needs {rounds} rounds to draw its meshlets, and its share is \
                         {share}. The lists are as long as this device allows. Frames can be \
                         slow, and on Metal the device can be lost. Draw fewer objects, lower \
                         the quality, or request a device with a higher \
                         `max_storage_buffer_binding_size`."
                    );
                }
                self.used.push((camera, rounds));
                return made;
            }
            let times = rounds.div_ceil(share) as u64;
            bytes = (bytes.max(1) * times).next_power_of_two().min(most);
            self.longer = bytes;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Simulates `drawn` cameras with `exist` previously known IDs. Each camera needs `bytes`
    /// of list space in total. Returns the round count for each camera.
    fn frame(own: &mut Rounds, exist: u64, drawn: u64, bytes: u64) -> Vec<usize> {
        let id = |i| ViewId([i, 0, 0]);
        let cameras = (0..drawn).map(|i| {
            let share = own.share(id(i), (0..exist).map(id));
            own.plan((id(i), share), (1, 1 << 30), |list| {
                let rounds = bytes.div_ceil(list) as usize;
                (rounds, rounds)
            })
        });
        cameras.collect()
    }

    #[test]
    fn cameras_share_the_rounds_of_a_frame() {
        for cameras in [1, 2, 3, 4, 8, 16] {
            let mut own = Rounds::default();
            let rounds = frame(&mut own, cameras, cameras, 1 << 24);
            assert!(rounds.iter().sum::<usize>() <= FRAME, "{rounds:?}");
            assert!(rounds.iter().all(|&n| n > 1), "{rounds:?}");
            // Even without `end_frame`, the same cameras should get the same round counts
            // when the first camera starts the next frame.
            assert_eq!(frame(&mut own, cameras, cameras, 1 << 24), rounds);
        }
    }

    #[test]
    fn cameras_that_nobody_expected_stay_near_the_limit() {
        let mut own = Rounds::default();
        let rounds = frame(&mut own, 0, 20, 1 << 24);
        assert!(rounds.iter().sum::<usize>() <= FRAME + 19 * LEAST);
    }

    #[test]
    fn lists_stay_short_when_there_are_few_rounds() {
        let mut own = Rounds::default();
        assert_eq!(frame(&mut own, 1, 1, FRAME as u64), [FRAME]);
        assert!(!own.forget());
        // One extra byte would require another round unless the list grows.
        assert!(frame(&mut own, 1, 1, FRAME as u64 + 1)[0] <= FRAME);
        assert!(own.forget() && !own.forget());
    }

    #[test]
    fn lists_are_freed_when_cameras_come_or_go() {
        let mut own = Rounds::default();
        frame(&mut own, 0, 2, 1 << 24);
        assert!(own.end_frame(false), "both cameras were new");
        frame(&mut own, 2, 2, 1 << 24);
        assert!(!own.end_frame(false), "nothing changed");
        frame(&mut own, 2, 1, 1 << 24);
        assert!(own.end_frame(true), "a camera is gone");
    }

    #[test]
    fn planning_ends_at_the_longest_list_that_a_device_allows() {
        let mut own = Rounds::default();
        let id = ViewId([0; 3]);
        let bytes = own.plan((id, 50), (1000, 1000), |bytes| (bytes, 50));
        assert!(bytes == 1000 && !own.warned, "50 rounds are allowed");
        let bytes = own.plan((id, 8), (1, 1000), |bytes| (bytes, 50));
        assert!(bytes == 1000 && own.warned, "50 rounds are too many");
    }
}
