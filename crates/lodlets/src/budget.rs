//! Control the detail of several views together. No graphics device is required.
use crate::ViewQuality;

/// Shared limits. Both are off by default. A camera's own settings are its best quality.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Budget {
    /// Positive milliseconds of GPU work per frame, across all views.
    pub target_ms: Option<f32>,
    /// Soft target in bytes for the renderer's working set. Fixed storage can exceed it.
    pub memory_bytes: Option<u64>,
    /// Worst acceptable settings. Defaults to LOW. A field finer than the best stays at the best.
    pub minimum: Option<ViewQuality>,
}

impl Budget {
    /// Invalid targets disable time control.
    pub fn target(self) -> Option<f32> {
        self.target_ms.filter(|t| t.is_finite() && *t > 0.)
    }
}

/// Feedback for one complete frame, including its shadow passes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sample {
    pub milliseconds: f32,
    /// Relative cost estimate before selecting detail, in the same units as the next frame.
    pub work: f32,
    /// The step used to render the measured frame.
    pub step: u8,
}

/// Time and quality for all views. A larger step buys speed with detail.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Timing {
    pub target_ms: Option<f32>,
    pub measured_ms: Option<f32>,
    /// True when a target was requested and timestamp queries are unavailable.
    pub unsupported: bool,
    pub step: u8,
}

impl Timing {
    pub const STEPS: u8 = 32;

    /// None while waiting for a sample or if there is no active target.
    pub fn met(self) -> Option<bool> {
        Some(self.measured_ms? <= self.target_ms?)
    }

    /// Keep far mesh cell widths fixed. Change cached shadow detail only in four steps.
    pub fn quality(self, best: ViewQuality, minimum: Option<ViewQuality>) -> ViewQuality {
        if self.step == 0 {
            return best;
        }
        let a = best.checked();
        let b = minimum.unwrap_or(ViewQuality::LOW).checked();
        let t = f32::from(self.step.min(Self::STEPS)) / f32::from(Self::STEPS);
        let mix = |x: f32, y: f32, t: f32| x + (y - x).max(0.) * t;
        let shadows = (t * 4.).floor() / 4.;
        let early = (t * 1.75).min(1.);
        ViewQuality {
            triangle_error: mix(a.triangle_error, b.triangle_error, t * t),
            voxel_switch: mix(a.voxel_switch, b.voxel_switch, early),
            far_switch: mix(a.far_switch, b.far_switch, early),
            voxel_size: mix(a.voxel_size, b.voxel_size, t),
            fade_out: mix(a.fade_out, b.fade_out, t * t),
            shadow_switch: mix(a.shadow_switch, b.shadow_switch, shadows),
            shadow_voxel_size: mix(a.shadow_voxel_size, b.shadow_voxel_size, shadows),
            shadow_triangle_error: mix(
                a.shadow_triangle_error,
                b.shadow_triangle_error,
                shadows * shadows,
            ),
        }
    }
}

/// Delayed feedback controller shared by all cameras. Pass a new sample only once.
#[derive(Default)]
pub struct Controller {
    timing: Timing,
    filtered: Option<f32>,
    over: u8,
    under: u8,
    /// Last step that exceeded the target, and its work estimate.
    slow: Option<(u8, f32)>,
}

impl Controller {
    /// Call once before drawing. Estimate work from viewport area and visible content.
    /// Ignore measurements from a different setting when adjusting the current one.
    pub fn advance(&mut self, target: Option<f32>, work: f32, sample: Option<Sample>) -> Timing {
        let target = target.filter(|v| v.is_finite() && *v > 0.);
        if self.timing.target_ms != target || target.is_none() {
            let step = if target.is_some() {
                self.timing.step
            } else {
                0
            };
            *self = Self::default();
            self.timing = Timing {
                target_ms: target,
                step,
                ..Timing::default()
            };
            return self.timing;
        }
        let Some(sample) = sample.filter(|s| s.milliseconds.is_finite() && s.milliseconds > 0.)
        else {
            return self.timing;
        };
        let ms = sample.milliseconds;
        self.timing.measured_ms = Some(ms);
        let step = self.timing.step;
        if sample.step != step {
            return self.timing;
        }
        let target = target.unwrap();
        let ratio = if sample.work > 0. && work.is_finite() && work > 0. {
            (work / sample.work).clamp(0.5, 3.)
        } else {
            1.
        };
        let prev = self.filtered.unwrap_or(ms);
        let cost = prev + (ms - prev) * if ms > prev { 0.55 } else { 0.3 };
        self.filtered = Some(cost);
        // Use the estimate only for jumps. Tiny changes in projected size should not chase noise.
        let predicted = if ratio > 1.4 {
            cost * ratio.sqrt()
        } else {
            cost
        };
        let mut next = step;
        if predicted > target * 1.04 && ms > target && step < Timing::STEPS {
            self.under = 0;
            self.over += 1;
            if self.over >= 2 || ratio > 2. {
                let jump = (((predicted / target) - 1.) * 12.).ceil().clamp(1., 12.) as u8;
                next = (step + jump).min(Timing::STEPS);
                self.slow = Some((step, work));
            }
        } else if cost < target * 0.80 && ms < target * 0.9 && step > 0 {
            self.over = 0;
            self.under = self.under.saturating_add(1);
            if self.under >= 6 {
                // The camera may have left the expensive view even when the
                // viewport and number of objects are unchanged.
                if self.under >= 24 || cost < target * 0.5 {
                    self.slow = None;
                }
                let floor = self
                    .slow
                    .filter(|(_, old)| work >= *old * 0.85 && cost > target * 0.5)
                    .map_or(0, |(s, _)| s + 1);
                next = step
                    .saturating_sub(if cost < target * 0.5 { 4 } else { 2 })
                    .max(floor.min(step));
            }
        } else {
            self.over = 0;
            self.under = 0;
        }
        if next != step {
            self.timing.step = next;
            self.filtered = None;
            self.over = 0;
            self.under = 0;
        }
        self.timing
    }
}

/// Categories counted by the shared memory policy. Values are bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Memory {
    /// Resident models, including coarse fallbacks and streamed content.
    pub models: u64,
    pub lists: u64,
    pub shadows: u64,
    pub far: u64,
    pub extra: u64,
}

impl Memory {
    pub fn total(self) -> u64 {
        [self.models, self.lists, self.shadows, self.far, self.extra]
            .into_iter()
            .fold(0, u64::saturating_add)
    }

    /// Space left for all model data after other allocations.
    pub fn for_models(self, limit: u64) -> u64 {
        limit.saturating_sub(Self { models: 0, ..self }.total())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn disabling_or_losing_queries_never_softens_an_easy_frame() {
        let mut c = Controller::default();
        for t in [Some(10.), Some(-1.), Some(f32::NAN), None] {
            let q = c.advance(t, 1., None);
            assert_eq!(q.quality(ViewQuality::MAX, None), ViewQuality::MAX);
            assert_eq!(q.met(), None);
        }
    }
    #[test]
    fn delayed_reports_do_not_overshoot_and_a_static_view_settles() {
        let mut c = Controller::default();
        let mut history = vec![c.advance(Some(10.), 1., None); 4];
        for frame in 0..140 {
            let step = history[frame].step;
            let sample = Sample {
                step,
                milliseconds: 18. - 0.45 * f32::from(step),
                work: 1.,
            };
            history.push(c.advance(Some(10.), 1., Some(sample)));
        }
        let end = history.last().unwrap();
        assert!(history[60..].iter().all(|s| s.step == end.step));
        assert!((16..=23).contains(&end.step), "{end:?}");
        assert!(end.measured_ms.unwrap() < 11.);
    }
    #[test]
    fn sustained_headroom_recovers_after_a_transient_overload() {
        let mut c = Controller::default();
        let mut t = c.advance(Some(10.), 1., None);
        for frame in 0..120 {
            t = c.advance(
                Some(10.),
                1.,
                Some(Sample {
                    step: t.step,
                    milliseconds: if frame < 4 { 17. } else { 6. },
                    work: 1.,
                }),
            );
            if frame == 3 {
                assert!(t.step > 8);
            }
        }
        assert_eq!(t.step, 0);
    }
    #[test]
    fn sliding_the_target_keeps_the_current_detail() {
        let mut c = Controller::default();
        c.advance(Some(10.), 1., None);
        for _ in 0..2 {
            c.advance(
                Some(10.),
                1.,
                Some(Sample {
                    milliseconds: 18.,
                    work: 1.,
                    step: 0,
                }),
            );
        }
        let step = c.timing.step;
        assert!(step > 0);
        assert_eq!(c.advance(Some(10.1), 1., None).step, step);
        assert_eq!(c.advance(None, 1., None).step, 0);
    }
    #[test]
    fn noise_cannot_force_continued_degradation_and_a_miss_is_visible() {
        let mut c = Controller::default();
        let mut t = c.advance(Some(8.), 1., None);
        for ms in [7., 55., 7., 7., 7.] {
            t = c.advance(
                Some(8.),
                1.,
                Some(Sample {
                    milliseconds: ms,
                    work: 1.,
                    step: t.step,
                }),
            );
        }
        assert_eq!(t.step, 0);
        for _ in 0..12 {
            t = c.advance(
                Some(8.),
                1.,
                Some(Sample {
                    milliseconds: 42.,
                    work: 1.,
                    step: t.step,
                }),
            );
        }
        assert_eq!(t.quality(ViewQuality::MAX, None), ViewQuality::LOW);
        assert_eq!(t.met(), Some(false));
        for _ in 0..60 {
            t = c.advance(
                Some(8.),
                1.,
                Some(Sample {
                    milliseconds: 2.,
                    work: 1.,
                    step: t.step,
                }),
            );
        }
        assert_eq!(t.step, 0);
    }
    #[test]
    fn memory_floor_is_saturating() {
        let m = Memory {
            models: 10,
            lists: 7,
            shadows: 2,
            far: 4,
            extra: 5,
        };
        assert_eq!(m.total(), 28);
        assert_eq!(m.for_models(8), 0);
        assert_eq!(m.for_models(20), 2);
    }
}
