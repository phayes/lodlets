//! Control the detail of several views together. No graphics device is required.
use crate::ViewQuality;
use std::time::Duration;

/// Allow extra GPU time for detail when screen motion is low across all views.
/// Normal detail recovery always runs within the ordinary GPU time target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sharpen {
    /// Off by default. Has no effect without a GPU time target.
    pub enabled: bool,
    /// Maximum extra time as a percentage of the normal target, capped at 100.
    pub extra_percent: u8,
    /// How long motion must stay low before allowing extra time.
    pub delay: Duration,
    /// Target duration for spending the extra time on finer detail.
    /// Zero removes the rate limit. GPU pressure can still slow or stop refinement.
    pub ramp: Duration,
}

impl Default for Sharpen {
    fn default() -> Self {
        Self {
            enabled: false,
            extra_percent: 100,
            delay: Duration::from_millis(500),
            ramp: Duration::from_secs(1),
        }
    }
}

/// Shared limits. Both are off by default. A camera's own settings are its best quality.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Budget {
    /// Positive milliseconds of GPU work per frame, across all views.
    pub target_ms: Option<f32>,
    /// GPU memory limit in bytes shared across all views, including lighting. Use `None` for
    /// no limit. The minimum is 256 MiB. Setting a limit does not reserve GPU memory.
    ///
    /// Data needed to draw the scene can exceed the limit. Use [`Self::memory_limit`] to
    /// check which limit applies.
    pub memory_bytes: Option<u64>,
    /// Worst acceptable settings. Defaults to LOW. A field finer than the best stays at the best.
    pub minimum: Option<ViewQuality>,
    /// Optional extra time for low screen motion.
    pub sharpen: Sharpen,
    /// Bypasses the 256 MiB minimum for this repository's checks only.
    /// Keep this off in applications. Very small limits can make the GPU stop responding.
    #[doc(hidden)]
    pub tiny_memory_for_checks: bool,
}

impl Budget {
    /// Minimum GPU memory limit (256 MiB), expressed in bytes.
    pub const LEAST_MEMORY: u64 = 256 << 20;

    /// Invalid targets disable time control.
    pub fn target(self) -> Option<f32> {
        self.target_ms.filter(|t| t.is_finite() && *t > 0.)
    }

    /// Returns the GPU memory limit in bytes, or `None` for no limit. LODlets raises smaller
    /// requests to the [256 MiB minimum](Self::LEAST_MEMORY). Pass the returned limit to
    /// [`Memory`] methods that take one.
    pub fn memory_limit(self) -> Option<u64> {
        let least = match self.tiny_memory_for_checks {
            true => 0,
            false => Self::LEAST_MEMORY,
        };
        self.memory_bytes.map(|bytes| bytes.max(least))
    }
}

/// The allowance and rate limit for one frame of low-motion refinement.
#[derive(Clone, Copy, Debug)]
pub struct SharpenFrame {
    /// Extra GPU time relative to the ordinary target, from zero to one.
    pub extra: f32,
    /// Fraction of the requested ramp duration elapsed this frame, or one for instant.
    pub ramp: f32,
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
    /// Active target, including any extra time allowed by Sharpen.
    pub target_ms: Option<f32>,
    pub measured_ms: Option<f32>,
    /// True when a target was requested and timestamp queries are unavailable.
    pub unsupported: bool,
    pub step: u8,
    /// Continuous quality step while Sharpen is active. The integer step rounds up.
    pub sharpen_step: Option<f32>,
}

impl Timing {
    pub const STEPS: u8 = 32;

    /// None while waiting for a sample or if there is no active target.
    pub fn met(self) -> Option<bool> {
        Some(self.measured_ms? <= self.target_ms?)
    }

    /// Fraction of the way from the selected preset to the minimum detail.
    pub fn pressure(self) -> f32 {
        let step = self.sharpen_step.unwrap_or(f32::from(self.step));
        (step / f32::from(Self::STEPS)).clamp(0., 1.)
    }

    /// Keep far mesh cell widths fixed. Change cached shadow detail only in four steps.
    pub fn quality(self, best: ViewQuality, minimum: Option<ViewQuality>) -> ViewQuality {
        if self.step == 0 {
            return best;
        }
        let a = best.checked();
        let b = minimum.unwrap_or(ViewQuality::LOW).checked();
        let t = self.pressure();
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
    base: Option<f32>,
    filtered: Option<f32>,
    over: u8,
    under: u8,
    /// Matching samples left for caches to settle after increasing detail.
    settling: u8,
    slow: Option<Slow>,
    /// Step within the ordinary budget. Sharpen can temporarily render at a finer step.
    base_step: u8,
    /// Distance to the preset when the ramp began.
    ramp_steps: u8,
}

/// A detail boundary that recently cost too much. Back off repeated attempts
/// to cross the same boundary, even if the step on this side is very cheap.
struct Slow {
    step: u8,
    work: f32,
    retry_ms: f32,
    at_floor: Option<f32>,
    floor_samples: u8,
    hold: u16,
    remaining: u16,
}

impl Controller {
    /// Call once before drawing. Estimate work from viewport area and visible content.
    /// Ignore measurements from a different setting when adjusting the current one.
    pub fn advance(&mut self, target: Option<f32>, work: f32, sample: Option<Sample>) -> Timing {
        self.advance_with_sharpen(target, work, sample, None)
    }

    /// Pass the ordinary time target and any extra allowance for this frame.
    /// Drop queued samples when changing the ordinary target. During a ramp,
    /// only submit measurements taken at the current fractional step.
    pub fn advance_with_sharpen(
        &mut self,
        target: Option<f32>,
        work: f32,
        sample: Option<Sample>,
        sharpen: Option<SharpenFrame>,
    ) -> Timing {
        let Some(base) = target.filter(|ms| ms.is_finite() && *ms > 0.) else {
            *self = Self::default();
            return self.timing;
        };
        let sharpen = sharpen.filter(|s| s.extra.is_finite() && s.extra > 0. && s.ramp.is_finite());
        let target = sharpen.map_or(base, |s| (base * (1. + s.extra.min(1.))).min(f32::MAX));
        let step = self.timing.step;
        let current = self.timing.sharpen_step.unwrap_or(f32::from(step));
        let reset = self.base != Some(base);
        let restore = sharpen.is_none() && current != f32::from(self.base_step);
        if reset || restore {
            if reset {
                self.base = Some(base);
                self.under = 0;
                self.slow = None;
            }
            self.filtered = None;
            self.over = 0;
            self.settling = 0;
            self.ramp_steps = self.base_step;
            self.timing = Timing {
                target_ms: Some(target),
                step: self.base_step,
                sharpen_step: sharpen.map(|_| f32::from(self.base_step)),
                ..Timing::default()
            };
            return self.timing;
        }
        self.timing.target_ms = Some(target);
        let entering = sharpen.is_some() && self.timing.sharpen_step.is_none();
        if entering {
            self.ramp_steps = step;
            self.timing.measured_ms = None;
        }
        self.timing.sharpen_step = sharpen.map(|_| current);
        let Some(sample) = sample.filter(|s| s.milliseconds.is_finite() && s.milliseconds > 0.)
        else {
            return self.timing;
        };
        let ms = sample.milliseconds;
        if !entering {
            self.timing.measured_ms = Some(ms);
        }
        if sample.step != step {
            return self.timing;
        }
        let ratio = if sample.work > 0. && work.is_finite() && work > 0. {
            (work / sample.work).clamp(0.5, 3.)
        } else {
            1.
        };
        let prev = self.filtered.unwrap_or(ms);
        let cost = prev + (ms - prev) * if ms > prev { 0.55 } else { 0.3 };
        self.filtered = (!entering).then_some(cost);
        let predicted = if ratio > 1.4 {
            cost * ratio.sqrt()
        } else {
            cost
        };

        let settling = self.settling > 0;
        self.settling = self.settling.saturating_sub(1);
        let next = if predicted > target && ms > target && current < f32::from(Timing::STEPS) {
            self.under = 0;
            self.over = self.over.saturating_add(1);
            // Allow a short overrun while refreshing shadow maps.
            let urgent = if settling { 1.2 } else { 1.04 };
            let wait = if predicted > target * urgent { 2 } else { 6 };
            if self.over >= wait || ratio > 2. {
                let jump = (((predicted / target) - 1.) * 12.).ceil().clamp(1., 12.) as u8;
                f32::from(self.back_off(current.floor() as u8, work, predicted, target, jump))
            } else {
                current
            }
        } else {
            self.over = 0;
            let load = predicted.max(ms);
            let floor = self.retry_floor(step, work, target, load);
            let ordinary = self.recovery_step(step, floor, load, base);
            let ramp = sharpen.filter(|_| !entering).map_or(current, |s| {
                let room = ((1. - load / target) * 5.).clamp(0., 1.);
                current - s.ramp.clamp(0., 1.) * f32::from(self.ramp_steps.max(step)) * room
            });
            ramp.min(f32::from(ordinary))
                .max(f32::from(floor))
                .min(current)
        };
        if next < current {
            self.settling = 4;
        } else if next > current {
            self.base_step = self.base_step.max(next as u8);
            self.settling = 0;
        }
        self.timing.sharpen_step = sharpen.map(|_| next);
        self.timing.step = next.ceil() as u8;
        if self.timing.step != step {
            self.filtered = None;
            self.over = 0;
        }
        self.timing
    }

    fn recovery_step(&mut self, step: u8, floor: u8, load: f32, base: f32) -> u8 {
        let (wait, gain) = if load < base * 0.5 {
            (3, 4)
        } else if load < base * 0.8 {
            (4, 2)
        } else if load < base * 0.98 {
            (4, 1)
        } else {
            self.under = 0;
            return step;
        };
        self.under = self.under.saturating_add(1);
        let gain = if self.under >= wait {
            self.under = 0;
            gain
        } else {
            0
        };
        self.base_step = self.base_step.saturating_sub(gain).max(floor).min(step);
        step.saturating_sub(gain)
    }

    fn back_off(&mut self, step: u8, work: f32, cost: f32, target: f32, jump: u8) -> u8 {
        let retry = self.slow.as_ref().filter(|s| s.step == step);
        let hold = retry.map_or(24, |s| (s.hold * 4).min(384));
        let jump = if retry.is_some() { 1 } else { jump };
        self.slow = Some(Slow {
            step,
            work,
            retry_ms: cost.min(target * 1.1),
            at_floor: None,
            floor_samples: 0,
            hold,
            remaining: hold,
        });
        (step + jump).min(Timing::STEPS)
    }

    fn retry_floor(&mut self, step: u8, work: f32, target: f32, load: f32) -> u8 {
        let Some(slow) = &mut self.slow else { return 0 };
        // Estimate the cost at the held step after the first redraws.
        let cheaper = if step == slow.step + 1 && load < target * 0.98 {
            slow.floor_samples = slow.floor_samples.saturating_add(1);
            slow.floor_samples >= 4 && load < *slow.at_floor.get_or_insert(load) * 0.7
        } else {
            false
        };
        if cheaper
            || step < slow.step
            || target > slow.retry_ms
            || (work > 0. && work < slow.work * 0.85)
        {
            self.slow = None;
            return 0;
        }
        if load < target * 0.98 {
            slow.remaining = slow.remaining.saturating_sub(1);
        }
        if slow.remaining > 0 {
            slow.step + 1
        } else if step > slow.step {
            // Try the failed step on its own before going any finer.
            slow.step
        } else {
            0
        }
    }
}

/// GPU memory in bytes for sky occlusion, voxel shadows and point lights across all cameras.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LightMemory {
    /// Each camera's copy of the scene data used to calculate lighting.
    pub sources: u64,
    /// Grids that track how much light the scene blocks. All effects on a camera share them.
    pub grids: u64,
    /// Samples of how much sky is visible from points near each camera.
    pub probes: u64,
    /// Temporary images used to darken areas where the scene blocks the sky.
    pub scratch: u64,
    /// Sun shadow images at full or half resolution.
    pub shadows: u64,
    /// Bytes already counted above that the renderer can free if it exceeds the budget.
    /// Keeping them lets you switch effects back on faster.
    pub unused: u64,
}

impl LightMemory {
    /// Total bytes allocated for lighting, including data kept for reuse.
    pub fn total(self) -> u64 {
        [
            self.sources,
            self.grids,
            self.probes,
            self.scratch,
            self.shadows,
        ]
        .into_iter()
        .fold(0, u64::saturating_add)
    }

    /// Bytes required by the effects currently in use.
    pub fn needed(self) -> u64 {
        self.total().saturating_sub(self.unused)
    }
}

/// Categories counted by the shared memory policy. Values are bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Memory {
    /// Resident models, including coarse fallbacks and streamed content.
    pub models: u64,
    pub lists: u64,
    /// Cached shadow maps for models. See [`Self::lighting`] for voxel shadows.
    pub shadows: u64,
    pub far: u64,
    pub lighting: LightMemory,
    pub extra: u64,
}

impl Memory {
    pub fn total(self) -> u64 {
        [
            self.models,
            self.lists,
            self.shadows,
            self.far,
            self.lighting.total(),
            self.extra,
        ]
        .into_iter()
        .fold(0, u64::saturating_add)
    }

    /// Budget in bytes for all model data, including models already loaded.
    /// Models can use the space reserved for lighting effects that are off.
    pub fn for_models(self, limit: u64) -> u64 {
        let others = Self { models: 0, ..self }.total();
        limit.saturating_sub(others.saturating_sub(self.lighting.unused))
    }

    /// Returns the bytes left in `limit` after reserving space for active lighting effects and
    /// the `pinned` bytes of model data that must stay loaded. Draw lists, stored shadows, distant
    /// meshes and extra model detail share the remainder.
    pub fn working(self, limit: u64, pinned: u64) -> u64 {
        limit.saturating_sub(pinned.saturating_add(self.lighting.needed()))
    }

    /// Bytes above `limit`, or zero if the total fits.
    pub fn over(self, limit: u64) -> u64 {
        self.total().saturating_sub(limit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn bonus(rate: f32) -> Option<SharpenFrame> {
        Some(SharpenFrame {
            extra: 1.,
            ramp: rate,
        })
    }

    fn measured(c: &mut Controller, ms: f32, rate: Option<f32>) -> Timing {
        let sample = Sample {
            milliseconds: ms,
            work: 1.,
            step: c.timing.step,
        };
        c.advance_with_sharpen(Some(10.), 1., Some(sample), rate.and_then(bonus))
    }

    fn moving() -> Controller {
        let mut c = Controller::default();
        for _ in 0..5 {
            measured(&mut c, 25., None);
        }
        assert_eq!(c.timing.step, 24);
        c
    }

    #[test]
    fn repeated_motion_threshold_crossings_do_not_disable_the_budget() {
        for period in 2..=8 {
            let mut c = Controller::default();
            let mut t = c.advance(Some(16.), 1., None);
            for i in 0..360 {
                let bonus = (i % period != 0).then_some(SharpenFrame {
                    extra: 0.00037,
                    ramp: 1. / 60.,
                });
                let sample = Sample {
                    milliseconds: if i < 20 { 28. } else { 14. },
                    step: t.step,
                    work: 1.,
                };
                t = c.advance_with_sharpen(Some(16.), 1., Some(sample), bonus);
                if i == 19 {
                    assert_eq!(t.step, Timing::STEPS);
                }
            }
            assert_eq!(t.step, 0);
        }
    }

    #[test]
    fn a_cheaper_view_with_the_same_work_estimate_releases_a_long_hold() {
        let mut c = moving();
        for _ in 0..240 {
            let ms = if c.timing.step < 16 { 19. } else { 8.75 };
            measured(&mut c, ms, None);
        }
        assert_eq!(c.timing.step, 16);
        assert!(c.slow.as_ref().unwrap().remaining > 200);
        for _ in 0..24 {
            measured(&mut c, 3., None);
        }
        assert_eq!(c.timing.step, 0);
    }

    #[test]
    fn a_single_redraw_at_the_held_step_does_not_release_the_hold() {
        let mut c = moving();
        let mut last_step = c.timing.step;
        let mut misses = 0;
        for _ in 0..240 {
            let step = c.timing.step;
            let cost = if step < 16 {
                misses += 1;
                19.
            } else if step == 16 && last_step != 16 {
                9.5
            } else {
                6.
            };
            last_step = step;
            measured(&mut c, cost, None);
        }
        assert_eq!(c.timing.step, 16);
        assert!(misses <= 8, "{misses} expensive frames");
        assert_eq!(c.slow.as_ref().unwrap().hold, 384);
    }

    #[test]
    fn a_fast_ramp_saves_affordable_steps_before_spending_extra_time() {
        let mut c = moving();
        for _ in 0..3 {
            measured(&mut c, 9., Some(0.25));
        }
        assert_eq!(c.timing.step, 12);
        assert_eq!(measured(&mut c, 9., Some(0.25)).step, 6);
        measured(&mut c, 18., Some(0.25));
        assert_eq!(measured(&mut c, 18., None).step, 12);
    }

    #[test]
    fn normal_recovery_uses_two_spare_milliseconds_even_with_changing_work() {
        let mut c = Controller::default();
        let mut t = c.advance(Some(16.), 1., None);
        for i in 0..180 {
            let work = 1. + i as f32 / 100.;
            let cost = match i {
                0..6 => 40.,
                6..16 => 16.,
                _ => 14.,
            };
            let sample = Sample {
                milliseconds: cost,
                step: t.step,
                work,
            };
            let last = t.step;
            t = c.advance(Some(16.), work + 0.01, Some(sample));
            if (6..16).contains(&i) {
                assert_eq!(t.step, Timing::STEPS);
            }
            if i >= 16 {
                assert!(last - t.step <= 1);
            }
            assert_eq!(t.target_ms, Some(16.));
            assert_eq!(t.sharpen_step, None);
        }
        assert_eq!(t.step, 0);
    }

    #[test]
    fn delayed_samples_find_an_affordable_step_near_the_target() {
        let mut c = Controller::default();
        let mut history = vec![c.advance(Some(16.), 1., None); 4];
        for i in 0..320 {
            let step = history[i].step;
            let ms = if i < 16 {
                33.
            } else {
                18. - 0.125 * f32::from(step)
            };
            let sample = Sample {
                milliseconds: ms,
                work: 1.,
                step,
            };
            history.push(c.advance(Some(16.), 1., Some(sample)));
        }
        assert!(history[200..].iter().all(|t| t.step == 18));
        assert_eq!(history.last().unwrap().measured_ms, Some(15.75));
    }

    #[test]
    fn repeated_expensive_boundary_backs_off_then_recovers_when_the_scene_changes() {
        let mut c = moving();
        let mut misses = 0;
        for i in 0..400 {
            let cost = if c.timing.step < 16 { 19. } else { 8.75 };
            if i > 60 {
                misses += usize::from(cost > 10.);
            }
            measured(&mut c, cost, None);
        }
        assert!((2..=6).contains(&misses), "{misses}");
        assert_eq!(c.timing.step, 16);
        for _ in 0..80 {
            let sample = Sample {
                milliseconds: 8.75,
                work: 0.5,
                step: c.timing.step,
            };
            c.advance(Some(10.), 0.5, Some(sample));
        }
        assert_eq!(c.timing.step, 0);
    }

    #[test]
    fn a_short_redraw_after_refinement_does_not_lock_out_an_affordable_level() {
        let mut c = moving();
        // Crossing a shadow boundary can change the quality within one integer step.
        let rate = Some(1. / 128.);
        measured(&mut c, 15., rate);
        let finer = measured(&mut c, 15., rate);
        assert_eq!(finer.step, 24);
        assert!(finer.sharpen_step.unwrap() < 24.);
        for ms in [21., 22., 21.5, 22.] {
            assert_eq!(measured(&mut c, ms, rate).pressure(), finer.pressure());
        }
        for _ in 0..5 {
            measured(&mut c, 16., rate);
        }
        assert!(c.timing.pressure() < finer.pressure());
        for _ in 0..6 {
            measured(&mut c, 23., rate);
        }
        assert!(c.timing.pressure() > finer.pressure());
    }

    #[test]
    fn bonus_changes_keep_the_feedback_and_respect_the_new_limit() {
        let mut c = moving();
        let mut advance = |extra, ms| {
            let sample = Sample {
                milliseconds: ms,
                work: 1.,
                step: c.timing.step,
            };
            c.advance_with_sharpen(
                Some(10.),
                1.,
                Some(sample),
                Some(SharpenFrame { extra, ramp: 0.1 }),
            )
        };
        assert_eq!(advance(0.5, 11.).target_ms, Some(15.));
        let first = advance(0.45, 11.);
        assert_eq!(first.measured_ms, Some(11.));
        assert!(first.step < 24);
        assert_eq!(advance(0.2, 12.).pressure(), first.pressure());
        advance(0.15, 14.);
        let over = advance(0.1, 14.);
        assert_eq!(over.target_ms, Some(11.));
        assert!(over.pressure() > first.pressure());
    }

    #[test]
    fn low_motion_keeps_improvements_affordable_on_the_ordinary_budget() {
        let mut c = moving();
        for _ in 0..80 {
            measured(&mut c, 4., Some(0.001));
        }
        assert_eq!(c.timing.step, 0);
        let back = measured(&mut c, 4., None);
        assert_eq!(back.target_ms, Some(10.));
        assert_eq!(back.step, 0);
    }

    #[test]
    fn sharpen_is_continuous_and_motion_restores_the_saved_step() {
        let mut c = moving();
        let before = c.timing;
        let rate = Some(1. / 64.);
        let entering = measured(&mut c, 40., rate);
        assert_eq!(entering.target_ms, Some(20.));
        assert_eq!(entering.measured_ms, None);
        assert_eq!(entering.pressure(), before.pressure());
        let first = measured(&mut c, 10., rate);
        assert_eq!(first.step, before.step);
        assert!(
            first.quality(ViewQuality::MAX, None).triangle_error
                < before.quality(ViewQuality::MAX, None).triangle_error
        );
        for _ in 1..32 {
            measured(&mut c, 10., rate);
        }
        assert_eq!(c.timing.sharpen_step, Some(12.));
        for _ in 32..64 {
            measured(&mut c, 10., rate);
        }
        assert_eq!(c.timing.quality(ViewQuality::MAX, None), ViewQuality::MAX);
        let restored = measured(&mut c, 35., None);
        assert_eq!(restored.step, before.step);
        assert_eq!(restored.target_ms, before.target_ms);
        assert_eq!(restored.measured_ms, None);
        assert_eq!(restored.sharpen_step, None);
    }

    #[test]
    fn an_overrun_at_a_fractional_step_can_restore_the_coarsest_shadows() {
        let mut c = moving();
        for _ in 0..2 {
            measured(&mut c, 25., None);
        }
        let rate = Some(1. / 128.);
        let minimum = measured(&mut c, 10., rate);
        let finer = measured(&mut c, 14., rate);
        assert_eq!(finer.step, Timing::STEPS);
        assert!(finer.pressure() < minimum.pressure());
        for _ in 0..3 {
            measured(&mut c, 30., rate);
        }
        assert_eq!(c.timing.quality(ViewQuality::MAX, None), ViewQuality::LOW);
        assert_eq!(measured(&mut c, 14., rate).pressure(), 1.);
    }

    #[test]
    fn sharpen_slows_at_the_limit_and_never_banks_unused_time() {
        let mut c = moving();
        let rate = Some(0.125);
        measured(&mut c, 10., rate);
        let slow = measured(&mut c, 18., rate);
        assert!(slow.sharpen_step.unwrap() > 21. && slow.sharpen_step.unwrap() < 24.);
        for _ in 0..30 {
            assert_eq!(measured(&mut c, 20., rate).sharpen_step, slow.sharpen_step);
        }
        let resumed = measured(&mut c, 6., rate).sharpen_step.unwrap();
        assert!((slow.sharpen_step.unwrap() - resumed - 3.).abs() < 0.001);
        let missing = c.advance_with_sharpen(Some(10.), 1., None, rate.and_then(bonus));
        assert_eq!(missing.sharpen_step, Some(resumed));
        let stale = Sample {
            step: 32,
            work: 1.,
            milliseconds: 1.,
        };
        assert_eq!(
            c.advance_with_sharpen(Some(10.), 1., Some(stale), rate.and_then(bonus))
                .sharpen_step,
            Some(resumed)
        );
        for _ in 0..3 {
            measured(&mut c, 28., rate);
        }
        assert!(c.timing.sharpen_step.unwrap() > resumed);
        assert_eq!(c.advance(None, 1., None), Timing::default());
    }

    #[test]
    fn sharpen_remembers_a_too_expensive_level_before_retrying() {
        let mut c = moving();
        let rate = Some(1.);
        measured(&mut c, 10., rate);
        assert_eq!(measured(&mut c, 10., rate).step, 0);
        for _ in 0..3 {
            measured(&mut c, 35., rate);
        }
        for _ in 0..20 {
            assert!(measured(&mut c, 12., rate).step >= 1);
        }
        for _ in 0..10 {
            measured(&mut c, 12., rate);
        }
        assert_eq!(c.timing.step, 0);
    }

    #[test]
    fn instant_sharpen_still_requires_headroom() {
        let mut c = moving();
        measured(&mut c, 10., Some(1.));
        assert_eq!(measured(&mut c, 20., Some(1.)).step, 24);
        assert_eq!(measured(&mut c, 3., Some(1.)).step, 0);
        assert_eq!(c.advance(Some(20.), 1., None).step, 24);
        assert_eq!(
            c.advance_with_sharpen(None, 1., None, bonus(1.)),
            Timing::default()
        );
    }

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
    fn memory_limits_have_a_minimum() {
        let limit = |memory_bytes| {
            let budget = Budget {
                memory_bytes,
                ..Budget::default()
            };
            budget.memory_limit()
        };
        let least = 256 << 20;
        assert_eq!(Budget::LEAST_MEMORY, least);
        for small in [0, 1, 32 << 20, least - 1, least] {
            assert_eq!(limit(Some(small)), Some(least), "{small}");
        }
        for large in [least + 1, 512 << 20, u64::MAX] {
            assert_eq!(limit(Some(large)), Some(large));
        }
        assert_eq!(limit(None), None);

        // With the minimum disabled, even a zero-byte limit stays unchanged.
        for memory_bytes in [None, Some(0), Some(1), Some(least + 1)] {
            let budget = Budget {
                memory_bytes,
                tiny_memory_for_checks: true,
                ..Budget::default()
            };
            assert_eq!(budget.memory_limit(), memory_bytes);
        }
    }

    #[test]
    fn memory_floor_is_saturating() {
        let m = Memory {
            models: 10,
            lists: 7,
            shadows: 2,
            far: 4,
            extra: 5,
            ..Memory::default()
        };
        assert_eq!(m.total(), 28);
        assert_eq!(m.for_models(8), 0);
        assert_eq!(m.for_models(20), 2);
    }

    #[test]
    fn models_share_the_limit_with_lighting_in_use() {
        let lighting = LightMemory {
            sources: 1,
            grids: 10,
            probes: 2,
            scratch: 30,
            shadows: 7,
            unused: 0,
        };
        let m = Memory {
            models: 100,
            lists: 5,
            lighting,
            ..Memory::default()
        };
        assert_eq!((m.total(), m.lighting.needed()), (155, 50));
        assert_eq!([m.for_models(155), m.over(155)], [100, 0]);
        // With 50 bytes of lighting and a 40-byte limit, no room remains for models.
        assert_eq!([m.for_models(40), m.over(40)], [0, 115]);
        // Reserve 50 bytes for lighting and 20 for models. A budget below 70 leaves nothing.
        assert_eq!([m.working(155, 20), m.working(60, 20)], [85, 0]);

        // The total stays the same, but models can reclaim 32 bytes from lighting.
        let m = Memory {
            lighting: LightMemory {
                unused: 32,
                ..lighting
            },
            ..m
        };
        assert_eq!((m.total(), m.lighting.needed()), (155, 18));
        assert_eq!([m.for_models(155), m.working(155, 20)], [132, 117]);
    }
}
