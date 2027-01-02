//! Estimate camera-induced screen motion without reading back the depth buffer.
use crate::draw::{FrameView, Scene, Sharpen, ViewId};
use glam::{DVec2, DVec4, Mat4, UVec4, Vec4Swizzles};
use lodlets::budget::SharpenFrame;
use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};

type Pose = (ViewId, Mat4, UVec4);

#[derive(Default)]
pub(super) struct Cameras {
    previous: Vec<Pose>,
    current: Vec<Pose>,
    clock: Option<(Instant, Instant)>,
    motion: VecDeque<(Instant, Duration, f32)>,
    fast: bool,
}

impl Cameras {
    /// Wait for a complete measurement so loading time cannot trigger Sharpen.
    pub fn update(
        &mut self,
        settings: Sharpen,
        views: impl IntoIterator<Item = FrameView>,
        scene: Option<&Scene>,
        measured: bool,
        now: Instant,
    ) -> Option<SharpenFrame> {
        std::mem::swap(&mut self.previous, &mut self.current);
        self.current.clear();
        for view in views {
            let camera = view.camera;
            if !camera.shadow && camera.viewport.z > 0 && camera.viewport.w > 0 {
                self.current
                    .push((view.id, camera.clip_from_world, camera.viewport));
            }
        }
        self.current.sort_unstable_by_key(|(id, ..)| id.0);
        let Some((since, last)) = self
            .clock
            .filter(|_| !self.current.is_empty() && self.previous.len() == self.current.len())
        else {
            self.motion.clear();
            self.fast = false;
            self.clock = (measured && !self.current.is_empty()).then_some((now, now));
            return None;
        };
        let dt = now.duration_since(last);
        let pixels = self
            .previous
            .iter()
            .zip(&self.current)
            .map(|(old, new)| displacement(*old, *new, scene))
            .fold(0., f32::max);
        let speed = self.speed(pixels, dt, now);
        self.fast = speed >= if self.fast { 84. } else { 96. };
        if self.fast {
            self.clock = measured.then_some((now, now));
            return None;
        }
        self.clock = Some((since, now));
        let elapsed = now.duration_since(since).checked_sub(settings.delay)?;
        let t = ((96. - speed) / 90.).min(1.);
        let extra = f32::from(settings.extra_percent.min(100)) * 0.01 * t * t * (3. - 2. * t);
        let ramp = if settings.ramp.is_zero() {
            1.
        } else if dt > Duration::from_millis(250) {
            0.
        } else {
            (dt.min(elapsed).as_secs_f64() / settings.ramp.as_secs_f64()).min(1.) as f32
        };
        Some(SharpenFrame { extra, ramp })
    }

    /// Average small mouse movements over 100 ms. Large, fast changes
    /// and changes of viewport or camera take effect immediately.
    fn speed(&mut self, pixels: f32, dt: Duration, now: Instant) -> f32 {
        const WINDOW: Duration = Duration::from_millis(100);
        if !pixels.is_finite() || (pixels >= 4. && pixels > 192. * dt.as_secs_f32()) {
            self.motion.clear();
            return f32::INFINITY;
        }
        while self
            .motion
            .front()
            .is_some_and(|(at, ..)| now.duration_since(*at) >= WINDOW)
        {
            self.motion.pop_front();
        }
        if pixels > 0. {
            self.motion.push_back((now, dt, pixels));
        }
        let distance = self
            .motion
            .iter()
            .map(|&(end, span, px)| {
                let overlap = WINDOW - now.duration_since(end);
                if span <= overlap {
                    px
                } else {
                    px * overlap.as_secs_f32() / span.as_secs_f32()
                }
            })
            .sum::<f32>();
        distance / WINDOW.as_secs_f32()
    }
}

/// Reproject points across the current viewport into the previous frame. Off-centre
/// points catch zoom and roll even when the centre of the view stays fixed.
fn displacement(old: Pose, new: Pose, scene: Option<&Scene>) -> f32 {
    let (id, clip, viewport) = new;
    if id != old.0 || viewport != old.2 || !clip.is_finite() {
        return f32::INFINITY;
    }
    if clip == old.1 {
        return 0.;
    }
    let current = clip.as_dmat4();
    if current.determinant() == 0. {
        return f32::INFINITY;
    }
    let previous = old.1.as_dmat4() * current.inverse();
    let depth = f64::from(scene.and_then(|s| view_depth(clip, s)).unwrap_or(0.01));
    let scale = viewport.zw().as_dvec2() * 0.5;
    let mut largest = 0_f64;
    for (x, y) in [(0., 0.), (-0.7, -0.7), (-0.7, 0.7), (0.7, -0.7), (0.7, 0.7)] {
        let p = previous * DVec4::new(x, y, depth, 1.);
        if !p.is_finite() || p.w <= 0. {
            return f32::INFINITY;
        }
        let delta = (p.xy() / p.w - DVec2::new(x, y)) * scale;
        largest = largest.max(delta.length_squared());
    }
    largest.sqrt() as f32
}

/// Use the nearer quartile of object origins in the view. Bound the work even
/// in a large forest and avoid a single close object dominating a landscape.
fn view_depth(clip: Mat4, scene: &Scene) -> Option<f32> {
    let mut depths = [0.; 128];
    let mut n = 0;
    let stride = scene.slots().div_ceil(depths.len()).max(1);
    for i in (0..scene.slots()).step_by(stride) {
        let Some(entry) = scene.get(i as u32) else {
            continue;
        };
        let p = clip * entry.object.world.w_axis;
        if p.z > 0. && p.z <= p.w && p.x.abs() <= p.w && p.y.abs() <= p.w {
            depths[n] = p.z / p.w;
            n += 1;
        }
    }
    if n == 0 {
        return None;
    }
    let (_, depth, _) = depths[..n].select_nth_unstable_by(n - 1 - n / 4, f32::total_cmp);
    Some(*depth)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw::{Camera, Pattern};
    use glam::{DMat4, UVec2};

    fn view(id: u64) -> FrameView {
        FrameView::new(
            ViewId([id, 0, 0]),
            Camera::new(DMat4::IDENTITY, Mat4::IDENTITY, UVec2::splat(800)),
        )
    }

    #[test]
    fn wait_for_load_and_delay_then_use_real_time() {
        let mut cameras = Cameras::default();
        let t = Instant::now();
        let settings = Sharpen {
            enabled: true,
            extra_percent: 100,
            delay: Duration::from_millis(750),
            ramp: Duration::from_secs(10),
        };
        let mut frame = |ms, measured| {
            cameras
                .update(
                    settings,
                    [view(0)],
                    None,
                    measured,
                    t + Duration::from_millis(ms),
                )
                .map(|s| s.ramp)
        };
        assert_eq!(frame(0, false), None);
        assert_eq!(frame(4000, true), None);
        assert_eq!(frame(4749, true), None);
        assert_eq!(frame(4850, true), Some(0.01));
        assert_eq!(frame(5100, true), Some(0.025));
        assert_eq!(frame(7100, true), Some(0.));
        assert_eq!(frame(7150, true), Some(0.005));
    }

    #[test]
    fn slow_motion_gets_a_partial_allowance_independent_of_frame_rate() {
        let settings = Sharpen {
            enabled: true,
            extra_percent: 50,
            delay: Duration::from_millis(500),
            ramp: Duration::from_secs(2),
        };
        for ms in [10, 17, 20, 33, 50] {
            let mut cameras = Cameras::default();
            let t = Instant::now();
            let mut frame = |elapsed: u64, pixels: f32| {
                let mut v = view(1);
                v.camera.clip_from_world.w_axis.x = pixels / 400.;
                cameras.update(
                    settings,
                    [v],
                    None,
                    true,
                    t + Duration::from_millis(elapsed),
                )
            };
            for elapsed in (0..500).step_by(ms) {
                assert!(frame(elapsed, elapsed as f32 * 0.051).is_none());
            }
            let halfway = frame(500, 25.5).unwrap();
            assert!((halfway.extra - 0.25).abs() < 1e-4);
            let slowing = frame(500 + ms as u64, 25.5).unwrap();
            assert!(slowing.extra > halfway.extra && slowing.extra < 0.5);
            assert_eq!(slowing.ramp, ms as f32 / 2000.);
            let stopped = frame(600, 25.5).unwrap();
            assert_eq!(stopped.extra, 0.5);
            assert!(frame(700, 45.5).is_none());
            assert!(frame(900, 45.5).is_none());
        }
    }

    #[test]
    fn sparse_mouse_counts_keep_a_partial_allowance_through_a_slow_pan() {
        let mut cameras = Cameras::default();
        let t = Instant::now();
        let settings = Sharpen {
            enabled: true,
            delay: Duration::from_millis(200),
            ..Default::default()
        };
        for i in 0..120 {
            let mut v = view(1);
            v.camera.clip_from_world.w_axis.x = (i / 10) as f32 * 3. / 400.;
            let b = cameras.update(settings, [v], None, true, t + Duration::from_millis(10 * i));
            if i >= 20 {
                let extra = b.unwrap().extra;
                assert!(extra > 0.8 && extra < 0.85, "{extra}");
            }
        }
    }

    #[test]
    fn the_same_pan_moves_nearby_scenery_further_across_the_screen() {
        use crate::draw::{HandoffMode, Object, ObjectId};
        use glam::{Vec3, camera::rh::proj::directx::perspective_infinite_reverse};
        let lens = perspective_infinite_reverse(std::f32::consts::FRAC_PI_2, 1., 0.1);
        let v = view(1);
        let pose = |clip| (v.id, clip, v.camera.viewport);
        let old = pose(lens * Mat4::from_translation(Vec3::X));
        let pan = |distance| {
            let mut scene = Scene::default();
            scene.insert(Object {
                id: ObjectId(0),
                look: Some(0),
                world: Mat4::from_translation(-Vec3::Z * distance),
                mode: HandoffMode::Auto,
                seed: 0,
                shadows: true,
                error_scale: 1.,
                voxel_scale: 1.,
                reach: 0.,
                strength: 0.,
                custom: [0; 4],
            });
            displacement(old, pose(lens), Some(&scene))
        };
        assert!((pan(10.) - 40.).abs() < 1e-4);
        assert!((pan(100.) - 4.).abs() < 1e-4);
        let roll = pose(lens * Mat4::from_rotation_z(0.1));
        assert!(displacement(roll, pose(lens), None) > 30.);
        assert!(displacement(old, pose(Mat4::ZERO), None).is_infinite());
    }

    #[test]
    fn any_camera_can_resume_motion_but_jitter_and_shadows_do_not_count() {
        let mut cameras = Cameras::default();
        let mut t = Instant::now();
        let mut frame = |views: &[FrameView]| {
            t += Duration::from_millis(16);
            let settings = Sharpen {
                enabled: true,
                extra_percent: 100,
                delay: Duration::ZERO,
                ramp: Duration::ZERO,
            };
            cameras
                .update(settings, views.iter().copied(), None, true, t)
                .map(|s| s.extra)
        };
        let a = view(1);
        let mut b = view(2);
        let mut shadow = view(3);
        shadow.camera.shadow = true;
        assert_eq!(frame(&[a, b]), None);
        b.camera.clip_from_view.z_axis.x += 0.001;
        b.pattern = Pattern::Frame(55);
        assert_eq!(frame(&[b, shadow, a]), Some(1.));
        b.camera.clip_from_world.w_axis.x += 0.01;
        assert_eq!(frame(&[b, a]), None);
        assert_eq!(frame(&[a, b]), Some(1.));
        b.camera.clip_from_world.x_axis.x *= 2.;
        assert_eq!(frame(&[a, b]), None);
        assert_eq!(frame(&[a, b]), Some(1.));
        b.camera.viewport.z += 1;
        assert_eq!(frame(&[a, b]), None);
        assert_eq!(frame(&[a, b]), Some(1.));
        assert_eq!(frame(&[b]), None);
        assert_eq!(frame(&[b]), Some(1.));
        assert_eq!(frame(&[a]), None);
        assert_eq!(frame(&[shadow]), None);
        assert_eq!(frame(&[]), None);
    }
}
