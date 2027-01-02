//! Measures how long the preview takes to draw. Nothing is measured while the times are hidden.
use bevy::{
    core_pipeline::{Core3d, Core3dSystems},
    pbr::{EARLY_SHADOW_PASS, per_view_shadow_pass},
    prelude::*,
    render::{
        ExtractSchedule, MainWorld, RenderApp,
        renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
        view::ViewTarget,
    },
    time::Real,
};
use bevy_lodlets::{LodModelSettings, StepReport, StepTimes};
use lodlets_wgpu::draw::{After, Elapsed, GpuTimer};
use std::collections::VecDeque;

/// How many seconds the graph covers.
pub const SPAN: f64 = 5.;
/// Averages cover this many seconds.
const WINDOW: f64 = 1.;
/// Skip new GPU measurements while this many are on their way.
const MOST_WAITING: usize = 8;

/// Installs the timers, which stay off until [`Timings::shown`] is set.
pub fn install(app: &mut App) {
    app.init_resource::<Timings>().add_systems(Update, frames);
    app.sub_app_mut(RenderApp)
        .add_systems(ExtractSchedule, exchange)
        .add_systems(
            Core3d,
            (
                begin
                    .before(Core3dSystems::Prepass)
                    .before(per_view_shadow_pass::<EARLY_SHADOW_PASS>),
                finish.after(Core3dSystems::PostProcess),
            )
                .run_if(resource_exists::<Probe>),
        );
}

/// Milliseconds with the time in seconds when each was measured.
#[derive(Default)]
pub struct Series(VecDeque<(f64, f32)>);

/// The average over the last second and the slowest frame of that second.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Recent {
    pub mean: f32,
    pub slowest: f32,
}

impl Series {
    fn push(&mut self, now: f64, ms: f32) {
        self.0.push_back((now, ms));
        while self.0.front().is_some_and(|(at, _)| now - at > SPAN) {
            self.0.pop_front();
        }
    }

    /// Summarizes the last second, or the last frame if it took longer than that. Returns `None`
    /// if nothing has been measured yet.
    pub fn recent(&self, now: f64) -> Option<Recent> {
        let last = self.0.back()?.1;
        let (mut sum, mut count, mut slowest) = (0., 0., 0f32);
        let window = self.0.iter().rev().take_while(|(at, _)| now - at <= WINDOW);
        for &(_, ms) in window {
            sum += ms;
            count += 1.;
            slowest = slowest.max(ms);
        }
        Some(if count == 0. {
            Recent {
                mean: last,
                slowest: last,
            }
        } else {
            Recent {
                mean: sum / count,
                slowest,
            }
        })
    }

    /// Every measurement, oldest first, as its age in seconds and its milliseconds.
    pub fn points(&self, now: f64) -> impl Iterator<Item = (f64, f32)> {
        self.0.iter().map(move |&(at, ms)| (now - at, ms))
    }
}

/// What Studio shows about the time each frame takes.
#[derive(Resource, Default)]
pub struct Timings {
    pub shown: bool,
    /// Also measure triangles, voxels and shadows on the GPU. This can slow down the frame.
    pub split: bool,
    /// The GPU can't measure time. Only the time between frames and the CPU time are known.
    pub unsupported: bool,
    /// Seconds since Studio started, at the latest frame.
    pub now: f64,
    /// GPU time of the preview, without Studio's own interface.
    pub gpu: Series,
    /// Time from one frame to the next, which includes waiting for the screen.
    pub frame: Series,
    /// CPU time that LODlets takes to prepare and record a frame.
    pub cpu: Series,
    /// GPU times of triangles, voxels and shadows, in the order of [`PARTS`].
    pub parts: [Series; 3],
}

/// Names of [`Timings::parts`].
pub const PARTS: [&str; 3] = ["Triangles", "Voxels", "Shadows"];

/// Finds the entry of [`PARTS`] that a GPU step counts towards.
fn part(step: &str) -> Option<usize> {
    match step {
        _ if step.contains("shadow") => Some(2),
        _ if step.contains("voxel") => Some(1),
        _ if step.contains("meshlet") => Some(0),
        _ => None,
    }
}

impl Timings {
    fn add_parts(&mut self, steps: &[(&'static str, f64)]) {
        let mut sums = [0.; 3];
        for &(step, ms) in steps {
            if let Some(part) = part(step) {
                sums[part] += ms as f32;
            }
        }
        for (series, ms) in self.parts.iter_mut().zip(sums) {
            series.push(self.now, ms);
        }
    }
}

fn frames(mut timings: ResMut<Timings>, time: Res<Time<Real>>) {
    if !timings.shown {
        return;
    }
    timings.now = time.elapsed_secs_f64();
    let now = timings.now;
    timings.frame.push(now, time.delta_secs() * 1e3);
}

/// The timers in the render world. Only exists while the times are shown.
#[derive(Resource)]
struct Probe {
    timer: Option<GpuTimer>,
    steps: StepTimes,
    split: bool,
    waiting: VecDeque<Measured>,
}

/// One frame's GPU times. They arrive a few frames late.
#[derive(Default)]
struct Measured {
    elapsed: Option<Elapsed>,
    report: Option<StepReport>,
    ms: Option<f32>,
    steps: Option<Vec<(&'static str, f64)>>,
}

impl Measured {
    /// Returns false while a time is still on its way. Lost times are left out.
    fn arrived(&mut self, period: f32) -> bool {
        if let Some(elapsed) = &mut self.elapsed {
            match elapsed.take(period) {
                Ok(None) => return false,
                Ok(ms) => self.ms = ms,
                Err(_) => {}
            }
            self.elapsed = None;
        }
        if let Some(report) = &mut self.report {
            match report.take(period) {
                Ok(None) => return false,
                Ok(steps) => self.steps = steps,
                Err(_) => {}
            }
            self.report = None;
        }
        true
    }
}

/// Starts and stops the timers, and hands their results to the interface.
fn exchange(
    mut main: ResMut<MainWorld>,
    mut commands: Commands,
    probe: Option<ResMut<Probe>>,
    (device, queue): (Res<RenderDevice>, Res<RenderQueue>),
) {
    // Timing the steps adds work to the interval that the time budget measures.
    let budget = main
        .resource::<LodModelSettings>()
        .budget
        .target()
        .is_some();
    let mut timings = main.resource_mut::<Timings>();
    let split = timings.split && !budget;
    if !timings.shown {
        if probe.is_some() {
            commands.remove_resource::<Probe>();
            commands.remove_resource::<StepTimes>();
            let split = timings.split;
            *timings = Timings { split, ..default() };
        }
        return;
    }

    // Start over when the split is turned on or off.
    let device = device.wgpu_device();
    let Some(mut probe) = probe.filter(|probe| probe.split == split) else {
        let steps = if split {
            StepTimes::with_stamps(device)
        } else {
            StepTimes::default()
        };
        let timer = GpuTimer::new(device);
        timings.unsupported = timer.is_none();
        timings.parts = default();
        commands.insert_resource(steps.clone());
        commands.insert_resource(Probe {
            timer,
            steps,
            split,
            waiting: default(),
        });
        return;
    };

    // Collect the CPU times of the last frame and every GPU time that has arrived.
    let now = timings.now;
    let cpu: f64 = probe.steps.take_cpu().iter().map(|(_, ms)| ms).sum();
    timings.cpu.push(now, cpu as f32);
    probe.steps.clear();
    let period = queue.get_timestamp_period();
    while let Some(frame) = probe.waiting.front_mut() {
        if !frame.arrived(period) {
            break;
        }
        if let Some(ms) = frame.ms {
            timings.gpu.push(now, ms);
        }
        if let Some(steps) = &frame.steps {
            timings.add_parts(steps);
        }
        probe.waiting.pop_front();
    }
}

fn begin(
    target: ViewQuery<&ViewTarget>,
    probe: Res<Probe>,
    device: Res<RenderDevice>,
    mut ctx: RenderContext,
) {
    if let Some(timer) = &probe.timer {
        let after = After::Color(target.into_inner().main_texture_view());
        timer.begin(device.wgpu_device(), ctx.command_encoder(), after);
    }
}

fn finish(
    target: ViewQuery<&ViewTarget>,
    mut probe: ResMut<Probe>,
    device: Res<RenderDevice>,
    mut ctx: RenderContext,
) {
    if probe.waiting.len() >= MOST_WAITING {
        return;
    }
    let (device, encoder) = (device.wgpu_device(), ctx.command_encoder());
    let after = After::Color(target.into_inner().main_texture_view());
    let timer = probe.timer.as_ref();
    let measured = Measured {
        elapsed: timer.map(|timer| timer.end(device, encoder, after)),
        report: probe.steps.record(device, encoder),
        ..default()
    };
    probe.waiting.push_back(measured);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recent_times_cover_the_last_second() {
        let mut series = Series::default();
        assert_eq!(series.recent(0.), None);
        for (at, ms) in [(0., 90.), (9., 50.), (9.5, 4.), (10., 8.)] {
            series.push(at, ms);
        }
        let recent = |now| series.recent(now).unwrap();
        assert_eq!((recent(10.).mean, recent(10.).slowest), (62. / 3., 50.));
        assert_eq!((recent(10.2).mean, recent(10.2).slowest), (6., 8.));
        // A frame that takes longer than a second still counts.
        assert_eq!((recent(12.).mean, recent(12.).slowest), (8., 8.));
        // The graph forgets what is older than its span.
        assert_eq!(series.points(10.).count(), 3);
        assert_eq!(series.points(10.).next(), Some((1., 50.)));
    }

    #[test]
    fn every_drawing_step_counts_towards_one_part() {
        for (step, name) in [
            ("choose voxels", "Voxels"),
            ("draw camera voxels", "Voxels"),
            ("draw shadow voxels", "Shadows"),
            ("choose meshlets", "Triangles"),
            ("draw camera meshlets", "Triangles"),
            ("draw shadow meshlets", "Shadows"),
            ("draw meshlets that were hidden", "Triangles"),
            ("add stored shadows", "Shadows"),
        ] {
            assert_eq!(part(step).map(|i| PARTS[i]), Some(name), "{step}");
        }
        assert_eq!(part("move pages"), None);

        let mut timings = Timings::default();
        timings.add_parts(&[
            ("choose voxels", 1.),
            ("draw shadow voxels", 4.),
            ("draw camera voxels", 2.),
        ]);
        let means = timings.parts.each_ref().map(|p| p.recent(0.).unwrap().mean);
        assert_eq!(means, [0., 3., 4.]);
    }
}
