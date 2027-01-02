//! Track preview performance while the Timings panel is open.
use super::preview::View;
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
use lodlets::{HandoffMode, ViewQuality};
use lodlets_wgpu::draw::{After, Elapsed, GpuTimer};
use std::collections::VecDeque;

/// Seconds of frame history shown on the graph.
pub const SPAN: f64 = 5.;
/// Seconds included in each rolling average.
const WINDOW: f64 = 1.;
/// Maximum number of frames awaiting GPU results before we skip collecting another.
const MOST_WAITING: usize = 8;

/// Set up preview timing. Set [`Timings::shown`] to start collecting samples.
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

/// Preview durations in milliseconds, paired with the time in seconds when Studio logged them.
#[derive(Default)]
pub struct Series(VecDeque<(f64, f32)>);

/// Average and longest recorded duration in milliseconds.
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

    /// Summarize the second ending at `now` in seconds. If no samples fall in that window,
    /// use the latest one. Returns `None` only for an empty series.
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

    /// Yield each sample's age in seconds and duration in milliseconds, oldest first.
    pub fn points(&self, now: f64) -> impl Iterator<Item = (f64, f32)> {
        self.0.iter().map(move |&(at, ms)| (now - at, ms))
    }
}

/// Frame history and comparison settings for the Timings panel.
#[derive(Resource, Default)]
pub struct Timings {
    pub shown: bool,
    /// Request separate GPU times for triangles, voxels and shadows. This can slow drawing.
    pub split: bool,
    /// GPU timing is unavailable, so Studio uses the interval between frames for comparisons.
    pub unsupported: bool,
    /// Elapsed seconds at the latest update with the panel open.
    pub now: f64,
    /// GPU time spent drawing the preview, excluding the Studio controls.
    pub gpu: Series,
    /// Time between frames, including any wait for the display.
    pub frame: Series,
    /// CPU time spent loading detail and preparing draw commands in LODlets.
    pub cpu: Series,
    /// Separate GPU measurements in [`PARTS`] order.
    pub parts: [Series; 3],
    /// The latest frame had too many drawing steps to time them all, so [`Self::parts`] is empty.
    pub incomplete: bool,
    pub remembered: Option<Remembered>,
}

/// Average times in milliseconds saved with Remember.
pub struct Remembered {
    /// Preview settings shown alongside the saved time.
    pub label: String,
    scene: Scene,
    pub whole: f32,
    /// Average GPU times in [`PARTS`] order, or `None` without a complete breakdown.
    pub parts: Option<[f32; 3]>,
}

/// Model, view and Split settings used to flag changes that affect a comparison.
#[derive(Clone, PartialEq)]
pub struct Scene {
    opened: u64,
    split: bool,
    view: View,
}

impl Scene {
    /// Use the Studio opening number (`opened`) to distinguish models.
    pub fn new(opened: u64, split: bool, view: &View) -> Self {
        // Allow changes to quality, detail, representation, colouring and selection.
        let view = View {
            quality: ViewQuality::MAX,
            detail: 1.,
            handoff: HandoffMode::Auto,
            paint: false,
            selected: None,
            ..view.clone()
        };
        Self {
            opened,
            split,
            view,
        }
    }
}

/// Change from the saved average, in milliseconds and as a percentage of the saved time.
/// Positive values mean the preview took longer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Difference {
    pub whole: f32,
    pub percent: f32,
    pub parts: Option<[f32; 3]>,
    /// The model, scene or Split setting also changed, which can affect the result.
    pub moved: bool,
}

/// Labels for the three groups of GPU measurements, in display order.
pub const PARTS: [&str; 3] = ["Triangles", "Voxels", "Shadows"];

/// Group a drawing step by name. Shadows take priority. Unrelated steps return `None`.
fn part(step: &str) -> Option<usize> {
    match step {
        _ if step.contains("shadow") => Some(2),
        _ if step.contains("voxel") => Some(1),
        _ if step.contains("meshlet") => Some(0),
        _ => None,
    }
}

impl Timings {
    /// Choose the graph and comparison series. Use the interval between frames when the GPU
    /// can't report its own time.
    pub fn main(&self) -> (&'static str, &Series) {
        if self.unsupported {
            ("Frame", &self.frame)
        } else {
            ("GPU", &self.gpu)
        }
    }

    fn means(&self) -> Option<(f32, Option<[f32; 3]>)> {
        let mean = |series: &Series| series.recent(self.now).map(|recent| recent.mean);
        let parts = match self.parts.each_ref().map(mean) {
            [Some(a), Some(b), Some(c)] => Some([a, b, c]),
            _ => None,
        };
        Some((mean(self.main().1)?, parts))
    }

    /// Save the recent averages and settings for comparison. Keep the previous comparison
    /// if the main series has no samples.
    pub fn remember(&mut self, label: String, scene: Scene) {
        if let Some((whole, parts)) = self.means() {
            self.remembered = Some(Remembered {
                label,
                scene,
                whole,
                parts,
            });
        }
    }

    /// Compare recent and saved averages. Returns `None` if either main value is missing.
    pub fn difference(&self, scene: &Scene) -> Option<Difference> {
        let old = self.remembered.as_ref()?;
        let (whole, parts) = self.means()?;
        let parts = parts.zip(old.parts);
        Some(Difference {
            whole: whole - old.whole,
            percent: 100. * (whole / old.whole.max(1e-6) - 1.),
            parts: parts.map(|(new, old)| std::array::from_fn(|i| new[i] - old[i])),
            moved: old.scene != *scene,
        })
    }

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

/// Render timers and pending results kept while the Timings panel is open.
#[derive(Resource)]
struct Probe {
    timer: Option<GpuTimer>,
    steps: StepTimes,
    split: bool,
    waiting: VecDeque<Measured>,
}

/// One frame's GPU results, which may arrive several frames later.
#[derive(Default)]
struct Measured {
    elapsed: Option<Elapsed>,
    report: Option<StepReport>,
    ms: Option<f32>,
    /// Milliseconds per step, and whether they cover every step.
    steps: Option<(Vec<(&'static str, f64)>, bool)>,
}

impl Measured {
    /// Return `false` while any result is pending. Skip failed measurements.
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
                Ok(Some(steps)) => self.steps = Some((steps, report.is_complete())),
                Err(_) => {}
            }
            self.report = None;
        }
        true
    }
}

/// Update the timers for the panel settings and pass completed measurements to Studio.
fn exchange(
    mut main: ResMut<MainWorld>,
    mut commands: Commands,
    probe: Option<ResMut<Probe>>,
    (device, queue): (Res<RenderDevice>, Res<RenderQueue>),
) {
    // Extra timing passes would count against the GPU time limit.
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
            *timings = Timings {
                split: timings.split,
                remembered: timings.remembered.take(),
                ..default()
            };
        }
        return;
    }

    // Changing Split starts the GPU times over, because measuring the parts affects the total.
    let device = device.wgpu_device();
    let Some(mut probe) = probe.filter(|probe| probe.split == split) else {
        let steps = if split {
            StepTimes::with_stamps(device)
        } else {
            StepTimes::default()
        };
        let timer = GpuTimer::new(device);
        timings.unsupported = timer.is_none();
        timings.gpu = default();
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

    // Collect the previous frame's CPU time and read GPU results in frame order.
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
        if let Some((steps, complete)) = &frame.steps {
            timings.incomplete = !complete;
            if *complete {
                timings.add_parts(steps);
            } else {
                timings.parts = default();
            }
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
        // Keep showing the latest sample during a gap of more than a second.
        assert_eq!((recent(12.).mean, recent(12.).slowest), (8., 8.));
        // The sample at zero seconds has dropped off the graph.
        assert_eq!(series.points(10.).count(), 3);
        assert_eq!(series.points(10.).next(), Some((1., 50.)));
    }

    #[test]
    fn remembered_times_compare_settings_and_notice_other_changes() {
        let mut view = View::default();
        let scene = |view: &View| Scene::new(1, false, view);
        let mut timings = Timings::default();
        timings.remember("nothing yet".into(), scene(&view));
        assert!(timings.remembered.is_none() && timings.difference(&scene(&view)).is_none());

        timings.gpu.push(0., 12.);
        timings.remember("Max".into(), scene(&view));
        timings.now = 2.;
        timings.gpu.push(2., 9.);
        view.quality = ViewQuality::LOW;
        let mut expected = Difference {
            whole: -3.,
            percent: -25.,
            parts: None,
            moved: false,
        };
        assert_eq!(timings.difference(&scene(&view)), Some(expected));

        // Changing the copy count should trigger the scene change warning.
        view.crowd.copies = 9;
        expected.moved = true;
        assert_eq!(timings.difference(&scene(&view)), Some(expected));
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
