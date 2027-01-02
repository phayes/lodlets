//! Track preview performance while the Timings panel is open.
use super::{
    Studio,
    preview::{self, Canvas, View, crowd::Progress},
};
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
use bevy_lodlets::{LodBudget, LodChunks, LodModelSettings, StepReport, StepTimes};
use lodlets::{HandoffMode, ViewQuality};
use lodlets_wgpu::draw::{After, Elapsed, GpuTimer};
use std::{collections::VecDeque, sync::Arc};

/// Seconds of frame history shown on the graph.
pub const SPAN: f64 = 5.;
/// Seconds included in each rolling average.
const WINDOW: f64 = 1.;
/// Maximum number of frames awaiting GPU results before we skip collecting another.
const MOST_WAITING: usize = 8;

/// Set up preview timing. Set [`Timings::shown`] to start collecting samples.
pub fn install(app: &mut App) {
    app.init_resource::<Timings>()
        .add_systems(Update, (frames, observe.after(preview::light)));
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

/// Everything about a preview frame that can change how long it takes.
#[derive(Clone, Default, PartialEq)]
pub struct Scene {
    /// Counts the models opened in Studio.
    pub opened: u64,
    /// Counts the bakes.
    pub bake: u64,
    /// Copies in the scene, which can be fewer than requested.
    pub shown: u32,
    /// Width and height of the preview in physical pixels.
    pub size: UVec2,
    /// The GPU times of the parts are measured too.
    pub split: bool,
    pub budget: LodBudget,
    pub chunks: Option<LodChunks>,
    pub view: View,
}

impl Scene {
    /// Leaves out the settings that people compare, such as the quality. If what remains differs
    /// between two scenes, their times differ for other reasons too.
    fn without_settings(&self) -> Self {
        Self {
            budget: default(),
            chunks: None,
            view: View {
                quality: ViewQuality::MAX,
                detail: 1.,
                handoff: HandoffMode::Auto,
                paint: false,
                selected: None,
                ..self.view.clone()
            },
            ..self.clone()
        }
    }

    /// Returns whether two scenes differ at most in where the camera is.
    fn same_but_camera(&self, other: &Self) -> bool {
        let still = |scene: &Self| {
            let view = View {
                yaw: 0.,
                pitch: 0.,
                radius: 0.,
                target: Vec3::ZERO,
                ..scene.view.clone()
            };
            Self {
                view,
                ..scene.clone()
            }
        };
        still(self) == still(other)
    }
}

/// GPU times of the parts in one frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Parts {
    /// Not measured, or the measurement failed.
    #[default]
    Missing,
    /// The frame had too many drawing steps to time them all.
    Incomplete,
    /// Milliseconds for triangles, voxels and shadows.
    Times([f32; 3]),
}

/// How long one frame took.
struct Sample {
    /// When the frame was drawn, in seconds.
    at: f64,
    scene: Arc<Scene>,
    ms: f32,
    parts: Parts,
}

/// The last few seconds of one kind of measurement, oldest first.
#[derive(Default)]
pub struct Series(VecDeque<Sample>);

/// Averages in milliseconds over frames of the same scene.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Recent {
    pub mean: f32,
    pub slowest: f32,
    /// Averages in [`PARTS`] order, or `None` if the latest frame has no times for its parts.
    pub parts: Option<[f32; 4]>,
}

impl Series {
    fn push(&mut self, sample: Sample) {
        let now = sample.at;
        self.0.push_back(sample);
        while self.0.front().is_some_and(|old| now - old.at > SPAN) {
            self.0.pop_front();
        }
    }

    /// Averages the matching frames of the last second. Returns `None` if there are none or if
    /// the latest frame was drawn before `oldest`, in seconds.
    fn average(&self, oldest: f64, matches: impl Fn(&Scene) -> bool) -> Option<Recent> {
        let last = self.0.back().filter(|last| last.at >= oldest)?;
        let window = self.0.iter().filter(|own| last.at - own.at <= WINDOW);
        let own: Vec<_> = window.filter(|own| matches(&own.scene)).collect();
        if own.is_empty() {
            return None;
        }

        // Compare the parts only with the whole time of the frames they come from.
        let split = own.iter().filter_map(|own| match own.parts {
            Parts::Times([a, b, c]) => Some([a, b, c, (own.ms - a - b - c).max(0.)]),
            _ => None,
        });
        let split: Vec<_> = split.collect();
        let mean = |i: usize| split.iter().map(|own| own[i]).sum::<f32>() / split.len() as f32;
        let measured = matches!(own.last()?.parts, Parts::Times(_));
        Some(Recent {
            mean: own.iter().map(|own| own.ms).sum::<f32>() / own.len() as f32,
            slowest: own.iter().map(|own| own.ms).fold(0., f32::max),
            parts: measured.then(|| std::array::from_fn(mean)),
        })
    }

    /// Yield each sample's age in seconds and duration in milliseconds, oldest first.
    pub fn points(&self, now: f64) -> impl Iterator<Item = (f64, f32)> {
        self.0.iter().map(move |own| (now - own.at, own.ms))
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
    /// The scene in the latest frame sent to the renderer.
    pub scene: Arc<Scene>,
    /// The model, copies and view of the next frame.
    next: Scene,
    pub remembered: Option<Remembered>,
}

/// Average times in milliseconds saved with Remember.
pub struct Remembered {
    pub scene: Arc<Scene>,
    pub whole: f32,
    /// Average GPU times in [`PARTS`] order, or `None` without a complete breakdown.
    pub parts: Option<[f32; 4]>,
}

/// Change from the saved average, in milliseconds and as a percentage of the saved time.
/// Positive values mean the preview took longer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Difference {
    pub whole: f32,
    pub percent: f32,
    pub parts: Option<[f32; 4]>,
    /// More than the settings changed, which can affect the result.
    pub moved: bool,
}

/// Labels for the groups of GPU measurements, in display order. The last one is what remains
/// of the whole frame.
pub const PARTS: [&str; 4] = ["Triangles", "Voxels", "Shadows", "Rest"];

/// Group a drawing step by name. Shadows take priority. Unrelated steps return `None`.
fn part(step: &str) -> Option<usize> {
    match step {
        _ if step.contains("shadow") => Some(2),
        _ if step.contains("voxel") => Some(1),
        _ if step.contains("meshlet") => Some(0),
        _ => None,
    }
}

/// Add up the steps of one frame in milliseconds for triangles, voxels and shadows.
fn group(steps: &[(&'static str, f64)]) -> [f32; 3] {
    let mut sums = [0.; 3];
    for &(step, ms) in steps {
        if let Some(part) = part(step) {
            sums[part] += ms as f32;
        }
    }
    sums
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

    /// Samples from before this time in seconds are out of date. GPU results arrive a few
    /// frames late, so slow frames get longer.
    fn oldest(&self) -> f64 {
        let frame = self.frame.0.back().map_or(0., |last| last.ms);
        self.now - WINDOW - MOST_WAITING as f64 * f64::from(frame) * 1e-3
    }

    /// Average the last second of `series`, using only frames that match the latest one in
    /// everything but the camera. Returns `None` if nothing was measured recently.
    pub fn recent(&self, series: &Series) -> Option<Recent> {
        let last = &series.0.back()?.scene;
        series.average(self.oldest(), |scene| {
            std::ptr::eq(scene, &**last) || scene.same_but_camera(last)
        })
    }

    /// Returns whether the latest frame had too many drawing steps to time its parts.
    pub fn incomplete(&self) -> bool {
        let last = self.gpu.0.back();
        last.is_some_and(|last| last.at >= self.oldest() && last.parts == Parts::Incomplete)
    }

    /// Average the last second of the main series over frames of exactly the current scene.
    /// Returns `None` while the camera moves or copies arrive.
    pub fn current(&self) -> Option<Recent> {
        let own = &self.scene;
        let same = |scene: &Scene| std::ptr::eq(scene, &**own) || *scene == **own;
        self.main().1.average(self.oldest(), same)
    }

    /// Save the recent averages of the current scene for comparison. Keeps the previous
    /// comparison if that scene has no samples yet.
    pub fn remember(&mut self) {
        if let Some(recent) = self.current() {
            self.remembered = Some(Remembered {
                scene: self.scene.clone(),
                whole: recent.mean,
                parts: recent.parts,
            });
        }
    }

    /// Compare the current scene with the saved one. Returns `None` if either has no samples.
    pub fn difference(&self) -> Option<Difference> {
        let old = self.remembered.as_ref()?;
        let new = self.current()?;
        let parts = new.parts.zip(old.parts);
        Some(Difference {
            whole: new.mean - old.whole,
            percent: 100. * (new.mean / old.whole.max(1e-6) - 1.),
            parts: parts.map(|(new, old)| std::array::from_fn(|i| new[i] - old[i])),
            moved: old.scene.without_settings() != self.scene.without_settings(),
        })
    }
}

/// Record the time since the last frame, which belongs to the scene of that frame.
fn frames(mut timings: ResMut<Timings>, time: Res<Time<Real>>) {
    if !timings.shown {
        return;
    }
    timings.now = time.elapsed_secs_f64();
    let sample = Sample {
        at: timings.now,
        scene: timings.scene.clone(),
        ms: time.delta_secs() * 1e3,
        parts: Parts::Missing,
    };
    timings.frame.push(sample);
}

/// Note what this frame draws, before the controls change the view for the next one.
fn observe(mut timings: ResMut<Timings>, studio: Res<Studio>, progress: Res<Progress>) {
    if timings.shown {
        timings.next = Scene {
            opened: studio.opened,
            bake: studio.bake_id,
            shown: progress.shown,
            view: View {
                spin: false,
                ..studio.view.clone()
            },
            ..default()
        };
    }
}

/// Render timers and pending results kept while the Timings panel is open.
#[derive(Resource)]
struct Probe {
    timer: Option<GpuTimer>,
    steps: StepTimes,
    split: bool,
    /// The scene of the frame being drawn and when its drawing started, in seconds.
    scene: Arc<Scene>,
    now: f64,
    waiting: VecDeque<Measured>,
}

/// One frame's GPU results, which may arrive several frames later.
struct Measured {
    at: f64,
    scene: Arc<Scene>,
    elapsed: Option<Elapsed>,
    report: Option<StepReport>,
    ms: Option<f32>,
    parts: Parts,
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
                Ok(Some(_)) if !report.is_complete() => self.parts = Parts::Incomplete,
                Ok(Some(steps)) => self.parts = Parts::Times(group(&steps)),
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
    let settings = *main.resource::<LodModelSettings>();
    let canvas = main.get_resource::<Canvas>();
    let image = canvas.and_then(|c| main.resource::<Assets<Image>>().get(&c.image));
    let size = image.map_or(UVec2::ZERO, Image::size);
    let mut timings = main.resource_mut::<Timings>();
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

    // The renderer has just finished the last frame, so its CPU time is complete.
    let (now, last) = (timings.now, timings.scene.clone());
    if let Some(probe) = &probe {
        let cpu: f64 = probe.steps.take_cpu().iter().map(|(_, ms)| ms).sum();
        timings.cpu.push(Sample {
            at: now,
            scene: last,
            ms: cpu as f32,
            parts: Parts::Missing,
        });
    }

    // Extra timing passes would count against the GPU time limit.
    let split = timings.split && settings.budget.target().is_none();
    let scene = Scene {
        size,
        split,
        budget: settings.budget,
        chunks: settings.chunks,
        ..timings.next.clone()
    };
    if *timings.scene != scene {
        timings.scene = Arc::new(scene);
    }

    // Changing Split needs other timers.
    let device = device.wgpu_device();
    let Some(mut probe) = probe.filter(|probe| probe.split == split) else {
        let steps = if split {
            StepTimes::with_stamps(device)
        } else {
            StepTimes::default()
        };
        let timer = GpuTimer::new(device);
        timings.unsupported = timer.is_none();
        commands.insert_resource(steps.clone());
        commands.insert_resource(Probe {
            timer,
            steps,
            split,
            scene: timings.scene.clone(),
            now,
            waiting: default(),
        });
        return;
    };
    probe.steps.clear();
    probe.scene = timings.scene.clone();
    probe.now = now;

    // Read GPU results in frame order. Each belongs to the frame it was measured in.
    let period = queue.get_timestamp_period();
    while let Some(frame) = probe.waiting.front_mut() {
        if !frame.arrived(period) {
            break;
        }
        let frame = probe.waiting.pop_front().expect("a frame has arrived");
        if let Some(ms) = frame.ms {
            timings.gpu.push(Sample {
                at: frame.at,
                scene: frame.scene,
                ms,
                parts: frame.parts,
            });
        }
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
        at: probe.now,
        scene: probe.scene.clone(),
        elapsed: timer.map(|timer| timer.end(device, encoder, after)),
        report: probe.steps.record(device, encoder),
        ms: None,
        parts: Parts::Missing,
    };
    probe.waiting.push_back(measured);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Draw a frame of `scene` that took the GPU `ms` milliseconds at `at` seconds.
    fn draw(timings: &mut Timings, at: f64, scene: &Scene, ms: f32, parts: Parts) {
        timings.now = at;
        timings.scene = Arc::new(scene.clone());
        let scene = timings.scene.clone();
        timings.gpu.push(Sample {
            at,
            scene,
            ms,
            parts,
        });
    }

    #[test]
    fn recent_times_cover_the_last_second_and_run_out() {
        let mut timings = Timings::default();
        assert_eq!(timings.recent(&timings.gpu), None);
        let scene = Scene::default();
        for (at, ms) in [(0., 90.), (9., 50.), (9.5, 4.), (10., 8.)] {
            draw(&mut timings, at, &scene, ms, Parts::Missing);
        }
        let recent = timings.recent(&timings.gpu).unwrap();
        assert_eq!((recent.mean, recent.slowest), (62. / 3., 50.));

        // The sample at zero seconds has dropped off the graph.
        assert_eq!(timings.gpu.points(10.).count(), 3);
        assert_eq!(timings.gpu.points(10.).next(), Some((1., 50.)));

        // Old values disappear, but results of slow frames may take longer to arrive.
        timings.now = 11.2;
        assert_eq!(timings.recent(&timings.gpu), None);
        timings.frame.push(Sample {
            at: 11.2,
            scene: default(),
            ms: 400.,
            parts: Parts::Missing,
        });
        assert!(timings.recent(&timings.gpu).is_some());
    }

    #[test]
    fn averages_never_mix_settings_but_follow_the_camera() {
        let mut timings = Timings::default();
        let mut scene = Scene::default();
        draw(&mut timings, 0., &scene, 20., Parts::Missing);
        scene.view.yaw = 1.;
        draw(&mut timings, 0.1, &scene, 10., Parts::Missing);
        assert_eq!(timings.recent(&timings.gpu).unwrap().mean, 15.);
        assert_eq!(timings.current().unwrap().mean, 10.);

        // Times of the old settings don't count as times of the new ones.
        scene.view.quality = ViewQuality::LOW;
        timings.scene = Arc::new(scene.clone());
        assert_eq!(timings.recent(&timings.gpu).unwrap().mean, 15.);
        assert!(timings.current().is_none());
        draw(&mut timings, 0.2, &scene, 4., Parts::Missing);
        assert_eq!(timings.recent(&timings.gpu).unwrap().mean, 4.);
        assert_eq!(timings.current().unwrap().mean, 4.);
    }

    #[test]
    fn remembered_times_compare_settings_and_notice_other_changes() {
        let mut scene = Scene {
            shown: 4000,
            size: UVec2::new(800, 600),
            ..default()
        };
        scene.view.crowd.copies = 10_000;
        let mut timings = Timings::default();
        timings.remember();
        assert!(timings.remembered.is_none() && timings.difference().is_none());

        draw(&mut timings, 0., &scene, 12., Parts::Missing);
        timings.remember();
        scene.view.quality = ViewQuality::LOW;
        scene.budget.memory_bytes = Some(1 << 30);
        draw(&mut timings, 2., &scene, 9., Parts::Missing);
        let mut expected = Difference {
            whole: -3.,
            percent: -25.,
            parts: None,
            moved: false,
        };
        assert_eq!(timings.difference(), Some(expected));

        // More of the 10,000 copies arrive, or something else changes along with the settings.
        expected.moved = true;
        let changes: [fn(&mut Scene); 5] = [
            |scene| scene.shown = 4500,
            |scene| scene.bake += 1,
            |scene| scene.size.x += 1,
            |scene| scene.view.yaw += 0.1,
            |scene| scene.view.crowd.spacing = 2.,
        ];
        for (i, change) in changes.into_iter().enumerate() {
            let mut other = scene.clone();
            change(&mut other);
            let at = 4. + 2. * i as f64;
            draw(&mut timings, at, &other, 9., Parts::Missing);
            assert_eq!(timings.difference(), Some(expected), "change {i}");
        }

        // Nothing is compared until the current scene has been measured.
        timings.scene = Arc::new(scene);
        assert!(timings.difference().is_none());
    }

    #[test]
    fn a_scene_counts_the_copies_and_bakes_that_are_there() {
        let mut studio = Studio::default();
        studio.view.crowd.copies = 10_000;
        studio.view.spin = true;
        (studio.opened, studio.bake_id) = (2, 7);
        let mut progress = Progress::default();
        progress.shown = 4000;
        let mut app = App::new();
        app.insert_resource(studio)
            .insert_resource(progress)
            .init_resource::<Timings>()
            .add_systems(Update, observe);

        // Nothing is noted while the panel is closed.
        app.update();
        assert!(app.world().resource::<Timings>().next == Scene::default());
        app.world_mut().resource_mut::<Timings>().shown = true;
        app.update();
        let next = &app.world().resource::<Timings>().next;
        assert_eq!((next.opened, next.bake, next.shown), (2, 7, 4000));
        // Turning the turntable on moves the camera but changes nothing else.
        assert!(!next.view.spin && next.view.crowd.copies == 10_000);
    }

    #[test]
    fn parts_and_the_rest_come_from_the_same_frames() {
        let mut timings = Timings::default();
        let scene = Scene {
            split: true,
            ..default()
        };
        let split = |timings: &Timings| timings.recent(&timings.gpu).unwrap().parts;
        draw(&mut timings, 0., &scene, 100., Parts::Missing);
        assert_eq!(split(&timings), None);
        draw(&mut timings, 0.1, &scene, 10., Parts::Times([1., 2., 3.]));
        draw(&mut timings, 0.2, &scene, 12., Parts::Times([3., 2., 1.]));
        // The slow first frame has no parts, so it doesn't count as Rest.
        assert_eq!(split(&timings), Some([2., 2., 2., 5.]));

        // Old parts don't stay when the latest frame has none.
        draw(&mut timings, 0.3, &scene, 10., Parts::Missing);
        assert_eq!(split(&timings), None);
        assert!(!timings.incomplete());
        draw(&mut timings, 0.4, &scene, 10., Parts::Incomplete);
        assert_eq!(split(&timings), None);
        assert!(timings.incomplete());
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
        let steps = [
            ("choose voxels", 1.),
            ("draw shadow voxels", 4.),
            ("draw camera voxels", 2.),
        ];
        assert_eq!(group(&steps), [0., 3., 4.]);
    }
}
