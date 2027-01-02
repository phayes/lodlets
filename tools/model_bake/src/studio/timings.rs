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
use bevy_lodlets::{LodBudget, LodChunks, LodModelSettings, LodModelStats, StepReport, StepTimes};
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

/// Preview details used to decide which frames to compare.
#[derive(Clone, Default, PartialEq)]
pub struct Scene {
    /// Changes each time Studio opens a model.
    pub opened: u64,
    /// Changes each time Studio opens or bakes a model.
    pub bake: u64,
    /// Number of copies present so far, even while more are loading.
    pub shown: u32,
    /// Preview width and height in screen pixels.
    pub size: UVec2,
    /// Whether Studio times triangles, voxels and shadows separately.
    pub split: bool,
    pub budget: LodBudget,
    pub chunks: Option<LodChunks>,
    pub view: View,
}

impl Scene {
    /// Reset settings such as quality so a comparison can flag other changes,
    /// such as a different model or camera angle.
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

    /// Check whether the scenes match when camera position and aim are ignored.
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

/// GPU time by type of drawing work for one frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Parts {
    /// No breakdown was requested or the measurement failed.
    #[default]
    Missing,
    /// The frame exceeded the number of steps the GPU timer can record.
    Incomplete,
    /// GPU milliseconds spent on triangles, voxels and shadows, in that order.
    Times([f32; 3]),
}

/// One timing in milliseconds, paired with the scene it measures.
struct Sample {
    /// Frame time in seconds since startup.
    at: f64,
    scene: Arc<Scene>,
    ms: f32,
    parts: Parts,
}

/// Recent samples for one timer, from oldest to newest.
#[derive(Default)]
pub struct Series(VecDeque<Sample>);

/// Average and slowest frame times in milliseconds for the selected frames.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Recent {
    pub mean: f32,
    pub slowest: f32,
    /// Mean milliseconds in [`PARTS`] order. `None` if the last matching frame lacks a breakdown.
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

    /// Average matching frames in the second ending at the latest sample. Returns `None`
    /// if no frames match or the latest sample predates `oldest` (seconds since startup).
    fn average(&self, oldest: f64, matches: impl Fn(&Scene) -> bool) -> Option<Recent> {
        let last = self.0.back().filter(|last| last.at >= oldest)?;
        let window = self.0.iter().filter(|own| last.at - own.at <= WINDOW);
        let own: Vec<_> = window.filter(|own| matches(&own.scene)).collect();
        if own.is_empty() {
            return None;
        }

        // Compute Rest for each frame with a complete breakdown before averaging.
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
    /// Scene most recently sent to the renderer.
    pub scene: Arc<Scene>,
    /// Preview details for the next frame.
    next: Scene,
    /// Milliseconds from the start of the previous frame to the start of this one.
    interval: f32,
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
    /// A change such as camera movement may also explain the timing difference.
    pub moved: bool,
}

/// GPU timing labels in display order. Rest covers time outside the first three groups.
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

/// Total one frame's named steps in milliseconds for triangles, voxels and shadows.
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

    /// Earliest acceptable time for the latest sample, in seconds since startup.
    /// Allow extra time for GPU results when frames take longer.
    fn oldest(&self) -> f64 {
        let frame = self.frame.0.back().map_or(0., |last| last.ms);
        self.now - WINDOW - MOST_WAITING as f64 * f64::from(frame) * 1e-3
    }

    /// Average the last second of `series` for the current scene. If that hasn't been measured,
    /// such as while the camera moves, use the latest measured scene and ignore the camera.
    /// Returns `None` if the series is empty or out of date.
    pub fn recent(&self, series: &Series) -> Option<Recent> {
        let last = &series.0.back()?.scene;
        self.exact(series).or_else(|| {
            series.average(self.oldest(), |scene| {
                std::ptr::eq(scene, &**last) || scene.same_but_camera(last)
            })
        })
    }

    /// Average the last second of `series` for the current scene, including the exact camera
    /// view. Returns `None` if no recent measurements match.
    fn exact(&self, series: &Series) -> Option<Recent> {
        let own = &self.scene;
        series.average(self.oldest(), |scene| {
            std::ptr::eq(scene, &**own) || *scene == **own
        })
    }

    /// Returns true if the latest GPU sample is still current and exceeded the step limit.
    pub fn incomplete(&self) -> bool {
        let last = self.gpu.0.back();
        last.is_some_and(|last| last.at >= self.oldest() && last.parts == Parts::Incomplete)
    }

    /// Average the last second of GPU or frame times for the current scene, including
    /// the exact camera view. Returns `None` if no recent measurements match.
    pub fn current(&self) -> Option<Recent> {
        self.exact(self.main().1)
    }

    /// Save the current scene's averages for comparison. If no recent frames match,
    /// keep the previous comparison.
    pub fn remember(&mut self) {
        if let Some(recent) = self.current() {
            self.remembered = Some(Remembered {
                scene: self.scene.clone(),
                whole: recent.mean,
                parts: recent.parts,
            });
        }
    }

    /// Return the change since the saved measurement, or `None` if either average is missing.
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

/// Note when this frame starts and how long the previous one took.
fn frames(mut timings: ResMut<Timings>, time: Res<Time<Real>>) {
    if timings.shown {
        timings.now = time.elapsed_secs_f64();
        timings.interval = time.delta_secs() * 1e3;
    }
}

/// Returns whether a frame drew everything that its scene shows. A baked model stays missing
/// until it is ready, for example after a new bake, and such frames are too fast to compare.
fn complete(scene: &Scene, stats: &LodModelStats) -> bool {
    !scene.view.baked || (stats.ready > 0 && stats.waiting == 0 && stats.draws > 0)
}

/// Record the scene before the controls change the next frame's view.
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
    /// Scene being drawn. `now` gives its start time in seconds since startup.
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
    stats: Res<LodModelStats>,
) {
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
    let settings = *main.resource::<LodModelSettings>();
    let canvas = main.get_resource::<Canvas>();
    let image = canvas.and_then(|c| main.resource::<Assets<Image>>().get(&c.image));
    let size = image.map_or(UVec2::ZERO, Image::size);

    // The interval, the CPU times and the statistics belong to the previous frame.
    let timings = &mut *main.resource_mut::<Timings>();
    let now = timings.now;
    if let Some(probe) = &probe {
        let cpu: f64 = probe.steps.take_cpu().iter().map(|(_, ms)| ms).sum();
        let times = [
            (&mut timings.frame, timings.interval),
            (&mut timings.cpu, cpu as f32),
        ];
        for (series, ms) in times {
            if complete(&timings.scene, &stats) {
                series.push(Sample {
                    at: now,
                    scene: timings.scene.clone(),
                    ms,
                    parts: Parts::Missing,
                });
            }
        }
    }

    // Keep the cost of separate measurements out of the GPU time budget.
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

    // Keep delayed results in the order the frames were drawn.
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
    (device, stats): (Res<RenderDevice>, Res<LodModelStats>),
    mut ctx: RenderContext,
) {
    if probe.waiting.len() >= MOST_WAITING || !complete(&probe.scene, &stats) {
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

    /// Add a simulated GPU time of `ms` milliseconds. Pass `at` in seconds since startup.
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

        // At 400 ms per frame, the same delay still falls within the wait for GPU results.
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

        // Once the camera stands still, the panel shows what Remember would save.
        assert_eq!(timings.recent(&timings.gpu).unwrap().mean, 10.);
        assert_eq!(timings.current(), timings.recent(&timings.gpu));

        // While it moves, the latest views count together and there is nothing to remember.
        scene.view.yaw = 2.;
        timings.scene = Arc::new(scene.clone());
        assert_eq!(timings.recent(&timings.gpu).unwrap().mean, 15.);
        assert!(timings.current().is_none());

        // The old average remains available until the first frame at the new quality setting.
        scene.view.quality = ViewQuality::LOW;
        timings.scene = Arc::new(scene.clone());
        assert_eq!(timings.recent(&timings.gpu).unwrap().mean, 15.);
        assert!(timings.current().is_none());
        draw(&mut timings, 0.2, &scene, 4., Parts::Missing);
        assert_eq!(timings.recent(&timings.gpu).unwrap().mean, 4.);
        assert_eq!(timings.current().unwrap().mean, 4.);
    }

    #[test]
    fn frames_without_the_whole_baked_model_do_not_count() {
        let mut scene = Scene::default();
        let mut stats = LodModelStats::default();
        assert!(complete(&scene, &stats));
        scene.view.baked = true;
        assert!(!complete(&scene, &stats));

        // A ready asset still needs its materials before anything is drawn.
        stats.ready = 1;
        assert!(!complete(&scene, &stats));
        stats.draws = 2;
        assert!(complete(&scene, &stats));
        stats.waiting = 1;
        assert!(!complete(&scene, &stats));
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

        // Each of these changes can affect timing independently of quality.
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

        // The original scene no longer has a sample in the last second.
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

        // A closed panel skips scene updates.
        app.update();
        assert!(app.world().resource::<Timings>().next == Scene::default());
        app.world_mut().resource_mut::<Timings>().shown = true;
        app.update();
        let next = &app.world().resource::<Timings>().next;
        assert_eq!((next.opened, next.bake, next.shown), (2, 7, 4000));
        // Only the resulting camera position matters for timing.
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
        // Exclude the 100 ms frame from Rest because it has no breakdown.
        assert_eq!(split(&timings), Some([2., 2., 2., 5.]));

        // Hide the breakdown as soon as a frame lacks one.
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
            ("clear stored shadows", "Shadows"),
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
