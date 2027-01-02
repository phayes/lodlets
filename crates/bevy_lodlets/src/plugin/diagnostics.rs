use super::*;
use bevy::core_pipeline::prepass::{
    DeferredPrepass, DepthPrepass, MotionVectorPrepass, NormalPrepass,
};
use lodlets_wgpu::{draw::Stamp, readback::Readback};
use std::time::Duration;

/// The most GPU timestamps per frame. This is the largest query set that wgpu allows.
const MOST_STEPS: u32 = w::QUERY_SET_MAX_QUERIES;
/// The most timestamps per frame if each one needs a pass of its own. Every pass adds to the
/// unsubmitted command buffers, and Metal only allows a limited number of those.
const MOST_STAMPS: u32 = 64;

/// Add this resource to Bevy's render world to time loading and drawing. At the end of each
/// frame, collect CPU times with [`Self::take_cpu`] and request GPU times with [`Self::record`].
#[doc(hidden)]
#[derive(Resource, Clone, Default)]
pub struct StepTimes {
    /// `None` collects CPU times only.
    gpu: Option<GpuSteps>,
    steps: Arc<Mutex<Steps>>,
    /// Individual CPU measurements before repeated steps are added together.
    cpu: Arc<Mutex<Vec<(&'static str, Duration)>>>,
}

/// The GPU steps of one frame.
#[derive(Default)]
struct Steps {
    /// Step names in the order their GPU timestamps were recorded.
    names: Vec<&'static str>,
    /// Some steps had no room for a timestamp.
    dropped: bool,
}

impl Steps {
    /// Adds a step and returns the row for its timestamp, or `None` if all `most` rows are used.
    fn add(&mut self, done: &'static str, most: u32) -> Option<u32> {
        let row = self.names.len() as u32;
        if row >= most {
            self.dropped = true;
            return None;
        }
        self.names.push(done);
        Some(row)
    }
}

/// Records GPU timestamps for one frame at a time.
#[derive(Clone)]
struct GpuSteps {
    queries: w::QuerySet,
    resolve: w::Buffer,
    /// Used when the GPU can only record timestamps inside a pass.
    stamp: Option<Arc<Stamp>>,
}

impl GpuSteps {
    fn new(d: &w::Device, stamp: Option<Arc<Stamp>>) -> Self {
        let label = Some("LODlets steps");
        let most = match stamp {
            Some(_) => MOST_STAMPS,
            None => MOST_STEPS,
        };
        Self {
            queries: d.create_query_set(&w::QuerySetDescriptor {
                label,
                ty: w::QueryType::Timestamp,
                count: most,
            }),
            resolve: d.create_buffer(&w::BufferDescriptor {
                label,
                size: 8 * u64::from(most),
                usage: w::BufferUsages::QUERY_RESOLVE | w::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            stamp,
        }
    }
}

impl StepTimes {
    /// Measure CPU time on every device. GPU timing requires both `TIMESTAMP_QUERY` and
    /// `TIMESTAMP_QUERY_INSIDE_ENCODERS` to be enabled.
    pub fn new(device: &w::Device) -> Self {
        let needed = w::Features::TIMESTAMP_QUERY | w::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        let able = device.features().contains(needed);
        Self {
            gpu: able.then(|| GpuSteps::new(device, None)),
            ..default()
        }
    }

    /// Like [`Self::new`], but also measures drawing on GPUs with only `TIMESTAMP_QUERY` enabled.
    /// On those devices extra passes can slow drawing, and GPU loading times are omitted.
    pub fn with_stamps(device: &w::Device) -> Self {
        let mut times = Self::new(device);
        if times.gpu.is_none() && device.features().contains(w::Features::TIMESTAMP_QUERY) {
            let stamp = Arc::new(Stamp::new(device));
            times.gpu = Some(GpuSteps::new(device, Some(stamp)));
        }
        times
    }

    /// Returns whether GPU timing is enabled.
    pub fn times_gpu(&self) -> bool {
        self.gpu.is_some()
    }

    /// Mark the end of `done` on the GPU. A separate timing pass reads `after` if needed.
    pub(super) fn done(
        &self,
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        done: &'static str,
        after: draw::After,
    ) {
        let Some(gpu) = &self.gpu else { return };
        let most = gpu.queries.count();
        let Some(row) = self.steps.lock().unwrap().add(done, most) else {
            return;
        };
        match &gpu.stamp {
            Some(stamp) => stamp.write(device, encoder, &gpu.queries, after, [None, Some(row)]),
            None => encoder.write_timestamp(&gpu.queries, row),
        }
    }

    /// Return CPU milliseconds since the last collection or reset, then clear them.
    /// Each name appears once with the total for all its calls.
    pub fn take_cpu(&self) -> Vec<(&'static str, f64)> {
        let all = std::mem::take(&mut *self.cpu.lock().unwrap());
        sums(all.iter().map(|&(name, t)| (name, t.as_secs_f64() * 1e3)))
    }

    /// Request this frame's GPU results and start a fresh list of steps. Submit the encoder
    /// after the work it measures. Returns `None` if no GPU timestamps were recorded.
    pub fn record(
        &self,
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
    ) -> Option<StepReport> {
        let gpu = self.gpu.as_ref()?;
        let steps = std::mem::take(&mut *self.steps.lock().unwrap());
        let count = steps.names.len() as u32;
        if count == 0 {
            return None;
        }
        encoder.resolve_query_set(&gpu.queries, 0..count, &gpu.resolve, 0);
        let bytes = 8 * u64::from(count);
        let stamps = Readback::record_with(device, encoder, bytes, |encoder, staging| {
            encoder.copy_buffer_to_buffer(&gpu.resolve, 0, staging, 0, bytes);
        });
        Some(StepReport { steps, stamps })
    }

    /// Discard uncollected CPU and GPU measurements before starting a new frame.
    /// Reports already returned by [`Self::record`] remain available.
    pub fn clear(&self) {
        *self.steps.lock().unwrap() = Steps::default();
        self.cpu.lock().unwrap().clear();
    }
}

impl draw::Watch for StepTimes {
    fn cpu(&self, step: &'static str, time: Duration) {
        self.cpu.lock().unwrap().push((step, time));
    }

    fn gpu(&self, encoder: &mut w::CommandEncoder, done: &'static str) {
        let Some(GpuSteps {
            queries,
            stamp: None,
            ..
        }) = &self.gpu
        else {
            return;
        };
        let row = self.steps.lock().unwrap().add(done, queries.count());
        if let Some(row) = row {
            encoder.write_timestamp(queries, row);
        }
    }
}

/// One frame's GPU measurements, ready to check on a later frame.
#[doc(hidden)]
pub struct StepReport {
    steps: Steps,
    stamps: Readback,
}

impl StepReport {
    /// Returns false if the frame had more steps than can be timed, so that the times leave some
    /// out. This happens when a small memory budget splits drawing into many rounds.
    pub fn is_complete(&self) -> bool {
        !self.steps.dropped
    }

    /// Pass the nanoseconds per tick from [`wgpu::Queue::get_timestamp_period`]. Returns total
    /// milliseconds per step name, or `Ok(None)` while waiting. Poll the device between calls.
    ///
    /// Returns an error if the readback fails or the results were already taken.
    pub fn take(&mut self, period: f32) -> anyhow::Result<Option<Vec<(&'static str, f64)>>> {
        let Some(stamps) = self.stamps.take::<u64>()? else {
            return Ok(None);
        };
        Ok(Some(durations(&self.steps.names, &stamps, period)))
    }
}

/// Totals milliseconds by step name. Each step ends at its named timestamp and begins
/// at the previous one. Pass matching names and timestamps starting with `start`, and
/// the GPU's nanoseconds per tick as `period`.
fn durations(names: &[&'static str], stamps: &[u64], period: f32) -> Vec<(&'static str, f64)> {
    // Skip the gap before each new model or camera.
    let steps = stamps.windows(2).zip(&names[1..]);
    let steps = steps.filter(|&(_, &name)| name != "start");
    sums(steps.map(|(pair, &name)| {
        let time = pair[1].saturating_sub(pair[0]) as f64 * f64::from(period) * 1e-6;
        (name, time)
    }))
}

/// Add times for repeated names and keep the order in which steps first appeared.
fn sums(times: impl Iterator<Item = (&'static str, f64)>) -> Vec<(&'static str, f64)> {
    let mut steps: Vec<(&'static str, f64)> = vec![];
    for (name, time) in times {
        match steps.iter_mut().find(|(other, _)| *other == name) {
            Some((_, sum)) => *sum += time,
            None => steps.push((name, time)),
        }
    }
    steps
}

/// Model loading, drawing and GPU memory statistics in Bevy's render world.
/// Asset counts include a shared model once, regardless of how many entities use it.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq)]
pub struct LodModelStats {
    /// Most recent complete timing across cameras, and current quality step.
    pub timing: draw::Timing,
    /// Estimated working set, excluding temporary copies and unused space in shared arenas.
    pub memory: draw::Memory,
    /// Runtime world fields. Their resident bytes are already included in model storage.
    pub chunks: draw::ChunkStats,
    /// GPU memory limit in bytes shared by all cameras, including lighting, or `None` for no limit.
    /// This shows the limit after LODlets applies the [256 MiB minimum](crate::LodBudget::LEAST_MEMORY).
    ///
    /// Rendering continues if the data needed to draw the scene exceeds the limit.
    /// Use [`LodMemory::over`](crate::LodMemory::over) to see how many extra bytes are in use.
    pub memory_limit: Option<u64>,
    /// Bytes that must remain resident even without any fine detail.
    pub pinned_bytes: u64,
    /// Most recent total working set high-water mark.
    pub peak_bytes: u64,
    /// Assets being prepared or uploaded to the GPU, or waiting for a material.
    pub loading: usize,
    /// Assets ready to draw.
    pub ready: usize,
    /// Assets that failed to prepare or upload, or have a material that can't be used.
    /// Check the log for the cause.
    pub failed: usize,
    /// Visible entities without a ready asset, including missing and failed assets.
    pub waiting: usize,
    /// Draw calls in this frame, for cameras and shadows.
    pub draws: usize,
    /// How many of these draw meshlets with a Bevy material.
    pub material_draws: usize,
    /// Meshlet selection rounds across cameras this frame. Multiple rounds for one
    /// camera suggest increasing [`LodModelSettings::list_bytes`].
    pub rounds: usize,
    /// Bytes allocated for meshlet and voxel draw lists.
    pub list_bytes: u64,
    /// Payload of the last reporting camera's visible meshlet and voxel entries and
    /// triangle indices, across rounds. Excludes temporary candidates and per-placement state.
    pub list_payload: u64,
    /// Bytes reserved for triangles, voxels and textures across all models.
    pub resident_bytes: u64,
    /// Levels being loaded from files, and totals since startup.
    pub streaming: LodStreamStats,
    /// Shadow views that reused cached layers this frame. Set [`LodDrawSettings::shadow_cache`]
    /// to [`ShadowCache::Off`] to disable reuse.
    pub cached_shadow_views: usize,
    /// Bytes used by cached model shadows across cameras.
    pub shadow_cache_bytes: u64,
    /// Meshlets drawn for the last camera to report. The paired `shadow_meshlets` count
    /// covers its shadows, excluding reused layers. GPU reports arrive a few frames late.
    pub camera_meshlets: u64,
    pub shadow_meshlets: u64,
    /// Triangles in the reporting camera's meshlets, excluding shadow passes.
    pub camera_triangles: u64,
    /// Meshlets the reporting camera skipped because other surfaces hid them.
    /// Always zero without [`SkipHiddenMeshlets`].
    pub hidden_meshlets: u64,
    /// Meshlets included in `camera_meshlets` only after a second visibility check.
    /// High counts can mean rapid camera motion limits the benefit of [`SkipHiddenMeshlets`].
    pub late_meshlets: u64,
    /// Bytes used by depth pyramids for hidden meshlet checks.
    pub hidden_bytes: u64,
    /// Parts drawn as voxels by the reporting camera, including parts mid-transition.
    /// The paired `shadow_voxels` count covers its shadow views.
    pub camera_voxels: u64,
    pub shadow_voxels: u64,
    /// Occupied cells at the levels drawn for the reporting camera. Includes
    /// hidden cells and all cells of parts that are mid-transition.
    pub camera_cells: u64,
    /// Groups with a far mesh ready to draw. See [`LodFarGroup`].
    pub far_ready: usize,
    /// Groups waiting for a new far mesh. They keep drawing the old mesh or individual models.
    pub far_waiting: usize,
    /// Groups whose far mesh failed to build. Check the log for the cause.
    pub far_failed: usize,
    /// Far meshes drawn in this frame, for all cameras.
    pub far_draws: usize,
    /// Bytes used to store and build far meshes.
    pub far_bytes: u64,
    /// Entries lost to list overflow since startup. Report any nonzero count as a LODlets bug.
    pub missed: u64,
}

impl LodModelStats {
    /// Refreshes memory usage while keeping the lighting totals reported by the cameras.
    pub(super) fn update_memory(&mut self, renderer: &Renderer) {
        self.shadow_cache_bytes = renderer.shadow_bytes();
        self.hidden_bytes = renderer.hidden_bytes();
        self.list_bytes = renderer.list_bytes();
        self.memory = draw::Memory {
            models: self.resident_bytes,
            lists: self.list_bytes,
            shadows: self.shadow_cache_bytes,
            far: self.far_bytes,
            lighting: self.memory.lighting,
            extra: self.hidden_bytes + renderer.auxiliary_bytes(),
        };
        self.peak_bytes = self.peak_bytes.max(self.memory.total());
    }

    /// Returns the total budget in bytes for world chunks (merged distant models),
    /// including the `own` bytes they already use. Chunks can reuse memory held for
    /// disabled lighting effects. Moving triangles to a new buffer doesn't reduce this budget.
    pub(super) fn room_for_chunks(&self, limit: u64, own: u64) -> u64 {
        let free = own + self.memory.lighting.unused + self.streaming.temporary_bytes;
        limit.saturating_sub(self.memory.total().saturating_sub(free))
    }

    /// Returns whether to free memory used by disabled lighting effects to stay within budget.
    /// Moving triangles uses temporary memory. Only count it while moves are paused.
    /// Pass the streaming upload limit in bytes as `upload_bytes`. Zero pauses moves.
    pub(super) fn needs_unused_lighting(&self, limit: u64, upload_bytes: u64) -> bool {
        let passing = match upload_bytes {
            0 => 0,
            _ => self.streaming.temporary_bytes,
        };
        self.memory.lighting.unused > 0 && self.memory.over(limit) > passing
    }
}

type CameraSettings<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static Camera,
        &'static Msaa,
        Has<DepthPrepass>,
        Has<NormalPrepass>,
        Has<MotionVectorPrepass>,
        Has<DeferredPrepass>,
    ),
    With<Camera3d>,
>;

/// Report each active unsupported camera once, until fixed, deactivated or removed.
pub(super) fn check_cameras(
    models: Query<(), With<LodModel>>,
    cameras: CameraSettings,
    mut warned: Local<HashSet<Entity>>,
) {
    if models.is_empty() {
        warned.clear();
        return;
    }
    warned.retain(|entity| cameras.contains(*entity));
    for (entity, camera, msaa, depth, normals, motion, deferred) in &cameras {
        if !camera.is_active || (*msaa == Msaa::Off && depth && normals && motion && deferred) {
            warned.remove(&entity);
        } else if warned.insert(entity) {
            tracing::warn!(
                ?entity,
                ?msaa,
                depth,
                normals,
                motion,
                deferred,
                "LODlets skipped this camera. Use lodlets_camera() or turn off MSAA and enable depth, normal, motion vector and deferred prepasses."
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Simulates 100 bytes of GPU memory use. The tests count 10 bytes as temporary
    /// triangle buffers, 20 as world chunks and 30 as cached data for disabled effects.
    fn stats() -> LodModelStats {
        let mut stats = LodModelStats::default();
        stats.memory.models = 50;
        stats.memory.lists = 10;
        stats.memory.lighting.grids = 40;
        stats.memory.lighting.unused = 30;
        stats.streaming.temporary_bytes = 10;
        stats
    }

    #[test]
    fn many_rounds_stop_at_the_limit_and_leave_the_report_incomplete() {
        let mut steps = Steps::default();
        for round in 0..MOST_STAMPS / 2 {
            assert_eq!(
                steps.add("draw shadow meshlets", MOST_STAMPS),
                Some(2 * round)
            );
            assert!(steps.add("draw camera meshlets", MOST_STAMPS).is_some());
        }
        assert!(!steps.dropped);
        assert_eq!(steps.add("draw camera meshlets", MOST_STAMPS), None);
        assert!(steps.dropped && steps.names.len() == MOST_STAMPS as usize);

        // Repeated steps add up under one name.
        let times = steps.names.iter().map(|&name| (name, 0.5));
        let rounds = f64::from(MOST_STAMPS / 2);
        assert_eq!(
            sums(times),
            [
                ("draw shadow meshlets", 0.5 * rounds),
                ("draw camera meshlets", 0.5 * rounds)
            ]
        );
    }

    #[test]
    fn each_step_lasts_from_the_timestamp_before_it_to_its_own() {
        let names = [
            "start",
            "choose voxels",
            "draw camera voxels",
            "start",
            "choose voxels",
        ];
        // Skip the 1,000 ticks between the last draw and the next start.
        let stamps = [5_000, 7_000, 10_000, 11_000, 15_000];
        assert_eq!(
            durations(&names, &stamps, 1000.),
            [("choose voxels", 6.), ("draw camera voxels", 3.)]
        );
        // An end time earlier than the start gives a duration of zero.
        assert_eq!(durations(&names[..2], &[9, 4], 1.), [("choose voxels", 0.)]);
        assert_eq!(durations(&names[..1], &[9], 1.), []);
    }

    #[test]
    fn moving_pages_keeps_unused_lighting() {
        let mut stats = stats();
        for (limit, needed) in [
            (100, false),
            (99, false),
            (90, false),
            (89, true),
            (0, true),
        ] {
            assert_eq!(stats.needs_unused_lighting(limit, 1), needed, "{limit}");
        }

        // Pausing moves keeps the temporary buffers in memory, so all 100 bytes count.
        assert!(stats.needs_unused_lighting(99, 0) && !stats.needs_unused_lighting(100, 0));

        // Without temporary buffers, all 100 bytes count even when moves are enabled.
        stats.streaming.temporary_bytes = 0;
        assert!(stats.needs_unused_lighting(99, 1) && !stats.needs_unused_lighting(100, 1));
        stats.memory.lighting.unused = 0;
        assert!(!stats.needs_unused_lighting(0, 1) && !stats.needs_unused_lighting(0, 0));
    }

    #[test]
    fn chunks_keep_their_room_while_pages_move() {
        let mut stats = stats();
        assert_eq!(stats.room_for_chunks(100, 20), 60);
        assert_eq!(stats.room_for_chunks(50, 20), 10);
        assert_eq!(stats.room_for_chunks(40, 20), 0);

        // Freeing the temporary buffer should leave the chunk budget unchanged.
        stats.memory.models -= stats.streaming.temporary_bytes;
        stats.streaming.temporary_bytes = 0;
        assert_eq!(stats.room_for_chunks(100, 20), 60);
    }
}
