use super::*;
use bevy::core_pipeline::prepass::{
    DeferredPrepass, DepthPrepass, MotionVectorPrepass, NormalPrepass,
};
use std::time::Duration;

/// Insert this resource in the render world to benchmark individual loading and drawing steps.
#[doc(hidden)]
#[derive(Resource, Clone)]
pub struct StepTimes {
    /// GPU timestamp queries. Use `None` for CPU timing alone if the device lacks
    /// `TIMESTAMP_QUERY_INSIDE_ENCODERS`.
    pub queries: Option<w::QuerySet>,
    /// The step that ended at each timestamp of this frame. Empty it after every frame.
    pub steps: Arc<Mutex<Vec<&'static str>>>,
    /// CPU duration of each step in this frame, including repeated steps. Clear after each frame.
    pub cpu: Arc<Mutex<Vec<(&'static str, Duration)>>>,
}

impl draw::Watch for StepTimes {
    fn cpu(&self, step: &'static str, time: Duration) {
        self.cpu.lock().unwrap().push((step, time));
    }

    fn gpu(&self, encoder: &mut w::CommandEncoder, done: &'static str) {
        let Some(queries) = &self.queries else { return };
        let mut steps = self.steps.lock().unwrap();
        let row = steps.len() as u32;
        if row < queries.count() {
            encoder.write_timestamp(queries, row);
            steps.push(done);
        }
    }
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
