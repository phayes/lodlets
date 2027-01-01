use super::*;
use bevy::core_pipeline::prepass::{
    DeferredPrepass, DepthPrepass, MotionVectorPrepass, NormalPrepass,
};
use std::time::Duration;

/// Times each step of loading and drawing. Insert it in the render world. For benchmarks only.
#[doc(hidden)]
#[derive(Resource, Clone)]
pub struct StepTimes {
    /// Timestamps. Pass `None` if the device lacks `TIMESTAMP_QUERY_INSIDE_ENCODERS`, to time
    /// only the CPU.
    pub queries: Option<w::QuerySet>,
    /// The step that ended at each timestamp of this frame. Empty it after every frame.
    pub steps: Arc<Mutex<Vec<&'static str>>>,
    /// CPU time of each step in this frame. A step can occur several times. Empty it after
    /// every frame.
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
    /// Target bytes shared by all cameras, if enabled.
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
    pub(super) fn update_memory(&mut self, renderer: &Renderer) {
        self.shadow_cache_bytes = renderer.shadow_bytes();
        self.hidden_bytes = renderer.hidden_bytes();
        self.list_bytes = renderer.list_bytes();
        self.memory = draw::Memory {
            models: self.resident_bytes,
            lists: self.list_bytes,
            shadows: self.shadow_cache_bytes,
            far: self.far_bytes,
            extra: self.hidden_bytes + renderer.auxiliary_bytes(),
        };
        self.peak_bytes = self.peak_bytes.max(self.memory.total());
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
