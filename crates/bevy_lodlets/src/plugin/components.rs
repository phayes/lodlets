use super::*;

/// Spawn this component with a [`LodModelAsset`] handle. The model appears once
/// its asset and materials are ready on the GPU.
///
/// A model from a file first appears with coarse triangles, voxels and textures, then gains detail as needed. When
/// you replace the asset behind the handle, the old model stays until the new one is ready.
///
/// Triangles use a [`StandardMaterial`] for each surface of the model. Add
/// [`LodModelMaterials`] to use your own materials instead.
///
/// Every camera without MSAA and with depth, normal, motion vector and deferred prepasses can see
/// the model, regardless of `RenderLayers`. Set detail with [`LodQuality`] or override it per
/// camera with [`CameraQuality`].
#[derive(Component, Clone, Debug)]
#[require(Transform, Visibility)]
pub struct LodModel {
    pub asset: Handle<LodModelAsset>,
    /// Whether the model casts shadows from directional lights. Defaults to true.
    pub cast_shadows: bool,
    /// Multiplies [`ViewQuality::triangle_error`](crate::ViewQuality::triangle_error). Increase it to draw fewer triangles.
    /// Zero disables triangle simplification and fading of tiny placements. Defaults to 1.
    pub error_scale: f32,
    /// Multiplies [`ViewQuality::voxel_size`](crate::ViewQuality::voxel_size). Lower values
    /// favour finer voxels, down to the smallest size in the model. Defaults to 1.
    pub voxel_scale: f32,
    /// Affects only parts baked with both triangles and voxels. By default they switch
    /// to voxels with distance, according to
    /// [`ViewQuality::voxel_switch`](crate::ViewQuality::voxel_switch) and the part's `switch_scale`
    /// setting.
    pub mode: HandoffMode,
    /// Seed for voxel sampling and fades. Set it for repeatable patterns across runs.
    /// The default, `None`, derives a seed from the entity ID.
    pub seed: Option<u32>,
    /// Four unsigned integers for this copy of the model. For example, use one to select a tint and
    /// another to mark a highlighted copy. All four default to zero and can change every frame.
    /// [`LodColorPlugin`] passes them to `recolor` as `surface.custom`.
    ///
    /// To store a floating-point value, write it with `f32::to_bits` and read it with
    /// `bitcast<f32>` in the shader. For more than 16 bytes of data, store an index into a table
    /// such as [`LodColorTable`](crate::LodColorTable).
    ///
    /// A far mesh shares four values across all its copies. These default to zero unless you supply
    /// [`LodCombinedData`](crate::LodCombinedData). In a custom Bevy material, read the values with
    /// `bevy_lodlets::copy::custom(in)` in the deferred fragment shader.
    pub custom: [u32; 4],
}

impl LodModel {
    pub fn new(asset: Handle<LodModelAsset>) -> Self {
        Self {
            asset,
            cast_shadows: true,
            error_scale: 1.,
            voxel_scale: 1.,
            mode: HandoffMode::Auto,
            seed: None,
            custom: [0; 4],
        }
    }
}

/// Draws the voxels of nearby models as one mesh in the distance. Put this component on
/// a group entity and give each [`LodModel`] a [`LodFarMember`] pointing to that entity.
///
/// See [`FarGroup`] for how to choose groups and their settings. Set the memory budget with
/// [`LodModelSettings::far_bytes`].
///
/// ```
/// use bevy_lodlets::{FarGroup, LodFarGroup};
///
/// // Cells one and a half units wide, switching later than usual.
/// let group = LodFarGroup(FarGroup { switch_scale: 0.8, ..FarGroup::new(1.5) });
/// ```
#[derive(Component, Deref, DerefMut, Clone, Copy, Debug, PartialEq)]
pub struct LodFarGroup(pub FarGroup);

impl LodFarGroup {
    /// Creates a group with cell width `pitch` in world units and the default quality scales.
    pub fn new(pitch: f32) -> Self {
        Self(FarGroup::new(pitch))
    }
}

/// Add this to a [`LodModel`] and pass the group entity.
/// It has no effect if that entity lacks [`LodFarGroup`].
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct LodFarMember(pub Entity);

/// Add this to a camera to skip hidden meshlets without changing the image.
///
/// This helps when hills, buildings or rocks hide many models. The check costs time
/// each frame (about 0.3 ms at 1920×1080 on an Apple M1 Max). Gaps between leaves
/// make it less effective in forests, where disabling it can be faster.
///
/// Bevy's opaque meshes in the prepass and other [`LodModel`]s can hide meshlets.
#[derive(Component, ExtractComponent, Clone, Copy, Debug, Default)]
#[extract_app(RenderApp)]
pub struct SkipHiddenMeshlets;

/// Add this to a camera to check when each [`LodModel`] changes detail. Meshlets
/// appear orange, voxels blue and the far meshes of a [`LodFarGroup`] pink.
#[derive(Component, ExtractComponent, Clone, Copy, Debug, Default)]
#[extract_app(RenderApp)]
pub struct ShowRepresentations;

/// Shows the edges of the camera's selected meshlet triangles and voxel cells.
/// Like [`ShowRepresentations`], this bypasses application meshlet materials.
/// Far group meshes retain their normal appearance.
#[derive(Component, ExtractComponent, Clone, Copy, Debug, Default)]
#[extract_app(RenderApp)]
pub struct LodWireframe;

/// Draws a camera's meshlets with the plain shader that [`ShowRepresentations`] uses. For
/// tests only.
#[doc(hidden)]
#[derive(Component, ExtractComponent, Clone, Copy, Debug, Default)]
#[extract_app(RenderApp)]
pub struct MatteMeshlets;

/// GPU memory budgets shared by all [`LodModel`] entities. Set detail with [`LodQuality`].
#[derive(Resource, Clone, Copy, Debug)]
pub struct LodModelSettings {
    /// Optional frame time target and GPU memory limit shared by all cameras.
    /// Lighting counts toward the limit. LODlets raises limits below 256 MiB to 256 MiB.
    pub budget: draw::Budget,
    /// Optional GPU cache of distant, static, whole-model voxels. Disabled by default.
    pub chunks: Option<draw::ChunkSettings>,
    /// Target size in bytes for each of the three lists used to select meshlets to draw.
    /// Each defaults to 64 MiB. Smaller lists can save GPU memory but may slow down rendering
    /// because the scene takes more rounds to draw.
    ///
    /// All cameras share a target of 128 rounds per frame, with at least 8 available to each.
    /// LODlets reuses list allocations and may round their sizes up to the next power of two.
    /// Lists can exceed both the target size and the memory budget to fit a single mesh
    /// placement or keep a camera within its share of rounds.
    ///
    /// Voxel lists have no size limit. Allow about 256 bytes per model part for each camera
    /// and shadow map that includes it.
    pub list_bytes: u64,
    /// How triangles, voxels and texture levels load from files, and how much memory they may use together.
    ///
    /// Cameras and shadows decide which voxels to load. Until those are there, and if they don't
    /// fit, coarser ones are drawn instead.
    pub streaming: LodStreaming,
    /// Target bytes for all [`LodFarGroup`] meshes together. Defaults to 512 MiB.
    ///
    /// Groups without room for a mesh draw their members separately until lower-priority
    /// groups free space. The last mesh can exceed the target. Buffers reserve room for
    /// growth and can take about twice the target. They shrink only when no meshes remain.
    /// Building meshes can temporarily use up to about 1.1 GiB more.
    pub far_bytes: u64,
}

impl Default for LodModelSettings {
    fn default() -> Self {
        Self {
            list_bytes: 64 << 20,
            budget: default(),
            chunks: None,
            streaming: default(),
            far_bytes: 512 << 20,
        }
    }
}
