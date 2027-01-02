//! Draw detailed models at any distance with Bevy's desktop deferred renderer.
//!
//! Close up, a model is drawn as small groups of triangles (meshlets), with your own Bevy
//! materials. Farther away, sparse parts such as leaves turn into voxels, which keep the light
//! that passes between them. In the distance, one mesh can stand in for many models.
//!
//! Bake a glTF file with the `lodlets bake` command, add [`LodletsPlugin`] after Bevy's default
//! plugins and spawn a [`LodModel`]:
//!
//! ```
//! use bevy::prelude::*;
//! use bevy_lodlets::{LodModel, LodModelAsset};
//!
//! fn plant(mut commands: Commands, assets: Res<AssetServer>) {
//!     let tree: Handle<LodModelAsset> = assets.load("trees/linden.lodlets");
//!     for x in [-4., 4.] {
//!         commands.spawn((LodModel::new(tree.clone()), Transform::from_xyz(x, 0., 0.)));
//!     }
//! }
//! ```
//!
//! Spawn [`lodlets_camera`] for a camera with all required prepasses and MSAA off. Directional
//! lights can cast shadows.
//!
//! - Tags in the bake settings decide which parts turn into voxels. See [`lodlets::ModelConfig`].
//! - [`LodModelMaterials`] replaces a model's materials.
//! - [`LodColorPlugin`] changes colours with your own function, which can read
//!   [`LodModel::custom`] and differ from copy to copy.
//! - [`LodMovement`] moves triangles, for example in the wind.
//! - [`LodFarGroup`] draws the voxels of many distant models as one mesh.
//! - [`lodlets_wgpu`] can also bake inside your app, straight from GPU buffers.
//! - [`bake`] converts Bevy's meshes and images for the baker.
pub mod bake;
mod composite;
mod plugin;
mod ranges;
mod settings;
mod shaders;

pub use lodlets::budget::{
    Budget as LodBudget, LightMemory as LodLightMemory, Memory as LodMemory, Sharpen as LodSharpen,
    Timing as LodTiming,
};
pub use lodlets::rules::HandoffMode;
pub use lodlets::{FarQuality, Quality, ViewQuality};
pub use lodlets_wgpu::draw::{ChunkSettings as LodChunks, ChunkStats as LodChunkStats};
pub use lodlets_wgpu::draw::{
    FarGroup, Residency as LodResidency, StreamStats as LodStreamStats, Streaming as LodStreaming,
};
pub use plugin::{
    CameraQuality, FadingMaterialPlugin, LodColorPlugin, LodColorTable, LodCombinedData, LodCopy,
    LodFarGroup, LodFarMember, LodLightStats, LodLighting, LodModel, LodModelAsset,
    LodModelMaterials, LodModelSettings, LodModelStats, LodMovement, LodPointLight, LodQuality,
    LodSun, LodWireframe, ShowRepresentations, SkipHiddenMeshlets, lodlets_camera,
    surface_material,
};
#[doc(hidden)]
pub use plugin::{MatteMeshlets, StepTimes, ray_study};
pub use settings::{LodDrawSettings, LodSampling, ShadowCache};

use bevy::prelude::{App, Plugin};

/// Loads and draws [`LodModel`]s. Add it after Bevy's default plugins.
pub struct LodletsPlugin;

impl Plugin for LodletsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<LodDrawSettings>();
        plugin::install(app);
    }
}
