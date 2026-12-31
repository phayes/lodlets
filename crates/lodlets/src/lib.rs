//! Plan models, bake voxels, read and write [`.lodlets`](ModelFile) files and make LOD decisions without a device.
//! [`SourceModel`] holds authored geometry. [`Scene`] tracks placed objects between frames.
//! Enable `cpu-meshlets` to bake a complete model with `cpu::CpuBaker`.
//! Enable `import` to load glTF and YAML, or `parallel` to bake on multiple CPU threads.
pub mod bounds;
pub mod budget;
mod config;
#[cfg(feature = "cpu-meshlets")]
pub mod cpu;
pub mod file;
mod fingerprint;
pub mod handoff;
pub mod ids;
#[cfg(feature = "import")]
mod import;
mod layout;
pub mod lighting;
pub mod model;
mod packed;
mod palette;
pub mod places;
mod plan;
mod quality;
pub mod rules;
pub mod scene;
pub mod selection;
pub mod slices;
#[cfg(feature = "import")]
mod tangents;
mod textures;
pub use textures::mips::{bake_textures, runtime_textures};
pub mod tiles;
mod vertex;
pub mod view;
pub mod voxels;
pub mod walk;

pub use bake::{Density, KeepFilled, Mesh, Wrap};
pub use config::{
    Lod, MaterialSettings, MeshletSettings, ModelConfig, PartPolicy, PartPreset, Policy,
    SharedVoxels, Use, VoxletSettings,
};
pub use file::{
    LevelEntry, ModelFile, StoredLevel, StoredTexture, StoredVoxels, TextureFormat, TextureInfo,
    ranges,
};
#[cfg(feature = "import")]
pub use fingerprint::file_identity;
pub use ids::{GroupId, ObjectId, ViewId};
pub use layout::{ModelLayout, ModelLod, ModelMesh};
pub use model::{
    Image, Material, ModelScene, Placement, SourceModel, Surface, VOXEL_REFLECTANCE,
    VOXEL_ROUGHNESS,
};
pub use packed::{PackedVertices, VertexColor, VertexFormat};
pub use palette::VoxelMaterial;
pub use plan::{Assignment, ModelPlan, Part, PartOrigin, PartRules, divide};
pub use quality::{FarQuality, Quality, ViewQuality};
pub use rules::HandoffMode;
pub use scene::{Entry, Object, Scene};
pub use selection::MeshletLimits;
pub use vertex::Vertex;
pub use view::{Camera, FrameView, Pattern};
pub use voxels::bake;
