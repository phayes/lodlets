//! Draws combined models from `.lodlets` files, or straight from GPU buffers.
use crate::{
    HandoffMode, LodDrawSettings, LodSampling, ShadowCache, composite::Composite, shaders,
};
use bevy::{
    app::SubApp,
    camera::MainPassResolutionOverride,
    core_pipeline::{
        Core3d, Core3dSystems,
        core_3d::CORE_3D_DEPTH_FORMAT,
        deferred::{
            DEFERRED_LIGHTING_PASS_ID_FORMAT, DEFERRED_PREPASS_FORMAT,
            copy_lighting_id::copy_deferred_lighting_id,
        },
        prepass::{
            MOTION_VECTOR_PREPASS_FORMAT, NORMAL_PREPASS_FORMAT, PreviousViewUniformOffset,
            PreviousViewUniforms, ViewPrepassTextures,
        },
    },
    diagnostic::FrameCount,
    ecs::entity_disabling::Disabled,
    pbr::{
        LATE_SHADOW_PASS, PrepassViewBindGroup, ShadowView, ViewLightEntities, per_view_shadow_pass,
    },
    prelude::*,
    render::{
        Extract, ExtractSchedule, Render, RenderApp, RenderSystems,
        camera::{ExtractedCamera, MipBias, TemporalJitter},
        extract_component::{ExtractComponent, ExtractComponentPlugin},
        material_bind_groups::MaterialBindGroupAllocators,
        renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
        texture::ColorAttachment,
        view::{
            ExtractedView, RetainedViewEntity, ViewDepthStencilTexture, ViewUniformOffset,
            ViewUniforms,
        },
    },
    tasks::{AsyncComputeTaskPool, IoTaskPool, Task, block_on, futures_lite::future},
};
use lodlets_wgpu::draw::{
    self, Bindings, Canvas, DrawModel, FarGroup, Formats, FrameSettings, FrameView, GroupId,
    Loader, Loading, Look, Member, Pattern, Program, Programs, Renderer, ShadowProgram,
    StreamStats as LodStreamStats, Streaming as LodStreaming, Targets, Update, ViewId, Watch,
};
use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    sync::{Arc, Mutex},
};
use wgpu as w;

mod assets;
mod hooks;
mod materials;
mod quality;
mod scene;

use assets::FileLoader;
pub use assets::LodModelAsset;
use hooks::{Combined, Recolor};
pub use hooks::{LodColorPlugin, LodColorTable, LodCombinedData, LodCopy, LodMovement};
use materials::{Choices, Looks, Made, MaterialSet, Status};
pub use materials::{FadingMaterialPlugin, LodModelMaterials, surface_material};
pub use quality::{CameraQuality, LodQuality};
use scene::{Kept, Placed, Scene, object_id};

mod components;
mod diagnostics;
mod extract;
mod lighting;
mod sky;
pub use sky::{LodLightStats, LodLighting, LodPointLight, LodSun};
mod loading;
mod render;
mod views;

pub use components::{
    LodFarGroup, LodFarMember, LodModel, LodModelSettings, LodWireframe, MatteMeshlets,
    ShowRepresentations, SkipHiddenMeshlets,
};
pub use diagnostics::{LodModelStats, StepTimes};
use extract::extract;
use loading::load;
use render::{draw_models, formats, programs};
pub use views::lodlets_camera;
use views::{CameraData, describe};

type Id = AssetId<LodModelAsset>;

fn group_id(group: Entity) -> GroupId {
    GroupId(group.to_bits())
}

fn view_id(view: &RetainedViewEntity) -> ViewId {
    // No entity is zero, so zero can stand for a missing one.
    let other = view.auxiliary_entity.map_or(0, |entity| entity.to_bits());
    ViewId([view.main_entity.to_bits(), other, view.subview_index.into()])
}

/// Preparation and upload status for one model asset.
enum State {
    Starting(Task<anyhow::Result<Loading>>),
    Loading(Loading),
    Ready(Arc<DrawModel>),
    Failed,
}

/// Used by both model loading tasks and drawing.
struct Shared {
    loader: Loader,
    composite: Composite,
    /// Whether the app supplied a `recolor` function.
    recolors: bool,
}

impl Shared {
    /// Creates a loader with the app's optional colour function and its shader resources.
    fn new(recolor: Option<Recolor>) -> Self {
        let spawn: draw::Spawn = Arc::new(|job| IoTaskPool::get().spawn(job).detach());
        Self {
            recolors: recolor.is_some(),
            loader: Loader::new(formats(), programs(recolor), Some(spawn)),
            composite: default(),
        }
    }
}

impl Default for Shared {
    fn default() -> Self {
        Self::new(None)
    }
}

/// Install before loading the first model in the grove experiment only. Value 1 writes
/// a cell key into the G-buffer. Values 5 and 9 discard that many of every ten pixels.
#[doc(hidden)]
pub fn ray_study(app: &mut App, mode: u32) {
    assert!(matches!(mode, 1 | 5 | 9));
    let mut models = app
        .sub_app_mut(RenderApp)
        .world_mut()
        .resource_mut::<Models>();
    assert!(models.states.is_empty());
    let mut p = programs(None);
    p.voxels.source = shaders::STUDY.into();
    p.voxels.early_depth = Some(shaders::EARLY_STUDY.into());
    let mut format = formats();
    format.words[0] = mode;
    let spawn: draw::Spawn = Arc::new(|job| IoTaskPool::get().spawn(job).detach());
    models.shared = Arc::new(Shared {
        loader: Loader::new(format, p, Some(spawn)),
        composite: default(),
        recolors: false,
    });
}

#[derive(Resource, Default)]
struct Models {
    states: HashMap<Id, (LodModelAsset, State)>,
    /// Models whose asset was replaced, while something still draws them.
    replaced: Vec<(LodModelAsset, Arc<DrawModel>)>,
    shared: Arc<Shared>,
    /// What to draw meshes with, by number in [`Scene::sets`].
    looks: Vec<Status>,
    renderer: Renderer,
    budget: draw::FrameBudget,
    timed_views: HashSet<RetainedViewEntity>,
    kept: Kept,
    chunks: Option<draw::Chunks>,
    /// Cameras with a preparation error. Log once until preparation succeeds again.
    too_large: HashSet<ViewId>,
}

pub(crate) fn install(app: &mut App) {
    app.init_asset::<LodModelAsset>()
        .init_asset_loader::<FileLoader>()
        .init_resource::<LodModelSettings>()
        .init_resource::<LodQuality>()
        .add_systems(PostUpdate, diagnostics::check_cameras)
        .add_plugins((
            ExtractComponentPlugin::<LodLighting>::default(),
            ExtractComponentPlugin::<CameraQuality>::default(),
            ExtractComponentPlugin::<SkipHiddenMeshlets>::default(),
            ExtractComponentPlugin::<ShowRepresentations>::default(),
            ExtractComponentPlugin::<MatteMeshlets>::default(),
            ExtractComponentPlugin::<LodWireframe>::default(),
        ));
    materials::install(app);
    lighting::install(app);
    sky::install_sun(app);
    if let Some(render) = app.get_sub_app_mut(RenderApp) {
        install_render(render);
    }
}

fn install_render(app: &mut SubApp) {
    materials::install_render(app);
    sky::install(app);
    app.init_resource::<Scene>()
        .init_resource::<Models>()
        .init_resource::<LodModelStats>()
        .init_resource::<Combined>()
        .add_systems(ExtractSchedule, (extract, hooks::extract_combined))
        .add_systems(Render, load.in_set(RenderSystems::PrepareResources))
        .add_systems(
            Core3d,
            draw_models
                .after(Core3dSystems::Prepass)
                .after(per_view_shadow_pass::<LATE_SHADOW_PASS>)
                .before(copy_deferred_lighting_id),
        );
}
