//! Lights transmitting pixels with Bevy's view and light bindings.
use bevy::{
    asset::uuid_handle,
    camera::{MainPassResolutionOverride, Viewport},
    core_pipeline::{
        Core3d, Core3dSystems, deferred::copy_lighting_id::DeferredLightingIdDepthTexture,
        prepass::DeferredPrepass,
    },
    pbr::{
        MeshPipelineKey, MeshViewBindGroup, ViewKeyCache,
        deferred::{
            DeferredLightingLayout, DeferredLightingPipeline, PbrDeferredLightingDepthId,
            SkipDeferredLighting, deferred_lighting,
        },
    },
    prelude::*,
    render::{
        Render, RenderApp, RenderSystems,
        camera::ExtractedCamera,
        render_resource::*,
        renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
        view::{ExtractedView, ViewTarget},
    },
};
use std::collections::HashMap;

const SHADER: Handle<Shader> = uuid_handle!("b33bddde-7739-4a72-9169-31296276e623");
pub(super) const PASS: u8 = 2;

pub(super) fn install(app: &mut App) {
    if app.get_sub_app(RenderApp).is_none() {
        return;
    }
    let shader = Shader::from_wesl(
        include_str!("lighting.wesl"),
        "embedded://bevy_lodlets/lighting.wesl",
    );
    app.world_mut()
        .resource_mut::<Assets<Shader>>()
        .insert(SHADER.id(), shader)
        .unwrap();
    app.sub_app_mut(RenderApp)
        .init_resource::<Leaves>()
        .add_systems(Render, prepare.in_set(RenderSystems::PrepareBindGroups))
        .add_systems(
            Core3d,
            illuminate
                .in_set(Core3dSystems::MainPass)
                .before(deferred_lighting),
        );
}

struct Pass {
    pipeline: CachedRenderPipelineId,
    group: BindGroup,
    reported: bool,
}

#[derive(Resource, Default)]
pub(super) struct Leaves(HashMap<MeshPipelineKey, Pass>);

fn prepare(
    cameras: Query<&ExtractedView, (With<DeferredPrepass>, Without<SkipDeferredLighting>)>,
    layout: Option<Res<DeferredLightingLayout>>,
    keys: Res<ViewKeyCache>,
    cache: Res<PipelineCache>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    (mut leaves, scene): (ResMut<Leaves>, Res<super::Scene>),
) {
    if scene.transmitting.is_empty() {
        return;
    }
    let Some(layout) = layout else {
        return;
    };
    for view in &cameras {
        let Some(&key) = keys.get(&view.retained_view_entity) else {
            continue;
        };
        let pass = leaves.0.entry(key).or_insert_with(|| {
            let mut desc = layout.specialize(key);
            desc.label = Some("LODlets leaf lighting".into());
            let fragment = desc.fragment.as_mut().unwrap();
            fragment.shader = SHADER;
            fragment
                .shader_defs
                .push("STANDARD_MATERIAL_DIFFUSE_TRANSMISSION".into());
            let mut id = UniformBuffer::from(PbrDeferredLightingDepthId::new(PASS));
            id.write_buffer(&device, &queue);
            let group = device.create_bind_group(
                "LODlets leaf lighting",
                &cache.get_bind_group_layout(&desc.layout[2]),
                &BindGroupEntries::single(id.binding().unwrap()),
            );
            Pass {
                pipeline: cache.queue_render_pipeline(desc),
                group,
                reported: false,
            }
        });
        use bevy::shader::ShaderCacheError;
        if let CachedPipelineState::Err(error) = cache.get_render_pipeline_state(pass.pipeline) {
            let waiting = matches!(
                error,
                ShaderCacheError::ShaderNotLoaded(_)
                    | ShaderCacheError::ShaderImportNotYetAvailable
            );
            if !waiting && !pass.reported {
                tracing::error!("LODlets cannot light transmitting models in this view: {error}");
                pass.reported = true;
            }
        } else {
            pass.reported = false;
        }
    }
}

#[derive(bevy::ecs::system::SystemParam)]
pub(super) struct Lighting<'w> {
    keys: Res<'w, ViewKeyCache>,
    cache: Res<'w, PipelineCache>,
    leaves: Res<'w, Leaves>,
}

impl Lighting<'_> {
    fn pass(&self, view: &ExtractedView) -> Option<(&Pass, &RenderPipeline)> {
        let key = self.keys.get(&view.retained_view_entity)?;
        let pass = self.leaves.0.get(key)?;
        Some((pass, self.cache.get_render_pipeline(pass.pipeline)?))
    }

    pub(super) fn ready(&self, view: &ExtractedView) -> bool {
        self.keys.get(&view.retained_view_entity).is_none() || self.pass(view).is_some()
    }
}

type Camera<'a> = (
    &'a ExtractedView,
    &'a ExtractedCamera,
    Option<&'a MainPassResolutionOverride>,
    &'a MeshViewBindGroup,
    &'a ViewTarget,
    &'a DeferredLightingIdDepthTexture,
    &'a DeferredLightingPipeline,
);

/// The default lighting pass discards the ID depth texture, so read and preserve it first.
pub(super) fn illuminate(
    view: ViewQuery<Camera>,
    lighting: Lighting,
    scene: Res<super::Scene>,
    mut ctx: RenderContext,
) {
    if scene.transmitting.is_empty() {
        return;
    }
    let (view, camera, resolution, bindings, target, depth, _) = view.into_inner();
    let Some((pass, pipeline)) = lighting.pass(view) else {
        return;
    };
    let mut render = ctx.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("LODlets leaf lighting"),
        color_attachments: &[Some(target.get_color_attachment())],
        depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
            view: &depth.texture.default_view,
            depth_ops: Some(Operations {
                load: LoadOp::Load,
                store: StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        ..default()
    });
    if let Some(viewport) =
        Viewport::from_viewport_and_override(camera.viewport.as_ref(), resolution)
    {
        render.set_camera_viewport(&viewport);
    }
    render.set_render_pipeline(pipeline);
    render.set_bind_group(0, &bindings.main, &bindings.main_offsets);
    render.set_bind_group(1, &bindings.binding_array, &[]);
    render.set_bind_group(2, &pass.group, &[]);
    render.draw(0..3, 0..1);
}
