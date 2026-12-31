//! A signed change to the directional contribution in the HDR image.
use super::*;
use bevy::{
    asset::uuid_handle,
    core_pipeline::{core_3d::main_opaque_pass_3d, prepass::DeferredPrepass},
    pbr::{
        MeshPipelineKey, MeshViewBindGroup, ViewKeyCache,
        deferred::{DeferredLightingLayout, DeferredLightingPipeline, SkipDeferredLighting},
    },
    render::{
        render_resource::{
            BindGroupLayoutDescriptor, BindGroupLayoutEntries, CachedPipelineState,
            CachedRenderPipelineId, PipelineCache, SpecializedRenderPipeline,
            binding_types::{texture_2d, uniform_buffer},
        },
        view::ViewTarget,
    },
};

/// Ray shadows for a deferred HDR camera's first directional light. Set
/// `direction` toward the light and `near` to its last cascade's far bound.
/// Both distances are positive view depths. Keep `near` below 92% of
/// `far` and `far` within the grid.
#[derive(Debug, Clone, Copy)]
pub struct LodSun {
    pub direction: Vec3,
    pub near: f32,
    pub far: f32,
    pub half_resolution: bool,
}

impl LodSun {
    pub(super) fn valid(self) -> bool {
        self.direction.try_normalize().is_some()
            && self.near > 0.
            && self.far.is_finite()
            && self.near < self.far * 0.92
    }
}

const MATERIAL: Handle<Shader> = uuid_handle!("7bd5b17a-0b8f-453a-9bab-b9f9d3a469ee");
#[derive(Resource, Default)]
struct Programs(HashMap<MeshPipelineKey, (CachedRenderPipelineId, bool)>);

pub(super) fn install(app: &mut App) {
    if app.get_sub_app(RenderApp).is_none() {
        return;
    }
    app.world_mut()
        .resource_mut::<Assets<Shader>>()
        .insert(
            MATERIAL.id(),
            Shader::from_wesl(include_str!("sun.wesl"), "embedded://bevy_lodlets/sun.wesl"),
        )
        .unwrap();
    app.sub_app_mut(RenderApp)
        .init_resource::<Programs>()
        .add_systems(Render, prepare.in_set(RenderSystems::PrepareBindGroups))
        .add_systems(
            Core3d,
            sunlight
                .in_set(Core3dSystems::MainPass)
                .after(deferred_lighting)
                .before(main_opaque_pass_3d),
        );
}

type Eligible = (With<DeferredPrepass>, Without<SkipDeferredLighting>);

fn prepare(
    views: Query<(&ExtractedView, &LodLighting), Eligible>,
    layout: Option<Res<DeferredLightingLayout>>,
    keys: Res<ViewKeyCache>,
    cache: Res<PipelineCache>,
    mut programs: ResMut<Programs>,
) {
    let Some(layout) = layout else {
        return;
    };
    for (view, lighting) in &views {
        if !lighting.sun.is_some_and(LodSun::valid) {
            continue;
        }
        let Some(&key) = keys.get(&view.retained_view_entity) else {
            continue;
        };
        let (id, reported) = programs.0.entry(key).or_insert_with(|| {
            let mut p = layout.specialize(key);
            p.label = Some("LODlets distant sunlight".into());
            p.depth_stencil = None;
            p.layout[2] = BindGroupLayoutDescriptor::new(
                "LODlets shadow visibility",
                &BindGroupLayoutEntries::sequential(
                    w::ShaderStages::FRAGMENT,
                    (
                        texture_2d(w::TextureSampleType::Float { filterable: false }),
                        uniform_buffer::<Vec4>(false),
                    ),
                ),
            );
            p.vertex.shader = MATERIAL;
            let f = p.fragment.as_mut().unwrap();
            f.shader = MATERIAL;
            f.targets[0] = Some(direct::additive());
            (cache.queue_render_pipeline(p), false)
        });
        if let CachedPipelineState::Err(err) = cache.get_render_pipeline_state(*id) {
            use bevy::shader::ShaderCacheError;
            if !*reported
                && !matches!(
                    err,
                    ShaderCacheError::ShaderNotLoaded(_)
                        | ShaderCacheError::ShaderImportNotYetAvailable
                )
            {
                tracing::error!("Cannot apply sun shadow correction: {err}");
                *reported = true;
            }
        } else {
            *reported = false;
        }
    }
}
fn source() -> String {
    [
        LIGHT_GRID,
        FRAME,
        SCREEN,
        include_str!("surface.wgsl"),
        include_str!("solar.wgsl"),
    ]
    .join("\n")
}

pub(super) struct Pass {
    march: w::ComputePipeline,
    image: Option<(UVec2, w::TextureView)>,
    reduced: bool,
    timer: draw::FrameBudget,
}
impl Pass {
    fn new(d: &w::Device) -> Self {
        let module = shader(d, source());
        let march = d.create_compute_pipeline(&w::ComputePipelineDescriptor {
            label: Some("LODlets sun rays"),
            module: &module,
            layout: None,
            entry_point: Some("sunlight"),
            compilation_options: default(),
            cache: None,
        });
        Self {
            march,
            image: None,
            reduced: false,
            timer: default(),
        }
    }
    fn fit(&mut self, d: &w::Device, size: UVec2, full: UVec2) {
        // Reuse the top left quarter for a cheaper frame after a full one.
        if self
            .image
            .as_ref()
            .is_none_or(|(s, _)| *s != size && *s != full)
        {
            let t = d.create_texture(&w::TextureDescriptor {
                label: Some("LODlets sun visibility"),
                size: w::Extent3d {
                    width: size.x,
                    height: size.y,
                    depth_or_array_layers: 1,
                },
                dimension: w::TextureDimension::D2,
                format: w::TextureFormat::Rgba16Float,
                mip_level_count: 1,
                sample_count: 1,
                usage: w::TextureUsages::STORAGE_BINDING | w::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            self.image = Some((size, t.create_view(&default())));
        }
    }
}

type SunCamera<'a> = (
    Camera<'a>,
    &'a ViewTarget,
    &'a MeshViewBindGroup,
    &'a DeferredLightingPipeline,
);
fn sunlight(
    camera: ViewQuery<SunCamera>,
    (programs, cache, keys): (Res<Programs>, Res<PipelineCache>, Res<ViewKeyCache>),
    mut views: ResMut<Views>,
    (mut stats, detail): (ResMut<LodLightStats>, Res<LodModelStats>),
    mut models: ResMut<Models>,
    (device, queue): (Res<RenderDevice>, Res<RenderQueue>),
    mut ctx: RenderContext,
) {
    let ((view, lighting, textures, jitter, resolution, msaa), target, bindings, main) =
        camera.into_inner();
    let Some(sun) = lighting.sun.filter(|s| s.valid()) else {
        return;
    };
    let dir = sun.direction.normalize();
    let viewport = view.main_pass_viewport(resolution);
    let id = view.retained_view_entity;
    if *msaa != Msaa::Off
        || target.main_texture_format() != w::TextureFormat::Rgba16Float
        || viewport.zw().min_element() == 0
        || cache.get_render_pipeline(main.pipeline_id).is_none()
    {
        return;
    }
    let (Some(gb), Some(depth)) = (textures.deferred_view(), textures.depth_only_view()) else {
        return;
    };
    let Some(p) = keys
        .get(&id)
        .and_then(|key| programs.0.get(key))
        .and_then(|(id, _)| cache.get_render_pipeline(*id))
    else {
        return;
    };
    let Some(state) = views
        .states
        .get_mut(&id)
        .filter(|s| Arc::ptr_eq(&s.scene, &lighting.scene) && s.edge == lighting.edge)
    else {
        return;
    };
    let d = device.wgpu_device();
    let pass = state.sun.get_or_insert_with(|| Pass::new(d));
    let timed = models.timed_views.contains(&id);
    pass.reduced = reduced(timed, detail.timing.step, 12, pass.reduced);
    let stride = if sun.half_resolution || pass.reduced {
        2u32
    } else {
        1
    };
    let size = (viewport.zw() + stride - 1) / stride;
    pass.fit(d, size, viewport.zw());
    let image = &pass.image.as_ref().unwrap().1;
    let frame = world_from_clip(view, viewport, jitter);
    let mut data = [0u32; 24];
    data[..16].copy_from_slice(bytemuck::cast_slice(&frame.to_cols_array()));
    data[16..20].copy_from_slice(&viewport.to_array());
    let uniform = |data: &[u8]| {
        d.create_buffer_init(&w::util::BufferInitDescriptor {
            label: None,
            contents: data,
            usage: U::UNIFORM,
        })
    };
    let u = uniform(bytemuck::cast_slice(&data));
    let fade = 0.78 * sun.near;
    let mut params = [0u32; 12];
    params[..4].copy_from_slice(&dir.extend(fade).to_array().map(f32::to_bits));
    params[4..8].copy_from_slice(
        &view
            .world_from_view
            .translation()
            .extend(sun.far)
            .to_array()
            .map(f32::to_bits),
    );
    params[8..11].copy_from_slice(
        &(-view.world_from_view.to_matrix().z_axis.truncate())
            .to_array()
            .map(f32::to_bits),
    );
    params[11] = stride;
    let s = uniform(bytemuck::cast_slice(&params));
    let region = uniform(bytemuck::cast_slice(&[
        fade,
        sun.near,
        sun.far,
        stride as f32,
    ]));
    let [a, b] = state.grid.bindings();
    let compute = d.create_bind_group(&w::BindGroupDescriptor {
        label: None,
        layout: &pass.march.get_bind_group_layout(0),
        entries: &[
            a,
            b,
            whole(&(2, &u)),
            texture(4, gb),
            texture(5, depth),
            whole(&(6, &s)),
            texture(7, image),
        ],
    });
    let group = d.create_bind_group(&w::BindGroupDescriptor {
        label: None,
        layout: &p.get_bind_group_layout(2),
        entries: &[texture(0, image), whole(&(1, &region))],
    });
    let color = target.main_texture_view();
    let enc = ctx.command_encoder();
    stats.sun_ready = true;
    stats.sun_ms = pass
        .timer
        .begin_frame(d, &queue, lighting.measure.then_some(2.), 1.)
        .measured_ms;
    if timed {
        models.budget.begin_hdr(d, enc, color);
    }
    pass.timer.begin_hdr(d, enc, color);
    let mut c = enc.begin_compute_pass(&w::ComputePassDescriptor {
        label: Some("LODlets sun rays"),
        ..default()
    });
    c.set_pipeline(&pass.march);
    c.set_bind_group(0, &compute, &[]);
    c.dispatch_workgroups(size.x.div_ceil(8), size.y.div_ceil(8), 1);
    drop(c);
    let mut r = enc.begin_render_pass(&w::RenderPassDescriptor {
        label: Some("LODlets sun correction"),
        color_attachments: &[Some(w::RenderPassColorAttachment {
            view: color,
            resolve_target: None,
            depth_slice: None,
            ops: w::Operations {
                load: w::LoadOp::Load,
                store: w::StoreOp::Store,
            },
        })],
        ..default()
    });
    r.set_scissor_rect(viewport.x, viewport.y, viewport.z, viewport.w);
    r.set_pipeline(p);
    r.set_bind_group(0, &*bindings.main, &bindings.main_offsets);
    r.set_bind_group(1, &*bindings.binding_array, &[]);
    r.set_bind_group(2, &group, &[]);
    r.draw(0..3, 0..1);
    drop(r);
    pass.timer.end_hdr(d, enc, color);
    if timed {
        models.budget.end_hdr(d, enc, color);
    }
}

#[cfg(test)]
#[test]
fn sun_shader() {
    let src = source();
    let m =
        naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&m)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
}
