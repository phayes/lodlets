//! Camera-local visibility for deferred sky, point and directional lighting.
use super::*;
use bevy::pbr::deferred::deferred_lighting;
use lodlets_wgpu::{
    buffer::whole,
    lighting::{LIGHT_GRID, LightGrid, LightScene},
};
use wgpu::{BufferUsages as U, util::DeviceExt};

mod direct;
mod sun;
pub use sun::LodSun;
pub(super) fn install_sun(app: &mut App) {
    sun::install(app);
}
pub use direct::LodPointLight;

/// Opt in on a deferred 3D camera with depth and no MSAA. Replace the scene Arc
/// when the static geometry changes. Point and sun passes require HDR
/// (`Rgba16Float`). Direct sunlight is unaffected by sky occlusion.
#[derive(Component, Clone, ExtractComponent)]
#[extract_app(RenderApp)]
pub struct LodLighting {
    pub scene: Arc<LightScene>,
    /// How strongly sky visibility modulates ambient light, from zero to one.
    pub sky: f32,
    /// The first 256 valid lights intersecting this view contribute to the
    /// deferred HDR image. No Bevy point lights are needed.
    pub points: Vec<LodPointLight>,
    /// Up to two shadow rays per receiver. Remaining lights are unshadowed.
    pub point_rays: u32,
    /// Far shadows for the first Bevy directional light.
    pub sun: Option<LodSun>,
    /// Width of the finest camera cell, in world units.
    pub edge: f32,
    /// Request delayed timings in the render world's [`LodLightStats`].
    pub measure: bool,
}
impl LodLighting {
    pub fn new(scene: Arc<LightScene>) -> Self {
        Self {
            scene,
            sky: 1.,
            points: vec![],
            point_rays: 2,
            sun: None,
            edge: 0.5,
            measure: false,
        }
    }
}

/// Statistics for the most recent participating view.
#[derive(Resource, Default, Debug)]
pub struct LodLightStats {
    pub milliseconds: Option<f32>,
    pub rebuilt: u32,
    pub gathering: bool,
    /// Direct lighting interval, separate from sky and grid work.
    pub direct_ms: Option<f32>,
    pub point_ready: bool,
    pub sun_ms: Option<f32>,
    pub sun_ready: bool,
    /// Upper bound for the number of point-light fragments, before depth or range tests.
    pub point_pixels: u64,
    pub point_rays: u32,
}

pub(super) fn install(app: &mut SubApp) {
    direct::install(app);
    app.init_resource::<Views>()
        .init_resource::<LodLightStats>()
        .add_systems(
            Render,
            (|mut stats: ResMut<LodLightStats>| *stats = default())
                .in_set(RenderSystems::PrepareResources),
        )
        .add_systems(Render, prune.in_set(RenderSystems::Cleanup))
        .add_systems(
            Core3d,
            apply
                .in_set(Core3dSystems::MainPass)
                .before(lighting::illuminate)
                .before(deferred_lighting),
        );
}

#[derive(Default, Resource)]
struct Views {
    states: HashMap<RetainedViewEntity, State>,
    warnings: HashMap<RetainedViewEntity, &'static str>,
}

fn prune(mut views: ResMut<Views>, active: Query<&ExtractedView, With<LodLighting>>) {
    let live = |id: &RetainedViewEntity| active.iter().any(|v| v.retained_view_entity == *id);
    views.states.retain(|id, _| live(id));
    views.warnings.retain(|id, _| live(id));
}

// Keep a three-step gap between reducing quality and restoring it.
fn reduced(timed: bool, step: u8, threshold: u8, was_low: bool) -> bool {
    timed && step >= if was_low { threshold - 3 } else { threshold }
}

const FRAME: &str = include_str!("sky/common.wgsl");
const SCREEN: &str = include_str!("sky/screen.wgsl");
const LABEL: Option<&str> = Some("LODlets sky visibility");

struct State {
    scene: Arc<LightScene>,
    grid: LightGrid,
    probes: w::Buffer,
    gather: w::ComputePipeline,
    shade: w::RenderPipeline,
    restore: w::RenderPipeline,
    scratch: Option<(UVec2, w::TextureView)>,
    low: Option<IVec3>,
    remaining: u32,
    timer: draw::FrameBudget,
    direct: Option<direct::Pass>,
    sun: Option<sun::Pass>,
    edge: f32,
}

fn shader(d: &w::Device, src: String) -> w::ShaderModule {
    d.create_shader_module(w::ShaderModuleDescriptor {
        label: LABEL,
        source: w::ShaderSource::Wgsl(src.into()),
    })
}
fn pipeline(
    d: &w::Device,
    module: &w::ShaderModule,
    entry: &str,
    target: w::ColorTargetState,
) -> w::RenderPipeline {
    d.create_render_pipeline(&w::RenderPipelineDescriptor {
        label: LABEL,
        layout: None,
        vertex: w::VertexState {
            module,
            entry_point: Some("triangle"),
            buffers: &[],
            compilation_options: default(),
        },
        fragment: Some(w::FragmentState {
            module,
            entry_point: Some(entry),
            targets: &[Some(target)],
            compilation_options: default(),
        }),
        primitive: default(),
        multisample: default(),
        depth_stencil: None,
        multiview_mask: None,
        cache: None,
    })
}
fn texture(binding: u32, t: &w::TextureView) -> w::BindGroupEntry<'_> {
    w::BindGroupEntry {
        binding,
        resource: w::BindingResource::TextureView(t),
    }
}
fn draw(
    enc: &mut w::CommandEncoder,
    viewport: UVec4,
    dest: &w::TextureView,
    p: &w::RenderPipeline,
    g: &w::BindGroup,
) {
    let mut pass = enc.begin_render_pass(&w::RenderPassDescriptor {
        label: LABEL,
        color_attachments: &[Some(w::RenderPassColorAttachment {
            view: dest,
            depth_slice: None,
            resolve_target: None,
            ops: w::Operations {
                load: w::LoadOp::Load,
                store: w::StoreOp::Store,
            },
        })],
        ..default()
    });
    pass.set_scissor_rect(viewport.x, viewport.y, viewport.z, viewport.w);
    pass.set_pipeline(p);
    pass.set_bind_group(0, g, &[]);
    pass.draw(0..3, 0..1);
}

impl State {
    fn new(d: &w::Device, scene: &Arc<LightScene>, edge: f32) -> anyhow::Result<Self> {
        let grid = LightGrid::new(d, scene, edge)?;
        let probes = d.create_buffer(&w::BufferDescriptor {
            label: LABEL,
            size: 40 * 40 * 20 * 32,
            usage: U::STORAGE,
            mapped_at_creation: false,
        });
        let module = shader(
            d,
            [LIGHT_GRID, FRAME, include_str!("sky/probes.wgsl")].join("\n"),
        );
        let gather = d.create_compute_pipeline(&w::ComputePipelineDescriptor {
            label: LABEL,
            module: &module,
            layout: None,
            entry_point: Some("gather"),
            compilation_options: default(),
            cache: None,
        });
        let module = shader(
            d,
            [FRAME, SCREEN, include_str!("sky/apply.wgsl")].join("\n"),
        );
        Ok(Self {
            grid,
            scene: scene.clone(),
            probes,
            gather,
            shade: pipeline(d, &module, "shade", DEFERRED_PREPASS_FORMAT.into()),
            restore: pipeline(d, &module, "restore", DEFERRED_PREPASS_FORMAT.into()),
            scratch: None,
            low: None,
            remaining: 0,
            timer: default(),
            direct: None,
            sun: None,
            edge,
        })
    }
    fn sample(
        &mut self,
        d: &w::Device,
        enc: &mut w::CommandEncoder,
        u: &w::Buffer,
        low: IVec3,
    ) -> bool {
        if self.low != Some(low) {
            self.low = Some(low);
            self.remaining = 8;
        }
        if self.remaining == 0 {
            return false;
        }
        self.remaining -= 1;
        let [a, b] = self.grid.bindings();
        let g = d.create_bind_group(&w::BindGroupDescriptor {
            label: LABEL,
            layout: &self.gather.get_bind_group_layout(0),
            entries: &[a, b, whole(&(2, u)), whole(&(3, &self.probes))],
        });
        let mut pass = enc.begin_compute_pass(&w::ComputePassDescriptor {
            label: LABEL,
            ..default()
        });
        pass.set_pipeline(&self.gather);
        pass.set_bind_group(0, &g, &[]);
        pass.dispatch_workgroups(10, 5, 10);
        true
    }
    fn shade(
        &mut self,
        d: &w::Device,
        enc: &mut w::CommandEncoder,
        u: &w::Buffer,
        viewport: UVec4,
        gb: &w::TextureView,
        depth: &w::TextureView,
    ) {
        let size = viewport.xy() + viewport.zw();
        if self.scratch.as_ref().is_none_or(|(s, _)| *s != size) {
            let temp = d.create_texture(&w::TextureDescriptor {
                texture_binding_view_dimension: None,
                label: LABEL,
                size: w::Extent3d {
                    width: size.x,
                    height: size.y,
                    depth_or_array_layers: 1,
                },
                dimension: w::TextureDimension::D2,
                format: DEFERRED_PREPASS_FORMAT,
                sample_count: 1,
                mip_level_count: 1,
                view_formats: &[],
                usage: w::TextureUsages::TEXTURE_BINDING | w::TextureUsages::RENDER_ATTACHMENT,
            });
            self.scratch = Some((size, temp.create_view(&default())));
        }
        let tmp = &self.scratch.as_ref().unwrap().1;
        let g = d.create_bind_group(&w::BindGroupDescriptor {
            label: LABEL,
            layout: &self.shade.get_bind_group_layout(0),
            entries: &[
                whole(&(2, u)),
                whole(&(3, &self.probes)),
                texture(4, gb),
                texture(5, depth),
            ],
        });
        draw(enc, viewport, tmp, &self.shade, &g);
        let g = d.create_bind_group(&w::BindGroupDescriptor {
            label: LABEL,
            layout: &self.restore.get_bind_group_layout(0),
            entries: &[texture(4, tmp)],
        });
        draw(enc, viewport, gb, &self.restore, &g);
    }
}

type Camera<'a> = (
    &'a ExtractedView,
    &'a LodLighting,
    &'a ViewPrepassTextures,
    Option<&'a TemporalJitter>,
    Option<&'a MainPassResolutionOverride>,
    &'a Msaa,
);

fn world_from_clip(view: &ExtractedView, viewport: UVec4, jitter: Option<&TemporalJitter>) -> Mat4 {
    let mut proj = view.clip_from_view;
    if let Some(j) = jitter {
        j.jitter_projection(&mut proj, viewport.zw().as_vec2());
    }
    view.world_from_view.to_matrix() * proj.inverse()
}

fn apply(
    camera: ViewQuery<(Camera, &bevy::render::view::ViewTarget)>,
    mut views: ResMut<Views>,
    mut stats: ResMut<LodLightStats>,
    mut models: ResMut<Models>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    mut ctx: RenderContext,
) {
    let ((view, lighting, textures, jitter, resolution, msaa), target) = camera.into_inner();
    *stats = default();
    let id = view.retained_view_entity;
    let direct = !lighting.points.is_empty() || lighting.sun.is_some();
    let hdr = target.main_texture_format() == w::TextureFormat::Rgba16Float;
    let valid_sun = lighting.sun.is_some_and(|s| s.valid());
    let warning = if *msaa != Msaa::Off {
        Some("voxel lighting requires MSAA off")
    } else if direct && !hdr {
        Some("point and sun lighting require Rgba16Float HDR")
    } else if lighting.sun.is_some() && !valid_sun {
        Some("invalid LodSun direction or range, expected 0 < near < 0.92 × far")
    } else {
        None
    };
    if let Some(message) = warning {
        if views.warnings.insert(id, message) != Some(message) {
            tracing::warn!(?id, "{message}");
        }
    } else {
        views.warnings.remove(&id);
    }
    let (Some(gb), Some(depth)) = (textures.deferred_view(), textures.depth_only_view()) else {
        return;
    };
    let viewport = view.main_pass_viewport(resolution);
    if *msaa != Msaa::Off
        || viewport.zw().min_element() == 0
        || (lighting.sky <= 0. && (!hdr || (lighting.points.is_empty() && !valid_sun)))
    {
        return;
    }
    let d = device.wgpu_device();
    if views
        .states
        .get(&id)
        .is_none_or(|s| !Arc::ptr_eq(&s.scene, &lighting.scene) || s.edge != lighting.edge)
    {
        match State::new(d, &lighting.scene, lighting.edge) {
            Ok(s) => {
                views.states.insert(id, s);
            }
            Err(error) => {
                tracing::error!("Cannot prepare voxel lighting: {error}");
                return;
            }
        }
    }
    let state = views.states.get_mut(&id).unwrap();
    let eye = view.world_from_view.translation();
    let low = (eye / 2.).round().as_ivec3() - IVec3::new(20, 10, 20);
    let world = world_from_clip(view, viewport, jitter);
    let mut data = [0u32; 24];
    data[..16].copy_from_slice(bytemuck::cast_slice(&world.to_cols_array()));
    data[16..20].copy_from_slice(&viewport.to_array());
    data[20..23].copy_from_slice(&low.as_uvec3().to_array());
    data[23] = lighting.sky.clamp(0., 1.).to_bits();
    let u = d.create_buffer_init(&w::util::BufferInitDescriptor {
        label: LABEL,
        contents: bytemuck::cast_slice(&data),
        usage: U::UNIFORM,
    });
    let enc = ctx.command_encoder();
    stats.milliseconds = state
        .timer
        .begin_frame(d, &queue, lighting.measure.then_some(2.), 1.)
        .measured_ms;
    let timed = models.timed_views.contains(&id);
    if timed {
        models.budget.begin_deferred(d, enc, gb);
    }
    state.timer.begin_deferred(d, enc, gb);
    stats.rebuilt = state.grid.update(d, enc, eye);
    if stats.rebuilt > 0 {
        state.low = None;
    }
    if lighting.sky > 0. {
        stats.gathering = state.sample(d, enc, &u, low);
        state.shade(d, enc, &u, viewport, gb, depth);
    }
    state.timer.end_deferred(d, enc, gb);
    if timed {
        models.budget.end_deferred(d, enc, gb);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_measured_cameras_follow_the_budget() {
        for t in [12, 16] {
            assert!(!reduced(false, 32, t, true));
            assert!(reduced(true, t, t, false));
            assert!(reduced(true, t - 2, t, true));
            assert!(!reduced(true, t - 2, t, false));
            assert!(!reduced(true, t - 4, t, true));
        }
    }
    #[test]
    fn sky_shaders() {
        for s in [
            [LIGHT_GRID, FRAME, include_str!("sky/probes.wgsl")].join("\n"),
            [FRAME, SCREEN, include_str!("sky/apply.wgsl")].join("\n"),
        ] {
            let module = naga::front::wgsl::parse_str(&s)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&s)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&s)));
        }
    }
}
