//! Camera-local visibility for deferred sky, point and directional lighting.
use super::*;
use bevy::pbr::deferred::{SkipDeferredLighting, deferred_lighting};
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
        .add_systems(
            Render,
            // Count lighting first so the loader knows how much model detail fits.
            prepare.in_set(RenderSystems::PrepareResources).before(load),
        )
        .add_systems(
            Core3d,
            apply
                .in_set(Core3dSystems::MainPass)
                .before(lighting::illuminate)
                .before(deferred_lighting),
        );
}

/// Lighting data kept for each camera with [`LodLighting`].
#[derive(Default, Resource)]
pub(super) struct Views {
    states: HashMap<RetainedViewEntity, State>,
    warnings: HashMap<RetainedViewEntity, &'static str>,
    /// Cameras that failed to prepare lighting. Report each failure once until setup succeeds.
    failed: HashSet<RetainedViewEntity>,
}

impl Views {
    /// Adds up GPU memory used by lighting across all cameras, including data kept for reuse.
    pub(super) fn memory(&self) -> draw::LightMemory {
        let mut all = draw::LightMemory::default();
        for state in self.states.values() {
            let own = state.memory();
            all.sources += own.sources;
            all.grids += own.grids;
            all.probes += own.probes;
            all.scratch += own.scratch;
            all.shadows += own.shadows;
            all.unused += own.unused;
        }
        all
    }

    /// Frees unused lighting data across all cameras, including grids for cameras with no effects.
    pub(super) fn release_unused(&mut self) {
        self.states.retain(|_, state| {
            state.release_unused();
            state.needs.any()
        });
    }

    /// Updates one camera's lighting data to match its scene and enabled effects.
    fn fit(
        &mut self,
        d: &w::Device,
        id: RetainedViewEntity,
        lighting: &LodLighting,
        needs: Needs,
    ) -> anyhow::Result<()> {
        // Changing the scene or cell width invalidates the whole grid.
        if self.states.get(&id).is_some_and(|s| !s.matches(lighting)) {
            self.states.remove(&id);
        }
        if needs.any() && !self.states.contains_key(&id) {
            let state = State::new(d, &lighting.scene, lighting.edge)?;
            self.states.insert(id, state);
        }
        if let Some(state) = self.states.get_mut(&id) {
            state.fit(d, needs);
        }
        Ok(())
    }
}

/// Lighting effects and image dimensions for one camera this frame.
#[derive(Clone, Copy, Default)]
struct Needs {
    /// Enables sky occlusion to darken areas sheltered from the sky.
    sky: bool,
    /// Enables point lights for this camera.
    points: bool,
    /// Sun shadow image dimensions in pixels, or `None` when sun shadows are off.
    sun: Option<UVec2>,
    /// Image dimensions in pixels needed to cover the viewport and its offset.
    corner: UVec2,
    /// Viewport width and height in pixels, excluding the offset.
    size: UVec2,
}

impl Needs {
    fn new(view: &ExtractedView, lighting: &LodLighting, viewport: UVec4) -> Self {
        let size = viewport.zw();
        if size.min_element() == 0 {
            return default();
        }
        let hdr = view.target_format == w::TextureFormat::Rgba16Float;
        let sun = lighting.sun.filter(|sun| hdr && sun.valid());
        Self {
            sky: lighting.sky > 0.,
            points: hdr && !lighting.points.is_empty(),
            sun: sun.map(|sun| match sun.half_resolution {
                true => sun::halved(size),
                false => size,
            }),
            corner: viewport.xy() + size,
            size,
        }
    }

    fn any(self) -> bool {
        self.sky || self.points || self.sun.is_some()
    }
}

type LitCamera<'a> = (
    &'a ExtractedView,
    &'a LodLighting,
    &'a Msaa,
    Option<&'a MainPassResolutionOverride>,
    Has<bevy::core_pipeline::prepass::DepthPrepass>,
    Has<bevy::core_pipeline::prepass::DeferredPrepass>,
    Has<SkipDeferredLighting>,
);

/// Updates lighting for active cameras and frees data for cameras that no longer use it.
fn prepare(mut views: ResMut<Views>, cameras: Query<LitCamera>, device: Res<RenderDevice>) {
    let live: HashSet<_> = cameras
        .iter()
        .map(|(view, ..)| view.retained_view_entity)
        .collect();
    let all = &mut *views;
    all.states.retain(|id, _| live.contains(id));
    all.warnings.retain(|id, _| live.contains(id));
    all.failed.retain(|id| live.contains(id));

    for (view, lighting, msaa, resolution, depth, deferred, custom) in &cameras {
        let mut needs = if *msaa == Msaa::Off && depth && deferred {
            Needs::new(view, lighting, view.main_pass_viewport(resolution))
        } else {
            default()
        };
        if custom {
            // Sun shadows darken the result of Bevy's lighting pass, which this camera skips.
            needs.sun = None;
        }
        let id = view.retained_view_entity;
        if let Err(error) = all.fit(device.wgpu_device(), id, lighting, needs) {
            if all.failed.insert(id) {
                tracing::error!("Cannot prepare voxel lighting: {error}");
            }
        } else {
            all.failed.remove(&id);
        }
    }
}

// Keep a three-step gap between reducing quality and restoring it.
fn reduced(timed: bool, step: u8, threshold: u8, was_low: bool) -> bool {
    timed && step >= if was_low { threshold - 3 } else { threshold }
}

const FRAME: &str = include_str!("sky/common.wgsl");
const SCREEN: &str = include_str!("sky/screen.wgsl");
const LABEL: Option<&str> = Some("LODlets sky visibility");

struct State {
    needs: Needs,
    scene: Arc<LightScene>,
    grid: LightGrid,
    /// Samples of sky visibility at points around the camera.
    probes: Option<w::Buffer>,
    gather: w::ComputePipeline,
    shade: w::RenderPipeline,
    restore: w::RenderPipeline,
    /// Temporary image for surface data after applying sky occlusion.
    scratch: Option<w::TextureView>,
    /// Image that records which pixels receive sunlight.
    sun_image: Option<w::TextureView>,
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
/// Discards images that fit none of the allowed sizes, even when the effect is off.
/// If the effect needs a new image, use the first size in `sizes`.
fn fit_image(
    d: &w::Device,
    image: &mut Option<w::TextureView>,
    used: bool,
    sizes: &[UVec2],
    (label, format, usage): (&str, w::TextureFormat, w::TextureUsages),
) {
    let old = image.as_ref().map(|image| image.texture().size());
    if old.is_some_and(|old| !sizes.contains(&UVec2::new(old.width, old.height))) {
        *image = None;
    }
    if used && image.is_none() {
        let new = d.create_texture(&w::TextureDescriptor {
            label: Some(label),
            size: w::Extent3d {
                width: sizes[0].x,
                height: sizes[0].y,
                depth_or_array_layers: 1,
            },
            dimension: w::TextureDimension::D2,
            format,
            sample_count: 1,
            mip_level_count: 1,
            view_formats: &[],
            usage: usage | w::TextureUsages::TEXTURE_BINDING,
            texture_binding_view_dimension: None,
        });
        *image = Some(new.create_view(&default()));
    }
}

/// Image size in bytes based on pixel count and format, or zero for a missing image.
fn image_bytes(image: &Option<w::TextureView>) -> u64 {
    image.as_ref().map_or(0, |image| {
        let (size, format) = (image.texture().size(), image.texture().format());
        let texel = format.block_copy_size(None).unwrap_or(0);
        u64::from(size.width) * u64::from(size.height) * u64::from(texel)
    })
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
            needs: default(),
            grid,
            scene: scene.clone(),
            probes: None,
            gather,
            shade: pipeline(d, &module, "shade", DEFERRED_PREPASS_FORMAT.into()),
            restore: pipeline(d, &module, "restore", DEFERRED_PREPASS_FORMAT.into()),
            scratch: None,
            sun_image: None,
            low: None,
            remaining: 0,
            timer: default(),
            direct: None,
            sun: None,
            edge,
        })
    }

    /// Whether the camera can reuse its grid for this scene and cell width.
    fn matches(&self, lighting: &LodLighting) -> bool {
        Arc::ptr_eq(&self.scene, &lighting.scene) && self.edge == lighting.edge
    }

    /// Allocates missing lighting data and keeps unused data for reuse if the images still fit.
    fn fit(&mut self, d: &w::Device, needs: Needs) {
        self.needs = needs;
        if needs.sky && self.probes.is_none() {
            self.probes = Some(d.create_buffer(&w::BufferDescriptor {
                label: LABEL,
                size: 40 * 40 * 20 * 32,
                usage: U::STORAGE,
                mapped_at_creation: false,
            }));
            // Resample the whole region because the new buffer has no sky measurements.
            self.low = None;
        }
        fit_image(
            d,
            &mut self.scratch,
            needs.sky,
            &[needs.corner],
            (
                "LODlets sky visibility",
                DEFERRED_PREPASS_FORMAT,
                w::TextureUsages::RENDER_ATTACHMENT,
            ),
        );
        let sun_sizes = needs
            .sun
            .map_or(vec![needs.size, sun::halved(needs.size)], |size| vec![size]);
        fit_image(
            d,
            &mut self.sun_image,
            needs.sun.is_some(),
            &sun_sizes,
            (
                "LODlets sun visibility",
                w::TextureFormat::Rgba16Float,
                w::TextureUsages::STORAGE_BINDING,
            ),
        );
    }

    fn memory(&self) -> draw::LightMemory {
        let mut own = draw::LightMemory {
            sources: self.grid.source_bytes(),
            grids: self.grid.grid_bytes(),
            probes: self.probes.as_ref().map_or(0, w::Buffer::size),
            scratch: image_bytes(&self.scratch),
            shadows: image_bytes(&self.sun_image),
            unused: 0,
        };
        // The grid and scene data stay in use as long as any effect is on.
        if !self.needs.any() {
            own.unused += own.sources + own.grids;
        }
        if !self.needs.sky {
            own.unused += own.probes + own.scratch;
        }
        if self.needs.sun.is_none() {
            own.unused += own.shadows;
        }
        own
    }

    /// Frees samples and images for disabled effects. The camera keeps its shared grid.
    fn release_unused(&mut self) {
        if !self.needs.sky {
            self.probes = None;
            self.scratch = None;
        }
        if self.needs.sun.is_none() {
            self.sun_image = None;
        }
    }

    fn sample(
        &mut self,
        d: &w::Device,
        enc: &mut w::CommandEncoder,
        u: &w::Buffer,
        low: IVec3,
    ) -> bool {
        let Some(probes) = &self.probes else {
            return false;
        };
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
            entries: &[a, b, whole(&(2, u)), whole(&(3, probes))],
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
        &self,
        d: &w::Device,
        enc: &mut w::CommandEncoder,
        u: &w::Buffer,
        viewport: UVec4,
        gb: &w::TextureView,
        depth: &w::TextureView,
    ) {
        let (Some(tmp), Some(probes)) = (&self.scratch, &self.probes) else {
            return;
        };
        let g = d.create_bind_group(&w::BindGroupDescriptor {
            label: LABEL,
            layout: &self.shade.get_bind_group_layout(0),
            entries: &[
                whole(&(2, u)),
                whole(&(3, probes)),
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
    let Some(state) = views.states.get_mut(&id).filter(|s| s.needs.any()) else {
        return;
    };
    let d = device.wgpu_device();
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
    if state.needs.sky {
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
    #[ignore = "requires a GPU"]
    fn switching_effects_reuses_their_resources() {
        let instance =
            w::Instance::new(w::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = block_on(w::util::initialize_adapter_from_env_or_default(
            &instance, None,
        ))
        .unwrap();
        let (d, _) = block_on(adapter.request_device(&default())).unwrap();
        let id = RetainedViewEntity::new(Entity::PLACEHOLDER.into(), None, 0);
        let lighting = LodLighting::new(default());
        let size = UVec2::new(64, 32);
        let needs = |sky, sun: bool| Needs {
            sky,
            points: false,
            sun: sun.then_some(size),
            corner: size,
            size,
        };
        let mut views = Views::default();
        let held = |views: &Views| {
            let state = &views.states[&id];
            let grid = state.grid.bindings().map(|own| own.resource);
            let w::BindingResource::Buffer(grid) = &grid[1] else {
                panic!("the density is a buffer");
            };
            (
                grid.buffer.clone(),
                state.probes.clone(),
                state.scratch.clone(),
                state.sun_image.clone(),
            )
        };

        // A camera starts with no lighting data until its first effect turns on.
        views.fit(&d, id, &lighting, needs(false, false)).unwrap();
        assert!(views.states.is_empty());

        views.fit(&d, id, &lighting, needs(true, true)).unwrap();
        let first = held(&views);
        let all = views.memory();
        assert_eq!(all.unused, 0);
        for (sky, sun) in [(true, false), (false, false), (false, true), (true, true)] {
            views.fit(&d, id, &lighting, needs(sky, sun)).unwrap();
            assert!(held(&views) == first);
            assert_eq!(views.memory().total(), all.total());
        }

        // Sun shadows still need the grid and shadow image after sky occlusion turns off.
        views.fit(&d, id, &lighting, needs(false, true)).unwrap();
        let needed = views.memory().needed();
        views.release_unused();
        assert_eq!((views.memory().total(), views.memory().unused), (needed, 0));
        let now = held(&views);
        assert!(now.0 == first.0 && now.3 == first.3);
        assert!(now.1.is_none() && now.2.is_none());

        // Once both effects are off, the camera can release the grid too.
        views.fit(&d, id, &lighting, needs(false, false)).unwrap();
        views.release_unused();
        assert_eq!(views.memory(), default());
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
