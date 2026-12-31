//! Add direct light to a deferred HDR target before the forward opaque pass.
use super::*;
use bevy::{core_pipeline::core_3d::main_opaque_pass_3d, render::view::ViewTarget};

/// A diffuse point light for one camera. Power is linear, exposure-adjusted
/// irradiance divided by pi at one metre. Radius is the cutoff in world units.
#[derive(Clone, Copy, Debug)]
pub struct LodPointLight {
    pub position: Vec3,
    pub power: Vec3,
    pub radius: f32,
}

pub(super) fn install(app: &mut SubApp) {
    app.add_systems(
        Core3d,
        illuminate
            .in_set(Core3dSystems::MainPass)
            .after(deferred_lighting)
            .before(main_opaque_pass_3d),
    );
}

pub(super) struct Pass {
    lamps: w::RenderPipeline,
    timer: draw::FrameBudget,
    reduced: bool,
}

fn source() -> String {
    [
        LIGHT_GRID,
        FRAME,
        SCREEN,
        include_str!("surface.wgsl"),
        include_str!("direct.wgsl"),
    ]
    .join("\n")
}
pub(super) fn additive() -> w::ColorTargetState {
    w::ColorTargetState {
        format: w::TextureFormat::Rgba16Float,
        blend: Some(w::BlendState {
            color: w::BlendComponent {
                src_factor: w::BlendFactor::One,
                dst_factor: w::BlendFactor::One,
                operation: w::BlendOperation::Add,
            },
            alpha: w::BlendComponent::REPLACE,
        }),
        write_mask: w::ColorWrites::COLOR,
    }
}
impl Pass {
    fn new(d: &w::Device) -> Self {
        let module = shader(d, source());
        Self {
            lamps: pipeline(d, &module, "lamps", additive()),
            timer: default(),
            reduced: false,
        }
    }
}

// Project a conservative sphere bound. A light crossing the eye plane can
// reach the entire screen, including when the viewer is inside its sphere.
fn bounds(m: Mat4, size: UVec2, light: &LodPointLight) -> Option<(UVec2, UVec2)> {
    let p = m * light.position.extend(1.);
    let r = Vec4::from_array(std::array::from_fn(|i| {
        m.row(i).truncate().length() * light.radius
    }));
    if p.w + r.w <= 0. || p.z + r.z < 0. || p.z - r.z > p.w + r.w {
        return None;
    }
    if p.w <= r.w {
        return Some((UVec2::ZERO, size));
    }
    let c = p.xy() * Vec2::new(1., -1.);
    let a = (c - r.xy()) * 0.5;
    let b = (c + r.xy()) * 0.5;
    let low = 0.5 + (a / (p.w - r.w)).min(a / (p.w + r.w));
    let high = 0.5 + (b / (p.w - r.w)).max(b / (p.w + r.w));
    let lo = (low * size.as_vec2()).floor().as_uvec2().min(size);
    let hi = (high * size.as_vec2()).ceil().as_uvec2().min(size);
    lo.cmplt(hi).all().then_some((lo, hi))
}
#[derive(Default)]
struct Tiles {
    points: Vec<[f32; 8]>,
    offsets: Vec<u32>,
    rect: UVec4,
    columns: u32,
}
impl Tiles {
    fn new(viewport: UVec4, clip: Mat4, points: &[LodPointLight]) -> Self {
        let size = viewport.zw();
        let mut out = Self::default();
        if points.is_empty() {
            return out;
        }
        let dims = (size + 31) / 32;
        out.columns = dims.x;
        let mut tiles = vec![vec![]; dims.element_product() as usize];
        let mut low = size;
        let mut high = UVec2::ZERO;
        for point in points {
            if out.points.len() == 256 {
                break;
            }
            let r = point.radius;
            if !r.is_finite()
                || r <= 0.
                || !point.position.is_finite()
                || !point.power.is_finite()
                || point.power.max_element() <= 0.
            {
                continue;
            }
            let Some((a, b)) = bounds(clip, size, point) else {
                continue;
            };
            let id = out.points.len() as u32;
            let [x, y, z] = point.position.to_array();
            let [red, g, blue] = point.power.max(Vec3::ZERO).to_array();
            out.points.push([x, y, z, r, red, g, blue, 0.]);
            low = low.min(a);
            high = high.max(b);
            for y in a.y / 32..b.y.div_ceil(32) {
                for x in a.x / 32..b.x.div_ceil(32) {
                    tiles[(x + dims.x * y) as usize].push(id);
                }
            }
        }
        if !out.points.is_empty() {
            let origin = viewport.xy() + low;
            out.rect = UVec4::new(origin.x, origin.y, high.x - low.x, high.y - low.y);
            let n = tiles.len();
            out.offsets.resize(n + 1, 0);
            for (i, t) in tiles.iter().enumerate() {
                out.offsets[i] = out.offsets.len() as u32;
                out.offsets.extend_from_slice(t);
            }
            out.offsets[n] = out.offsets.len() as u32;
        }
        out
    }
}
fn upload(d: &w::Device, data: &[u8], usage: U) -> w::Buffer {
    d.create_buffer_init(&w::util::BufferInitDescriptor {
        label: Some("LODlets direct light"),
        contents: data,
        usage,
    })
}
fn illuminate(
    camera: ViewQuery<(Camera, &ViewTarget, Option<&DistanceFog>)>,
    mut views: ResMut<Views>,
    (mut stats, detail): (ResMut<LodLightStats>, Res<LodModelStats>),
    mut models: ResMut<Models>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    mut ctx: RenderContext,
) {
    let ((view, lighting, textures, jitter, resolution, msaa), target, fog) = camera.into_inner();
    let viewport = view.main_pass_viewport(resolution);
    if lighting.points.is_empty()
        || *msaa != Msaa::Off
        || viewport.zw().min_element() == 0
        || target.main_texture_format() != w::TextureFormat::Rgba16Float
    {
        return;
    }
    let (Some(gb), Some(depth)) = (textures.deferred_view(), textures.depth_only_view()) else {
        return;
    };
    let id = view.retained_view_entity;
    let Some(state) = views
        .states
        .get_mut(&id)
        .filter(|s| Arc::ptr_eq(&s.scene, &lighting.scene) && s.edge == lighting.edge)
    else {
        return;
    };
    let d = device.wgpu_device();
    let pass = state.direct.get_or_insert_with(|| Pass::new(d));
    let world = world_from_clip(view, viewport, jitter);
    let tiles = Tiles::new(viewport, world.inverse(), &lighting.points);
    if std::mem::size_of_val(tiles.offsets.as_slice()) as u64
        > lodlets_wgpu::buffer::binding_limit(d)
    {
        return;
    }
    stats.point_ready = true;
    if tiles.points.is_empty() {
        return;
    }
    stats.point_pixels = u64::from(tiles.rect.z) * u64::from(tiles.rect.w);
    let timed = models.timed_views.contains(&id);
    pass.reduced = reduced(timed, detail.timing.step, 16, pass.reduced);
    let rays = lighting.point_rays.min(if pass.reduced { 1 } else { 2 });
    stats.point_rays = rays;
    let mut data = [0u32; 24];
    data[..16].copy_from_slice(bytemuck::cast_slice(&world.to_cols_array()));
    data[16..20].copy_from_slice(&viewport.to_array());
    let u = upload(d, bytemuck::cast_slice(&data), U::UNIFORM);
    let mut settings = [0u32; 12];
    settings[..3].copy_from_slice(
        &view
            .world_from_view
            .translation()
            .to_array()
            .map(f32::to_bits),
    );
    settings[3] = rays;
    settings[7] = tiles.columns;
    if let Some(fog) = fog {
        let (mode, params) = match &fog.falloff {
            FogFalloff::Linear { start, end } => (1, Vec3::new(*start, *end, 0.)),
            FogFalloff::Exponential { density } => (2, Vec3::splat(*density)),
            FogFalloff::ExponentialSquared { density } => (3, Vec3::splat(*density)),
            FogFalloff::Atmospheric { extinction, .. } => (2, *extinction),
        };
        settings[4..7].copy_from_slice(&params.to_array().map(f32::to_bits));
        settings[8] = LinearRgba::from(fog.color).alpha.to_bits();
        settings[9] = mode;
    }
    let s = upload(d, bytemuck::cast_slice(&settings), U::UNIFORM);
    let color = target.main_texture_view();
    let enc = ctx.command_encoder();
    stats.direct_ms = pass
        .timer
        .begin_frame(d, &queue, lighting.measure.then_some(2.), 1.)
        .measured_ms;
    if timed {
        models.budget.begin_hdr(d, enc, color);
    }
    pass.timer.begin_hdr(d, enc, color);
    let pts = upload(d, bytemuck::cast_slice(&tiles.points), U::STORAGE);
    let offsets = upload(d, bytemuck::cast_slice(&tiles.offsets), U::STORAGE);
    let [a, b] = state.grid.bindings();
    let g = d.create_bind_group(&w::BindGroupDescriptor {
        label: Some("LODlets lamp tiles"),
        layout: &pass.lamps.get_bind_group_layout(0),
        entries: &[
            a,
            b,
            whole(&(2, &u)),
            texture(4, gb),
            texture(5, depth),
            whole(&(6, &s)),
            whole(&(7, &pts)),
            whole(&(8, &offsets)),
        ],
    });
    draw(enc, tiles.rect, color, &pass.lamps, &g);
    pass.timer.end_hdr(d, enc, color);
    if timed {
        models.budget.end_hdr(d, enc, color);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn direct_shader() {
        let src = source();
        let m = naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&m)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    }
    #[test]
    fn tiles_cover_cropped_view_with_offsets() {
        let view = UVec4::new(50, 30, 99, 65);
        let light = LodPointLight {
            position: Vec3::new(0., 0., 0.5),
            radius: 0.125,
            power: Vec3::ONE,
        };
        let outside = LodPointLight {
            position: Vec3::splat(5.),
            ..light
        };
        let bins = Tiles::new(view, Mat4::IDENTITY, &[light, outside, light]);
        assert_eq!(bins.points.len(), 2);
        assert_eq!(bins.columns, 4);
        assert_eq!(bins.rect, UVec4::new(93, 58, 13, 9));
        for tile in [1, 5] {
            let a = bins.offsets[tile];
            let b = bins.offsets[tile + 1];
            assert_eq!(&bins.offsets[a as usize..b as usize], &[0, 1]);
        }
        let mut many = vec![outside; 300];
        many.extend([light; 257]);
        let bins = Tiles::new(view, Mat4::IDENTITY, &many);
        assert_eq!(bins.points.len(), 256);
        assert_eq!(bins.offsets[2] - bins.offsets[1], 256);
    }
}
