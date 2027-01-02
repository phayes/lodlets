//! One turntable and one render target for both sides of the comparison.
use super::{Studio, document::Document, parts};
use bevy::{
    anti_alias::taa::TemporalAntiAliasing,
    asset::RenderAssetUsages,
    camera::{Hdr, RenderTarget},
    light::{CascadeShadowConfig, Skybox},
    pbr::{ScreenSpaceAmbientOcclusion, ScreenSpaceTransmission, wireframe::WireframeConfig},
    prelude::*,
};
use bevy_egui::{EguiTextureHandle, EguiUserTextures, PrimaryEguiContext, egui};
use bevy_lodlets::{
    CameraQuality, LodModel, LodModelAsset, LodWireframe, ShowRepresentations, lodlets_camera,
};
use lodlets::{HandoffMode, ViewQuality};
use std::collections::HashMap;

pub mod crowd;
mod geometry;
use crowd::{Crowd, Member};

#[derive(PartialEq, Eq, Debug, Default, Clone, Copy)]
pub enum Mode {
    #[default]
    Default,
    Reference,
    Parts,
    Wire,
}

#[derive(Clone, PartialEq)]
pub struct View {
    pub baked: bool,
    pub mode: Mode,
    pub yaw: f32,
    pub pitch: f32,
    pub radius: f32,
    pub target: Vec3,
    pub spin: bool,
    pub aspect: f32,
    pub ground: bool,
    pub shadows: bool,
    pub light: f32,
    pub azimuth: f32,
    pub paper: bool,
    pub handoff: HandoffMode,
    pub quality: ViewQuality,
    pub paint: bool,
    pub detail: f32,
    pub selected: Option<usize>,
    pub isolate: bool,
    pub crowd: Crowd,
}

impl Default for View {
    fn default() -> Self {
        Self {
            baked: false,
            mode: Mode::Default,
            yaw: 0.38,
            pitch: 0.18,
            radius: 8.,
            target: Vec3::ZERO,
            spin: false,
            aspect: 1.,
            ground: true,
            shadows: true,
            light: 1.,
            azimuth: -42.,
            paper: false,
            handoff: HandoffMode::Auto,
            quality: ViewQuality::MAX,
            paint: false,
            detail: 1.,
            selected: None,
            isolate: false,
            crowd: Crowd::default(),
        }
    }
}

/// Bring even small models into a useful range for ambient occlusion and shadows.
pub fn placement(doc: &Document) -> Transform {
    let (lo, hi) = doc.bounds;
    let scale = 4. / (hi - lo).max_element().max(1e-6);
    Transform::from_scale(Vec3::splat(scale)).with_translation(-(hi + lo) * (scale * 0.5))
}

const TAN_HALF_FOV: f32 = 0.41421357;
/// Minimum distance to the camera's far clipping plane, in world units.
const FAR: f32 = 5000.;

impl View {
    pub fn shadows_enabled(&self) -> bool {
        self.mode == Mode::Default && self.shadows
    }

    fn rotation(&self) -> Quat {
        Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(-self.pitch)
    }

    fn camera(&self) -> Transform {
        let rotation = self.rotation();
        Transform::from_translation(self.target + rotation * Vec3::Z * self.radius)
            .with_rotation(rotation)
    }

    /// Horizontal radius reserved for the requested copies, in world units. Returns zero
    /// for the original model or a single baked copy.
    pub fn reach(&self, doc: &Document) -> f32 {
        if self.baked {
            self.crowd.reach(doc)
        } else {
            0.
        }
    }

    /// Move along the ground relative to the camera for `seconds`. Use −1, 0 or 1 for each
    /// direction. Movement speeds up as you zoom out.
    pub fn walk(&mut self, right: f32, forward: f32, seconds: f32) {
        let way = Vec3::new(right, 0., -forward).normalize_or_zero();
        let speed = self.radius.max(2.);
        self.target += Quat::from_rotation_y(self.yaw) * way * (speed * seconds);
    }

    pub fn group(&self, doc: &Document) -> Option<usize> {
        doc.parts.membership.get(self.selected?).copied()
    }

    fn visible(&self, doc: &Document, id: usize) -> bool {
        !self.isolate
            || self
                .group(doc)
                .is_none_or(|g| doc.parts.membership[id] == g)
    }

    /// Frame the model and its copies. Set `selection` to focus on a selected group if available.
    pub fn fit(&mut self, doc: &Document, selection: bool) {
        let group = self.group(doc).filter(|_| selection);
        let (lo, hi) = group
            .and_then(|g| parts::bounds(doc.scene(), |i| doc.parts.membership[i] == g))
            .unwrap_or(doc.bounds);
        let root = placement(doc);
        self.target = root.transform_point((lo + hi) * 0.5);
        let mut ext = (hi - lo) * root.scale * 0.5;
        let reach = self.reach(doc);
        if group.is_none() && reach > 0. {
            // Convert the centre-to-corner distance to half the grid's width.
            ext.x = reach / std::f32::consts::SQRT_2;
            ext.z = ext.x;
            // The largest copies rise above the centre model.
            ext.y *= 1. + 2. * crowd::VARIATION;
        }
        let inverse = self.rotation().inverse();
        let mut distance: f32 = 0.01;
        for x in [-ext.x, ext.x] {
            for y in [-ext.y, ext.y] {
                for z in [-ext.z, ext.z] {
                    let p = inverse * Vec3::new(x, y, z);
                    let half = p.y.abs().max(p.x.abs() / self.aspect.max(0.1));
                    distance = distance.max(p.z + 1.12 * half / TAN_HALF_FOV);
                }
            }
        }
        self.radius = distance;
    }

    /// Only interact inside the image. Scrolling a panel never moves the camera.
    pub fn navigate(&mut self, response: &egui::Response, doc: &Document) -> bool {
        use egui::PointerButton;
        let rect = response.rect;
        let first = self.aspect == 0.;
        self.aspect = rect.aspect_ratio();
        if first {
            self.fit(doc, false);
        }
        let drag = response.drag_delta() / rect.height();
        let shift = response.ctx.input(|i| i.modifiers.shift);
        if response.dragged_by(PointerButton::Primary) && !shift {
            self.spin = false;
            self.yaw -= drag.x * 4.;
            self.pitch = (self.pitch + drag.y * 4.).clamp(-1.55, 1.55);
        } else if response.dragged() {
            let offset = self.rotation() * Vec3::new(-drag.x, drag.y, 0.);
            self.target += offset * (2. * self.radius * TAN_HALF_FOV);
        }
        if response.hovered() {
            let zoom = response
                .ctx
                .input(|i| i.zoom_delta() * (i.smooth_scroll_delta.y * 0.003).exp());
            let most = (6. * self.reach(doc)).max(2000.);
            self.radius = (self.radius / zoom).clamp(0.005, most);
        }
        if response.double_clicked() {
            self.fit(doc, false);
        } else if response.clicked()
            && !self.baked
            && let (Some(at), Some(src)) = (response.interact_pointer_pos(), &doc.source)
        {
            let p = (at - rect.center()) * (2. * TAN_HALF_FOV / rect.height());
            let cam = self.camera();
            let root = placement(doc);
            let eye = (cam.translation - root.translation) / root.scale;
            let dir = cam.rotation * Vec3::new(p.x, -p.y, -1.);
            self.selected = parts::pick(
                &src.model,
                eye,
                dir,
                matches!(self.mode, Mode::Parts | Mode::Wire),
                |i| self.visible(doc, i),
            );
            if self.selected.is_none() {
                self.isolate = false;
            }
            return true;
        }
        false
    }
}

#[derive(Resource)]
pub struct Canvas {
    pub texture: egui::TextureId,
    pub image: Handle<Image>,
    sky: Handle<Image>,
}

#[derive(Component)]
pub struct Floor;

pub fn setup(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut textures: ResMut<EguiUserTextures>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.spawn((
        Camera2d,
        bevy::core_pipeline::tonemapping::Tonemapping::None,
        PrimaryEguiContext,
    ));
    let mut image = Image::new_target_texture(640, 640, wgpu::TextureFormat::Rgba8UnormSrgb, None);
    image.data = None;
    image.copy_on_resize = false;
    let image = images.add(image);
    let texture = textures.add_image(EguiTextureHandle::Weak(image.id()));
    commands.spawn((
        lodlets_camera(),
        Camera {
            order: -1,
            ..default()
        },
        RenderTarget::Image(image.clone().into()),
        Hdr,
        TemporalAntiAliasing::default(),
        ScreenSpaceTransmission::default(),
        Projection::Perspective(PerspectiveProjection {
            near: 0.001,
            far: FAR,
            fov: std::f32::consts::FRAC_PI_4,
            ..default()
        }),
    ));
    commands.spawn((DirectionalLight::default(), crowd::shadows(0., 0.)));
    commands.spawn((
        Floor,
        Mesh3d(meshes.add(Plane3d::default().mesh().size(260., 260.))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.34, 0.40, 0.37),
            perceptual_roughness: 1.,
            ..default()
        })),
        Visibility::Hidden,
    ));
    commands.insert_resource(Canvas {
        image,
        texture,
        sky: images.add(sky()),
    });
    commands.insert_resource(WireframeConfig {
        default_color: Color::srgb(0.055, 0.10, 0.14),
        cull_mode: None,
        ..default()
    });
}

// A soft horizon above a pale floor. Only the elevation varies across the cubemap.
fn sky() -> Image {
    const N: u32 = 64;
    let mut rgba = Vec::new();
    for face in 0..6 {
        for y in 0..N {
            for x in 0..N {
                let uv = |v| (2. * v as f32 + 1.) / N as f32 - 1.;
                let h = match face {
                    2 => 1.,
                    3 => -1.,
                    _ => -uv(y),
                };
                let up = h / Vec3::new(uv(x), uv(y), 1.).length();
                let color = Vec3::new(0.84, 0.91, 0.96)
                    .lerp(Vec3::new(0.07, 0.39, 0.71), up.max(0.).sqrt());
                rgba.extend(color.extend(1.).to_array().map(|v| (255. * v) as u8));
            }
        }
    }
    let mut image = Image::new(
        wgpu::Extent3d {
            width: N,
            height: N,
            depth_or_array_layers: 6,
        },
        wgpu::TextureDimension::D2,
        rgba,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.texture_view_descriptor = Some(bevy::render::render_resource::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::Cube),
        ..default()
    });
    image
}

#[derive(Component)]
pub struct Piece {
    id: usize,
    original: Handle<StandardMaterial>,
    surface: Handle<Mesh>,
    plain: Handle<Mesh>,
}

#[derive(Default)]
pub struct Palette {
    colors: HashMap<[u8; 3], Handle<StandardMaterial>>,
    wire: Handle<StandardMaterial>,
}

type GeometryAssets<'w> = (
    ResMut<'w, Assets<Mesh>>,
    ResMut<'w, Assets<Image>>,
    ResMut<'w, Assets<StandardMaterial>>,
);

/// Keep both sets of GPU resources resident while comparing. A recipe edit only
/// regroups the source. A completed bake only replaces the LODlets asset.
pub fn upload(
    studio: Res<Studio>,
    mut loaded: Local<(u64, u64)>,
    mut commands: Commands,
    (mut meshes, mut images, mut materials): GeometryAssets,
    mut models: ResMut<Assets<LodModelAsset>>,
    previous: Query<Entity, With<Piece>>,
    old: Query<Entity, With<LodModel>>,
) {
    let Some(doc) = studio.doc.as_ref() else {
        return;
    };
    if loaded.0 != studio.opened {
        loaded.0 = studio.opened;
        for entity in &previous {
            commands.entity(entity).despawn();
        }
        if let Some(src) = &doc.source {
            geometry::spawn(
                src,
                placement(doc),
                &mut commands,
                &mut meshes,
                &mut images,
                &mut materials,
            );
        }
    }
    if loaded.1 != studio.bake_id {
        loaded.1 = studio.bake_id;
        for entity in &old {
            commands.entity(entity).despawn();
        }
        if let Some(baked) = &doc.baked {
            let mut model = LodModel::new(models.add(baked.asset.clone()));
            model.seed = Some(0);
            commands.spawn((Member(0), model, placement(doc)));
        }
    }
}

type Pieces<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static Piece,
        &'static mut Mesh3d,
        &'static mut MeshMaterial3d<StandardMaterial>,
        &'static mut Visibility,
    ),
    Without<LodModel>,
>;

#[derive(Clone, Copy, PartialEq)]
pub struct Shown {
    bake: u64,
    groups: u64,
    mode: Mode,
    baked: bool,
    handoff: HandoffMode,
    selected: Option<usize>,
    isolate: bool,
}

pub fn show(
    studio: Res<Studio>,
    mut commands: Commands,
    mut palette: Local<Palette>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut pieces: Pieces,
    mut baked: Query<(&mut LodModel, &mut Visibility), Without<Piece>>,
    mut last: Local<Option<Shown>>,
) {
    use bevy::pbr::wireframe::Wireframe;
    let Some(doc) = studio.doc.as_ref() else {
        return;
    };
    let v = &studio.view;
    let selected = v.group(doc);
    let key = Shown {
        bake: studio.bake_id,
        groups: studio.groups_id,
        mode: v.mode,
        baked: v.baked,
        handoff: v.handoff,
        selected,
        isolate: v.isolate,
    };
    if last.replace(key) == Some(key) {
        return;
    }
    for (mut model, mut vis) in &mut baked {
        *vis = if v.baked {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
        model.mode = v.handoff;
    }
    if palette.wire == Handle::default() {
        palette.wire = materials.add(StandardMaterial {
            base_color: Color::linear_rgb(0.64, 0.76, 0.8),
            cull_mode: None,
            double_sided: true,
            ..default()
        });
    }
    for (entity, part, mut mesh, mut material, mut visibility) in &mut pieces {
        let visible = !v.baked && v.visible(doc, part.id);
        *visibility = if visible {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
        if !visible {
            continue;
        }
        let plain = matches!(v.mode, Mode::Parts | Mode::Wire);
        mesh.0 = if plain { &part.plain } else { &part.surface }.clone();
        if v.mode == Mode::Wire {
            commands.entity(entity).insert(Wireframe);
        } else {
            commands.entity(entity).remove::<Wireframe>();
        }
        material.0 = match v.mode {
            Mode::Default | Mode::Reference => part.original.clone(),
            Mode::Wire => palette.wire.clone(),
            Mode::Parts => {
                let group = doc.parts.membership[part.id];
                let color = if selected.is_some_and(|g| g != group) {
                    [56, 68, 74]
                } else {
                    parts::swatch(group)
                };
                palette
                    .colors
                    .entry(color)
                    .or_insert_with(|| {
                        let [r, g, b] = color;
                        materials.add(StandardMaterial {
                            base_color: Color::srgb_u8(r, g, b),
                            perceptual_roughness: 1.,
                            cull_mode: None,
                            double_sided: true,
                            ..default()
                        })
                    })
                    .clone()
            }
        };
    }
}

type Ground<'w, 's> = Single<
    'w,
    's,
    (&'static mut Transform, &'static mut Visibility),
    (With<Floor>, Without<Camera3d>, Without<DirectionalLight>),
>;

pub fn light(
    (studio, canvas): (Res<Studio>, Res<Canvas>),
    mut commands: Commands,
    mut previous: Local<Option<(u64, View)>>,
    camera: Single<(Entity, &mut Transform, &mut Camera, &mut Projection), With<Camera3d>>,
    sun: Single<
        (
            &mut DirectionalLight,
            &mut Transform,
            &mut CascadeShadowConfig,
        ),
        Without<Camera3d>,
    >,
    floor: Ground,
    mut ambient: ResMut<GlobalAmbientLight>,
) {
    let Some(doc) = studio.doc.as_ref() else {
        return;
    };
    let v = &studio.view;
    if previous
        .as_ref()
        .is_some_and(|(id, last)| *id == studio.opened && last == v)
    {
        return;
    }
    let was = previous.replace((studio.opened, v.clone())).map(|(_, v)| v);
    let (entity, mut eye, mut camera, mut projection) = camera.into_inner();
    *eye = v.camera();
    // Extend the camera range as the camera moves away from the crowd.
    let (distance, reach) = (eye.translation.length(), v.reach(doc));
    if let Projection::Perspective(lens) = &mut *projection {
        lens.far = FAR.max(distance + 2. * reach);
    }
    let natural = v.mode == Mode::Default;
    let (mut light, mut direction, mut shadows) = sun.into_inner();
    let wanted = crowd::shadows(distance, reach);
    if shadows.bounds != wanted.bounds {
        *shadows = wanted;
    }
    light.illuminance = if natural { 12500. } else { 4500. } * v.light;
    light.shadow_maps_enabled = v.shadows_enabled();
    light.color = if natural {
        Color::srgb(1., 0.94, 0.82)
    } else {
        Color::WHITE
    };
    let turn = Quat::from_rotation_y(v.azimuth.to_radians());
    *direction =
        Transform::from_translation(turn * Vec3::new(0., 1.15, 1.)).looking_at(Vec3::ZERO, Vec3::Y);
    ambient.brightness = if natural { 650. } else { 1800. } * v.light;
    ambient.color = if natural {
        Color::srgb(0.76, 0.87, 1.)
    } else {
        Color::WHITE
    };
    let (mut ground, mut vis) = floor.into_inner();
    ground.translation.y = placement(doc).transform_point(doc.bounds.0).y - 0.003;
    ground.scale = Vec3::splat(1. + 4. * reach / 130.);
    *vis = if v.ground && natural {
        Visibility::Visible
    } else {
        Visibility::Hidden
    };
    let plain = if v.paper {
        Color::srgb(0.82, 0.83, 0.83)
    } else {
        Color::srgb(0.16, 0.18, 0.21)
    };
    camera.clear_color = ClearColorConfig::Custom(plain);
    let mut cam = commands.entity(entity);
    if natural {
        // Start the ground fog behind the farthest copy, wherever the camera is.
        let clear = if reach > 0. {
            distance + reach
        } else {
            v.radius
        };
        let start = clear + 2.;
        cam.insert(DistanceFog {
            color: Color::linear_rgb(1.5, 1.8, 2.),
            falloff: FogFalloff::Linear {
                start,
                end: start + 25. + reach,
            },
            ..default()
        });
    }
    if was.as_ref().is_none_or(|last| last.mode != v.mode) {
        if natural {
            cam.insert((
                Skybox {
                    image: Some(canvas.sky.clone()),
                    brightness: 2250.,
                    ..default()
                },
                ScreenSpaceAmbientOcclusion::default(),
            ));
        } else {
            cam.remove::<(Skybox, DistanceFog, ScreenSpaceAmbientOcclusion)>();
        }
        if v.mode == Mode::Wire {
            cam.insert(LodWireframe);
        } else {
            cam.remove::<LodWireframe>();
        }
    }
    if v.paint {
        cam.insert(ShowRepresentations);
    } else {
        cam.remove::<ShowRepresentations>();
    }
    let mut q = v.quality;
    q.triangle_error *= v.detail;
    q.voxel_size *= v.detail;
    q.voxel_switch *= v.detail;
    q.fade_out *= v.detail;
    cam.insert(CameraQuality(q));
}
