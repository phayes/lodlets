//! Gives every model a Bevy material for each of its surfaces, and lets apps replace them.
use super::{LodModel, LodModelAsset};
use bevy::{
    asset::{UntypedHandle, uuid_handle},
    material::OpaqueRendererMethod,
    prelude::*,
    render::RenderApp,
};
use lodlets::Material as Surface;
use std::{
    any::TypeId,
    collections::{BTreeMap, HashMap, HashSet},
    hash::{Hash, Hasher},
    marker::PhantomData,
    sync::Arc,
};
use wgpu as w;

mod looks;
pub(super) use looks::{Looks, Status, install_render};

type Id = AssetId<LodModelAsset>;

const VERTEX: Handle<Shader> = uuid_handle!("6f0b1c52-6a53-4c0e-9d0f-0c6a3a5d7e11");
const FADE: Handle<Shader> = uuid_handle!("a3f5e2d8-7f0c-4b8e-8f3a-51c2d9b0e422");
const TRANSMISSION: Handle<Shader> = uuid_handle!("b2fcffd3-ab40-412b-a97e-759dc518e9c3");
const FADING: Handle<Shader> = uuid_handle!("d81c7b96-2e4d-4f6a-b7c1-93e08a6f2b33");
const COPY: Handle<Shader> = uuid_handle!("4e9d2f60-8c1b-4d57-9a36-e5b07f31c2d4");
/// WGSL definition of `LodSurface`, the input to `recolor`.
pub(crate) const SURFACE: &str = include_str!("materials/surface.wgsl");
/// Shader handle for the app's `recolor` function or the default that preserves the input colour.
const RECOLOR: Handle<Shader> = uuid_handle!("7ab83c15-d06e-4f92-8e4b-20c9f7d6a1e5");

/// Draws parts of a [`LodModel`] with an app's own materials. Add it to the model's entity.
///
/// A [`LodModel`] normally draws each surface with a [`StandardMaterial`] made from the
/// file. Give a material's name to draw that surface with something else, such as a
/// [`StandardMaterial`] with other settings, an `ExtendedMaterial` or a material of your own.
/// Triangles use the new material. Voxels and far meshes keep their baked colours, unless you
/// change those with a [`LodColorPlugin`](crate::LodColorPlugin).
///
/// ```
/// use bevy::prelude::*;
/// use bevy_lodlets::{LodModel, LodModelAsset, LodModelMaterials};
///
/// fn plant(
///     mut commands: Commands,
///     mut materials: ResMut<Assets<StandardMaterial>>,
///     server: Res<AssetServer>,
/// ) {
///     let bark = materials.add(Color::srgb(0.4, 0.3, 0.2));
///     commands.spawn((
///         LodModel::new(server.load("oak.lodlets")),
///         LodModelMaterials::default().with("Bark", bark),
///     ));
/// }
/// # bevy::ecs::system::assert_is_system(plant);
/// ```
///
/// Copies of a model are drawn together, which is faster, if their replacements are the same.
///
/// # Requirements
///
/// A model whose material breaks one of these rules isn't drawn, and the log names the material:
///
/// - Use deferred rendering, with an opaque or masked alpha mode. For a material that leaves
///   the choice to the app, insert `DefaultOpaqueRendererMethod::deferred()`.
/// - Leave the vertex shader alone. To move triangles, use
///   [`LodMovement`](crate::LodMovement) instead. Fragment shaders can read the position, normal, tangent
///   and the first set of texture coordinates. A second set is unavailable.
///   [`StandardMaterial`] applies vertex colours and placement tints automatically.
///   If either is present, deferred shaders get `VERTEX_COLORS` and can read the combined
///   multiplier from `VertexOutput.color`. Channels can exceed 1. Shadow shaders receive
///   no colour.
/// - For textures or a normal map on a surface that had none, list the material under
///   `keep_uvs` in the model's bake settings. This is only checked for a [`StandardMaterial`].
///   With any other material the model is drawn anyway, and the log only mentions that the
///   surface has no texture coordinates.
/// - For a part that turns into voxels, a material with shaders of its own must share its
///   pixels with them. See [`FadingMaterialPlugin`].
///
/// Stored shadows don't notice a shader that changes its holes over time. Turn them off with
/// [`ShadowCache::Off`](crate::ShadowCache::Off) if you use one.
#[derive(Component, Clone, Debug, Default)]
pub struct LodModelMaterials(Arc<BTreeMap<String, UntypedHandle>>);

impl LodModelMaterials {
    /// Uses `material` wherever the model has a material with this name. Names match
    /// exactly, including capitals.
    pub fn with<M: Material>(mut self, name: impl Into<String>, material: Handle<M>) -> Self {
        self.insert(name, material);
        self
    }

    /// Like [`Self::with`], for a component that already exists.
    pub fn insert<M: Material>(&mut self, name: impl Into<String>, material: Handle<M>) {
        Arc::make_mut(&mut self.0).insert(name.into(), material.untyped());
    }

    /// Returns to the model's own material.
    pub fn remove(&mut self, name: &str) {
        Arc::make_mut(&mut self.0).remove(name);
    }
}

/// Lets parts of a [`LodModel`] that turn into voxels use the material `M`.
///
/// Triangles fade into voxels pixel by pixel. While that happens, a material must leave out
/// the pixels that voxels draw. [`StandardMaterial`] and extensions that keep its shaders do
/// this without your help. In any other material, call this function first in the deferred and
/// the prepass fragment shader, then add this plugin once:
///
/// ```wesl
/// import bevy_lodlets::fade::fade;
///
/// @fragment
/// fn fragment(in: VertexOutput) -> FragmentOutput {
///     fade(in);
///     // ...
/// }
/// ```
///
/// Nothing can check that the call is really there. Without it, both the triangles and the
/// voxels appear during the change.
///
/// Parts that stay triangles don't need this plugin. They also fade when they become tiny,
/// and vanish at once instead if their material can't.
pub struct FadingMaterialPlugin<M>(PhantomData<fn() -> M>);

impl<M> Default for FadingMaterialPlugin<M> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<M: Material> Plugin for FadingMaterialPlugin<M> {
    fn build(&self, app: &mut App) {
        let mut fading = app.world_mut().get_resource_or_init::<FadingMaterials>();
        fading.0.insert(TypeId::of::<M>());
    }
}

/// Material types whose shaders call `bevy_lodlets::fade::fade`.
#[derive(Resource, Clone, Default)]
pub(super) struct FadingMaterials(HashSet<TypeId>);

/// The materials that a model starts with.
pub(super) struct Own {
    id: Id,
    asset: LodModelAsset,
    transmitting: bool,
    /// In the order of the model's materials. Materials that no meshlets use are missing.
    materials: Vec<Option<UntypedHandle>>,
    pictures: Vec<Picture>,
    /// The render world has supplied new views for the next preparation.
    rebind: std::sync::atomic::AtomicBool,
}

/// A model texture that a Bevy material refers to. No [`Image`] asset exists for it.
struct Picture {
    handle: Handle<Image>,
    texture: usize,
    sampler: Sampling,
}

/// The parts of a material that select a sampler: wrapping and smoothing.
type Sampling = ([lodlets_wgpu::bake::Wrap; 2], bool);

/// A model's materials after replacements. Models with equal sets can be drawn together.
#[derive(Clone)]
pub(super) struct MaterialSet {
    own: Arc<Own>,
    /// Replacements by material index, in increasing order.
    swaps: Arc<[(usize, UntypedHandle)]>,
    /// The vertex shader of a [`LodMovement`](super::LodMovement), if the model has one.
    movement: Option<Handle<Shader>>,
}

impl MaterialSet {
    pub fn moved_by(self, movement: Option<Handle<Shader>>) -> Self {
        Self { movement, ..self }
    }

    pub fn id(&self) -> Id {
        self.own.id
    }

    pub fn asset(&self) -> &LodModelAsset {
        &self.own.asset
    }

    fn surfaces(&self) -> &[Surface] {
        &self.asset().layout().scene.materials
    }

    /// The material to draw a surface with. `None` if only voxels use it.
    fn handle(&self, material: usize) -> Option<&UntypedHandle> {
        let swap = self.swaps.iter().find(|(i, _)| *i == material);
        swap.map(|(_, handle)| handle)
            .or(self.own.materials[material].as_ref())
    }
}

impl PartialEq for MaterialSet {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.own, &other.own)
            && self.swaps == other.swaps
            && self.movement == other.movement
    }
}

impl Eq for MaterialSet {}

impl Hash for MaterialSet {
    fn hash<H: Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.own).hash(state);
        self.swaps.hash(state);
        self.movement.hash(state);
    }
}

/// The materials of each loaded model.
#[derive(Resource, Clone, Default)]
pub(super) struct Made(HashMap<Id, Arc<Own>>);

/// Remembers which materials each [`LodModelMaterials`] selects.
#[derive(Default)]
pub(super) struct Choices(HashMap<[usize; 2], Choice>);

struct Choice {
    names: Arc<BTreeMap<String, UntypedHandle>>,
    set: MaterialSet,
}

impl Choices {
    /// Forgets the choices that no entity can ask for again.
    pub fn trim(&mut self, made: &Made) {
        self.0.retain(|_, choice| {
            let own = made.0.get(&choice.set.id());
            let current = own.is_some_and(|own| Arc::ptr_eq(own, &choice.set.own));
            current && Arc::strong_count(&choice.names) > 1
        });
    }

    /// Returns `None` until the model has its own materials.
    pub fn choose(
        &mut self,
        made: &Made,
        id: Id,
        names: Option<&LodModelMaterials>,
    ) -> Option<MaterialSet> {
        let own = made.0.get(&id)?;
        let Some(names) = names.filter(|names| !names.0.is_empty()) else {
            return Some(MaterialSet {
                own: own.clone(),
                swaps: default(),
                movement: None,
            });
        };
        // Each entry keeps both addresses alive, so they can't belong to something new.
        let key = [Arc::as_ptr(own).addr(), Arc::as_ptr(&names.0).addr()];
        let choice = self.0.entry(key).or_insert_with(|| Choice {
            names: names.0.clone(),
            set: MaterialSet::new(own, &names.0),
        });
        debug_assert!(Arc::ptr_eq(&choice.names, &names.0));
        Some(choice.set.clone())
    }
}

impl MaterialSet {
    fn new(own: &Arc<Own>, names: &BTreeMap<String, UntypedHandle>) -> Self {
        let surfaces = &own.asset.layout().scene.materials;
        for name in names.keys() {
            if surfaces.iter().all(|s| s.name.as_ref() != Some(name)) {
                tracing::warn!("a LODlets model has no material named \"{name}\" to replace");
            }
        }
        let swaps = surfaces.iter().enumerate().filter_map(|(i, surface)| {
            let handle = names.get(surface.name.as_ref()?)?;
            own.materials[i].as_ref()?;
            let known = handle.type_id() == TypeId::of::<StandardMaterial>();
            if !known && !surface.has_uvs() {
                let name = title(surfaces, i);
                tracing::info!(
                    "the new {name} of a LODlets model gets no texture coordinates, because the \
                     model was baked without them. If it needs them, list it under keep_uvs in \
                     the bake settings"
                );
            }
            Some((i, handle.clone()))
        });
        Self {
            own: own.clone(),
            swaps: swaps.collect(),
            movement: None,
        }
    }

    pub fn transmitting(&self, materials: &Assets<StandardMaterial>) -> bool {
        self.own.transmitting
            || self.swaps.iter().any(|(_, handle)| {
                handle
                    .id()
                    .try_typed::<StandardMaterial>()
                    .ok()
                    .and_then(|id| materials.get(id))
                    .is_some_and(|m| m.diffuse_transmission > 0. && !m.unlit)
            })
    }

    /// Explains why a replacement can't work with what the model keeps of its meshes.
    pub fn lacks(&self, materials: &Assets<StandardMaterial>) -> Option<String> {
        self.swaps.iter().find_map(|(i, handle)| {
            let id = handle.id().try_typed::<StandardMaterial>().ok()?;
            let material = materials.get(id)?;
            let surface = &self.surfaces()[*i];
            let bumps = [
                &material.normal_map_texture,
                &material.depth_map,
                &material.clearcoat_normal_texture,
            ];
            let flat = [
                &material.base_color_texture,
                &material.emissive_texture,
                &material.metallic_roughness_texture,
                &material.occlusion_texture,
                &material.clearcoat_texture,
                &material.clearcoat_roughness_texture,
            ];
            let missing = if bumps.iter().any(|t| t.is_some()) && !surface.has_tangents() {
                "tangents, which its normal map needs"
            } else if flat.iter().any(|t| t.is_some()) && !surface.has_uvs() {
                "texture coordinates, which its textures need"
            } else {
                return None;
            };
            let name = title(self.surfaces(), *i);
            Some(format!(
                "{name} was baked without {missing}. List it under keep_uvs in the bake settings"
            ))
        })
    }
}

/// Names a material for messages.
fn title(surfaces: &[Surface], material: usize) -> String {
    match &surfaces[material].name {
        Some(name) => format!("material \"{name}\""),
        None => format!("material {material}"),
    }
}

/// Adds nothing but settings in apps without a renderer.
pub(super) fn install(app: &mut App) {
    app.init_resource::<FadingMaterials>()
        .init_resource::<Made>();
    if app.get_sub_app(RenderApp).is_none() {
        return;
    }
    let fade = format!(
        "{}\n{}",
        include_str!("materials/fade.wesl"),
        lodlets_wesl::HANDOFF
    );
    let fading = include_str!("materials/fading.wesl");
    let shaders = [
        (
            VERTEX,
            Shader::from_wgsl(crate::shaders::MATERIALS, "bevy_lodlets/materials.wgsl"),
        ),
        (
            FADE,
            Shader::from_wesl(fade, "embedded://bevy_lodlets/fade.wesl"),
        ),
        (
            TRANSMISSION,
            Shader::from_wesl(
                include_str!("../../shaders/transmission.wesl"),
                "embedded://bevy_lodlets/transmission.wesl",
            ),
        ),
        (
            FADING,
            Shader::from_wesl(fading, "embedded://bevy_lodlets/fading.wesl"),
        ),
        (
            COPY,
            Shader::from_wesl(
                include_str!("materials/copy.wesl"),
                "embedded://bevy_lodlets/copy.wesl",
            ),
        ),
        (
            RECOLOR,
            recolor(format!(
                "{SURFACE}\n{}",
                include_str!("materials/recolor.wesl")
            )),
        ),
    ];
    let mut assets = app.world_mut().resource_mut::<Assets<Shader>>();
    for (handle, shader) in shaders {
        assets.insert(handle.id(), shader).unwrap();
    }
    app.add_systems(PostUpdate, make);
}

fn recolor(source: impl Into<String>) -> Shader {
    Shader::from_wesl(source.into(), "embedded://bevy_lodlets/recolor.wesl")
}

/// Installs the WESL definition of `recolor` for Bevy materials. Call before any model loads.
pub(super) fn set_recolor(app: &mut App, source: String) {
    let mut shaders = app.world_mut().resource_mut::<Assets<Shader>>();
    shaders.insert(RECOLOR.id(), recolor(source)).unwrap();
}

/// Creates Bevy materials for newly loaded models and drops those of removed models.
fn make(
    mut made: ResMut<Made>,
    models: Query<&LodModel>,
    assets: Res<Assets<LodModelAsset>>,
    images: Res<Assets<Image>>,
    materials: Option<ResMut<Assets<StandardMaterial>>>,
) {
    let current = |id: &Id, own: &Own| {
        let new = assets.get(*id);
        new.is_some_and(|new| new.is(&own.asset))
    };
    if made.0.iter().any(|(id, own)| !current(id, own)) {
        made.0.retain(|id, own| current(id, own));
    }
    let Some(mut materials) = materials else {
        return;
    };
    for own in made.0.values() {
        if own.rebind.swap(false, std::sync::atomic::Ordering::AcqRel) {
            for handle in own.materials.iter().flatten() {
                // A mutable borrow queues Bevy's ordinary material modification event.
                if let Some(material) = materials.get_mut(handle.id().typed::<StandardMaterial>()) {
                    let _ = material.into_inner();
                }
            }
        }
    }
    for model in &models {
        let id = model.asset.id();
        let Some(asset) = assets.get(id).filter(|_| !made.0.contains_key(&id)) else {
            continue;
        };
        let own = Own::new(id, asset, &images, &mut materials);
        made.0.insert(id, Arc::new(own));
    }
}

impl Own {
    fn new(
        id: Id,
        asset: &LodModelAsset,
        images: &Assets<Image>,
        materials: &mut Assets<StandardMaterial>,
    ) -> Self {
        let layout = asset.layout();
        let drawn = layout.lods.iter();
        let drawn: HashSet<_> = drawn
            .map(|lod| layout.scene.surfaces[lod.surface].material)
            .collect();
        let mut pictures = vec![];
        let own = layout.scene.materials.iter().enumerate();
        let own = own.map(|(i, surface)| {
            let material = drawn
                .contains(&i)
                .then(|| standard(surface, images, &mut pictures));
            material.map(|material| materials.add(material).untyped())
        });
        Self {
            id,
            asset: asset.clone(),
            transmitting: layout
                .scene
                .materials
                .iter()
                .any(|m| m.diffuse_transmission > 0. && !m.unlit)
                || layout
                    .parts
                    .iter()
                    .flat_map(|p| &p.palette)
                    .any(|m| m.diffuse_transmission > 0. && !m.unlit),
            materials: own.collect(),
            pictures,
            rebind: Default::default(),
        }
    }
}

/// Converts a model's material. Adds the textures it needs to `pictures`.
fn standard(
    surface: &Surface,
    images: &Assets<Image>,
    pictures: &mut Vec<Picture>,
) -> StandardMaterial {
    // Materials that sample a texture in the same way share its handle.
    let sampling = (surface.wrap, surface.smooth);
    surface_material(surface, |texture: usize| {
        let same = |p: &&Picture| p.texture == texture && p.sampler == sampling;
        if let Some(picture) = pictures.iter().find(same) {
            return picture.handle.clone();
        }
        let handle = images.reserve_handle();
        pictures.push(Picture {
            handle: handle.clone(),
            texture,
            sampler: sampling,
        });
        handle
    })
}

/// Converts a LODlets surface for use on a regular Bevy mesh. Resolve texture
/// indices to handles with the sampling settings specified by the surface.
pub fn surface_material(
    surface: &Surface,
    mut picture: impl FnMut(usize) -> Handle<Image>,
) -> StandardMaterial {
    let [r, g, b, a] = surface.color.to_array();
    let [red, green, blue] = surface.emissive.to_array();
    StandardMaterial {
        base_color: Color::linear_rgba(r, g, b, a),
        base_color_texture: surface.color_texture.map(&mut picture),
        normal_map_texture: surface.normal_texture.map(&mut picture),
        normal_map_scale: surface.normal_scale,
        metallic: surface.metallic,
        perceptual_roughness: surface.roughness,
        metallic_roughness_texture: surface.metallic_roughness_texture.map(&mut picture),
        reflectance: surface.reflectance,
        occlusion_texture: surface.occlusion_texture.map(&mut picture),
        emissive: LinearRgba::rgb(red, green, blue),
        emissive_texture: surface.emissive_texture.map(&mut picture),
        unlit: surface.unlit,
        diffuse_transmission: if surface.unlit {
            0.
        } else {
            surface.diffuse_transmission
        },
        // The deferred shader reads the tint through Bevy's existing colour uniform.
        attenuation_color: Color::linear_rgb(
            surface.transmission_color.x,
            surface.transmission_color.y,
            surface.transmission_color.z,
        ),
        clearcoat: surface.clearcoat,
        clearcoat_perceptual_roughness: surface.clearcoat_roughness,
        clearcoat_texture: surface.clearcoat_texture.map(&mut picture),
        clearcoat_roughness_texture: surface.clearcoat_roughness_texture.map(&mut picture),
        double_sided: surface.double_sided,
        cull_mode: (!surface.double_sided).then_some(w::Face::Back),
        alpha_mode: surface.cutoff.map_or(AlphaMode::Opaque, AlphaMode::Mask),
        opaque_render_method: OpaqueRendererMethod::Deferred,
        ..default()
    }
}
