//! A model in memory, independent of where it came from.
use crate::voxels::bake::{Mesh, Wrap};
use glam::{Mat4, Vec3, Vec4};
use serde::{Deserialize, Serialize};

/// Decoded pixels, four bytes each, from the top row down.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    /// Red, green, blue and opacity, in that order. For opaque materials set every
    /// opacity byte to 255. Otherwise more opaque pixels contribute more colour
    /// when the texture shrinks.
    pub rgba: Vec<u8>,
    /// Whether the pixels are sRGB colours. False for normal maps and other plain numbers.
    pub srgb: bool,
}

/// Roughness for a matte voxel field without a material palette.
pub const VOXEL_ROUGHNESS: f32 = 0.82;
/// Reflectance for a matte voxel field, on the scale of [`Material::reflectance`].
pub const VOXEL_REFLECTANCE: f32 = 77. / 255.;

/// How a surface looks and where it has holes. Voxels blend colours and choose one
/// material for the finish, including its unlit flag. They use the mean of each
/// roughness, metal, clearcoat and glow map.
///
/// Texture fields are indices into the model's images or GPU texture views. All textures
/// of a material share the mesh's texture coordinates, [`Self::smooth`] and [`Self::wrap`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Material {
    pub name: Option<String>,
    /// The material's own `bake_part`.
    pub part_name: Option<String>,
    /// Linear colour and opacity, multiplied with the colour texture.
    pub color: Vec4,
    /// An sRGB texture.
    pub color_texture: Option<usize>,
    /// A tangent-space normal map in a linear texture.
    pub normal_texture: Option<usize>,
    /// How strongly the normal map tilts the surface.
    pub normal_scale: f32,
    /// From 0 for materials such as wood and stone to 1 for bare metal.
    pub metallic: f32,
    /// From 0 for a mirror to 1 for a completely matte surface.
    pub roughness: f32,
    /// A linear texture. Its green channel multiplies the roughness and its blue channel
    /// multiplies the metallic value.
    pub metallic_roughness_texture: Option<usize>,
    /// How much a surface that isn't metal reflects when seen head-on, from 0 to 1.
    /// 0.5 reflects 4% of the light, which suits most materials.
    pub reflectance: f32,
    /// A linear texture. Its red channel dims indirect light, down to none at 0.
    pub occlusion_texture: Option<usize>,
    /// Linear colour of the light that the surface gives off. Values can exceed 1.
    pub emissive: Vec3,
    /// An sRGB texture, multiplied with [`Self::emissive`].
    pub emissive_texture: Option<usize>,
    /// Strength of the transparent reflective coating, from zero to one.
    pub clearcoat: f32,
    /// Fraction of diffuse light arriving from the back.
    pub diffuse_transmission: f32,
    /// Linear RGB multiplier for transmitted light.
    pub transmission_color: Vec3,
    /// Perceptual roughness of the coating. Bevy deferred lighting caps it at 0.5.
    pub clearcoat_roughness: f32,
    /// Linear red channel multiplies `clearcoat`.
    pub clearcoat_texture: Option<usize>,
    /// Linear green channel multiplies `clearcoat_roughness`.
    pub clearcoat_roughness_texture: Option<usize>,
    /// Show the base colour without lighting.
    pub unlit: bool,
    /// Surfaces less opaque than this are holes. `None` ignores opacity.
    pub cutoff: Option<f32>,
    pub double_sided: bool,
    /// Blend neighbouring pixels instead of showing square ones.
    pub smooth: bool,
    /// How to sample outside the texture's 0 to 1 range, horizontally then vertically.
    pub wrap: [Wrap; 2],
    /// Keep the mesh's texture coordinates and tangents even if this material doesn't need
    /// them. Set this if the app will replace it with a material that does.
    pub keep_uvs: bool,
}

impl Default for Material {
    /// White, opaque and visible from the front only, with a plain matte finish.
    fn default() -> Self {
        Self {
            name: None,
            part_name: None,
            color: Vec4::ONE,
            color_texture: None,
            normal_texture: None,
            normal_scale: 1.,
            metallic: 0.,
            roughness: VOXEL_ROUGHNESS,
            metallic_roughness_texture: None,
            reflectance: VOXEL_REFLECTANCE,
            occlusion_texture: None,
            emissive: Vec3::ZERO,
            emissive_texture: None,
            clearcoat: 0.,
            diffuse_transmission: 0.,
            transmission_color: Vec3::ONE,
            clearcoat_roughness: 0.,
            clearcoat_texture: None,
            clearcoat_roughness_texture: None,
            unlit: false,
            cutoff: None,
            double_sided: false,
            smooth: true,
            wrap: [Wrap::Repeat; 2],
            keep_uvs: false,
        }
    }
}

impl Material {
    /// Every texture the material uses, in no particular order.
    pub fn textures(&self) -> impl Iterator<Item = usize> {
        self.color_textures().chain(self.value_textures())
    }

    /// Textures that hold sRGB colours.
    pub(crate) fn color_textures(&self) -> impl Iterator<Item = usize> + use<> {
        [self.color_texture, self.emissive_texture]
            .into_iter()
            .flatten()
    }

    /// Textures that hold plain numbers instead of colours.
    pub(crate) fn value_textures(&self) -> impl Iterator<Item = usize> + use<> {
        let textures = [
            self.normal_texture,
            self.metallic_roughness_texture,
            self.occlusion_texture,
            self.clearcoat_texture,
            self.clearcoat_roughness_texture,
        ];
        textures.into_iter().flatten()
    }

    /// Whether baked meshlets keep their texture coordinates.
    pub fn has_uvs(&self) -> bool {
        self.keep_uvs || self.textures().next().is_some()
    }

    /// Whether baked meshlets keep their tangents, which normal maps need.
    pub fn has_tangents(&self) -> bool {
        self.keep_uvs || self.normal_texture.is_some()
    }

    /// Returns an error if a number is out of range.
    pub fn check(&self) -> anyhow::Result<()> {
        let name = self.name.as_ref();
        let name = name.map_or("without a name".into(), |name| format!("{name:?}"));
        let color = Vec4::ZERO.cmple(self.color) & self.color.cmple(Vec4::ONE);
        anyhow::ensure!(
            color.all() && self.normal_scale.is_finite(),
            "material {name} has a colour outside 0 to 1 or an invalid normal map strength"
        );
        let fractions = [
            self.metallic,
            self.roughness,
            self.reflectance,
            self.clearcoat,
            self.diffuse_transmission,
            self.transmission_color.x,
            self.transmission_color.y,
            self.transmission_color.z,
            self.clearcoat_roughness,
        ];
        anyhow::ensure!(
            fractions.iter().all(|x| (0. ..=1.).contains(x)),
            "material {name} has a metallic, roughness, clearcoat, transmission or reflectance value outside 0 to 1"
        );
        anyhow::ensure!(
            self.emissive.is_finite() && self.emissive.cmpge(Vec3::ZERO).all(),
            "material {name} has a negative or invalid glow"
        );
        Ok(())
    }
}

/// Describes triangles that share one material. A mesh with several materials
/// becomes several surfaces.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Surface {
    /// The name of the mesh this came from.
    pub name: Option<String>,
    /// `bake_part` on this group of triangles.
    pub part_name: Option<String>,
    /// `bake_part` on the whole mesh.
    pub mesh_part: Option<String>,
    /// Position in [`ModelScene::materials`].
    pub material: usize,
    /// Whether each vertex supplies an RGB multiplier for the material colour.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub vertex_colors: bool,
    pub triangles: u32,
    /// Minimum and maximum triangle coordinates before applying the placement transform.
    pub bounds: (Vec3, Vec3),
}

/// One copy of a surface, placed in the model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Placement {
    /// Position in [`ModelScene::surfaces`].
    pub surface: usize,
    pub transform: Mat4,
    /// Optional linear RGB tint for this copy of the surface. Each channel multiplies
    /// the corresponding material and vertex channels. Use 1 to leave a channel unchanged,
    /// less than 1 to darken it or more than 1 to brighten it. Values must be in the range
    /// 0 to [`MAX_COLOR`](crate::voxels::bake::MAX_COLOR). The final colour is capped at 1 per channel.
    ///
    /// Copies with different tints can share meshlets. Stored tints have a precision
    /// of roughly 1/500 of the brightest channel, so very small values can round to zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<Vec3>,
    /// Index of the node in the source scene.
    pub node: usize,
    pub node_name: Option<String>,
    /// `bake_part` on the scene object.
    pub node_part: Option<String>,
}

/// Materials, surfaces and their placements. Copies can share a [`Surface`].
/// The triangle and image data live separately on the CPU or GPU.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelScene {
    pub materials: Vec<Material>,
    pub surfaces: Vec<Surface>,
    pub placements: Vec<Placement>,
}

/// A model with its triangles and images in ordinary memory.
#[derive(Default)]
pub struct SourceModel {
    pub scene: ModelScene,
    /// Triangles for each surface, in the same order as [`ModelScene::surfaces`].
    pub meshes: Vec<Mesh>,
    /// The textures that materials refer to.
    pub images: Vec<Image>,
    /// Import warnings about features the bake ignores.
    pub warnings: Vec<String>,
}

/// Returns the smallest box around a mesh's triangles.
pub fn bounds(mesh: &Mesh) -> (Vec3, Vec3) {
    mesh.faces.as_flattened().iter().fold(
        (Vec3::INFINITY, Vec3::NEG_INFINITY),
        |(low, high), &i| {
            let p = mesh.vertices[i as usize].position;
            (low.min(p), high.max(p))
        },
    )
}

/// Formats a file entry for messages, such as `object "Pine" (3)`.
/// Pass `None` for an unnamed entry to get `object 3`. Special characters in names are escaped.
pub fn label(kind: &str, index: usize, name: Option<&str>) -> String {
    match name {
        Some(name) => format!("{kind} {name:?} ({index})"),
        None => format!("{kind} {index}"),
    }
}

impl Image {
    /// Sets every pixel's alpha to 255 (fully opaque).
    pub fn make_opaque(&mut self) {
        let opacity = self.rgba.iter_mut().skip(3).step_by(4);
        opacity.for_each(|a| *a = 255);
    }
}
