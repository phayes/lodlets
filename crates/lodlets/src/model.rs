//! A model in memory, independent of where it came from.
use crate::voxels::bake::{Mesh, Wrap};
use glam::{BVec3, Mat4, Vec3, Vec4};
use indexmap::IndexMap;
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
        let name = self.name.as_deref().unwrap_or("without a name");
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

impl ModelScene {
    /// Shows the model's dimensions and the object, mesh and material names you can
    /// use in a recipe to apply settings to specific parts of the model.
    ///
    /// The summary groups numbered objects and meshes with the same material and
    /// part assignment. For example, `Leaf.001` and `Leaf.002` may appear as `Leaf.*`.
    /// In a recipe, `*` matches any ending, including letters.
    ///
    /// # Panics
    ///
    /// Panics if a placement refers to a missing surface or that surface refers to
    /// a missing material.
    pub fn describe(&self) -> String {
        let mut groups = IndexMap::<_, Group>::new();
        let (mut low, mut high) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        for placement in &self.placements {
            let surface = &self.surfaces[placement.surface];
            let material = &self.materials[surface.material];
            let explicit = placement.node_part.as_ref().or(surface.part_name.as_ref());
            let explicit = explicit.or(surface.mesh_part.as_ref());
            let explicit = explicit.or(material.part_name.as_ref());

            // After rotation, any corner of the box could set its outer limits
            // along an axis, so measure all eight in scene coordinates.
            let (mut from, mut to) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
            for corner in 0..8 {
                let upper = BVec3::new(corner & 1 != 0, corner & 2 != 0, corner & 4 != 0);
                let point = Vec3::select(upper, surface.bounds.1, surface.bounds.0);
                let point = placement.transform.transform_point3(point);
                (from, to) = (from.min(point), to.max(point));
            }
            (low, high) = (low.min(from), high.max(to));

            let object = placement.node_name.as_deref();
            let mesh = surface.name.as_deref();
            let key = (stem(object), stem(mesh), surface.material, explicit);
            let group = groups.entry(key).or_insert_with(|| Group {
                object: Names::new(object),
                mesh: Names::new(mesh),
                placements: 0,
                triangles: 0,
                largest: 0.,
            });
            group.object.add(object);
            group.mesh.add(mesh);
            group.placements += 1;
            group.triangles += u64::from(surface.triangles);
            group.largest = group.largest.max((to - from).max_element());
        }
        if groups.is_empty() {
            return "  no triangles\n".into();
        }

        let size = high - low;
        let mut text = format!("  size: {:.3} x {:.3} x {:.3}\n", size.x, size.y, size.z);
        for ((_, _, material, explicit), group) in groups {
            let material = &self.materials[material];
            let sides = if material.double_sided { "two" } else { "one" };
            let holes = material.cutoff.map_or("", |_| ", with cutouts");
            let explicit = explicit.map_or(String::new(), |p| format!("  bake_part \"{p}\""));
            text += &format!(
                "  object {}  mesh {}  material {} ({sides}-sided{holes}){explicit}  \
                 {} placements up to {:.3} wide  {} triangles\n",
                group.object,
                group.mesh,
                Names::new(material.name.as_deref()),
                group.placements,
                group.largest,
                group.triangles,
            );
        }
        text
    }
}

/// Names, counts and size for one row of the model summary.
struct Group<'a> {
    object: Names<'a>,
    mesh: Names<'a>,
    placements: usize,
    triangles: u64,
    /// Greatest width, height or depth of any single copy in the group.
    largest: f32,
}

/// Tracks whether to show the original name or a pattern for numbered copies.
struct Names<'a> {
    first: Option<&'a str>,
    several: bool,
}

impl<'a> Names<'a> {
    fn new(first: Option<&'a str>) -> Self {
        Self {
            first,
            several: false,
        }
    }

    fn add(&mut self, name: Option<&str>) {
        self.several |= name != self.first;
    }
}

impl std::fmt::Display for Names<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.first {
            None => f.write_str("without a name"),
            Some(_) if self.several => {
                let stem = glob::Pattern::escape(stem(self.first).unwrap());
                write!(f, "\"{stem}*\"")
            }
            Some(name) => write!(f, "\"{name}\""),
        }
    }
}

/// Drops trailing digits for grouping, so `Leaf.001` and `Leaf.002` both yield `Leaf.`.
fn stem(name: Option<&str>) -> Option<&str> {
    name.map(|name| name.trim_end_matches(|c: char| c.is_ascii_digit()))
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

/// Describes part of a file for messages, such as `object "Pine" (3)`.
pub fn label(kind: &str, index: usize, name: Option<&str>) -> String {
    match name {
        Some(name) => format!("{kind} \"{name}\" ({index})"),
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

#[test]
fn descriptions_list_names_and_size() {
    let surface = |name: &str, material| Surface {
        name: Some(name.into()),
        part_name: None,
        mesh_part: None,
        material,
        vertex_colors: false,
        triangles: 2,
        bounds: (Vec3::ZERO, Vec3::new(1., 2., 0.)),
    };
    let placement = |surface, x, name: Option<&str>| Placement {
        surface,
        transform: Mat4::from_translation(Vec3::X * x),
        color: None,
        node: 0,
        node_name: name.map(str::to_owned),
        node_part: None,
    };
    let leaves = Material {
        name: Some("Green".into()),
        part_name: Some("Crown".into()),
        double_sided: true,
        cutoff: Some(0.5),
        ..Default::default()
    };
    let scene = ModelScene {
        materials: vec![leaves, Material::default()],
        surfaces: vec![surface("Leaf", 0), surface("Trunk", 1)],
        placements: vec![
            placement(0, 0., Some("Leaf.001")),
            placement(1, 1., None),
            placement(0, 4., Some("Leaf.002")),
        ],
    };
    assert_eq!(
        scene.describe(),
        "  size: 5.000 x 2.000 x 0.000
  object \"Leaf.*\"  mesh \"Leaf\"  material \"Green\" (two-sided, with cutouts)  \
         bake_part \"Crown\"  2 placements up to 2.000 wide  4 triangles
  object without a name  mesh \"Trunk\"  material without a name (one-sided)  \
         1 placements up to 2.000 wide  2 triangles\n"
    );
    assert_eq!(ModelScene::default().describe(), "  no triangles\n");
}
