//! Read and write combined models as `.lodlets` files.
pub mod container;
mod entry;
mod frames;
mod pages;
pub mod ranges;
pub use pages::{PAGE_BYTES, TriangleData, TrianglePage, VERTEX_BLOCK};
mod stored;
mod texture;
pub use texture::{StoredTexture, TextureFormat, TextureInfo};

pub use entry::LevelEntry;
pub use pecania::meshlets;
pub use stored::{LevelBytes, StoredLevel, StoredVoxels};

use crate::selection::validate_hierarchy;
use crate::voxels::MAX_LEVELS;
use crate::{
    ModelConfig, ModelLayout, ModelScene, PackedVertices, Part, Use, VertexColor, VertexFormat,
};
use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use container::{Content, Section, Table};
use glam::Vec3;
use meshlets::{EncodedMeshlet, MeshletHierarchy};
use ranges::RangeSource;
use serde::{Deserialize, Serialize};
use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap},
    io::Write,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

/// Signature of a `.lodlets` file, padded to eight bytes.
pub const MAGIC: &[u8; 8] = b"LODLETS\0";

// Keep this at 1 until Patrick decides to start raising it. From then on, raise it
// with every change that older or newer readers would misread.
/// Version stored immediately after [`MAGIC`]. Readers reject any other value.
pub const FORMAT_VERSION: u32 = 1;
/// Maximum width or height in pixels, checked before decoding.
const LARGEST_IMAGE: u32 = 16384;
/// Maximum total bytes of decoded RGBA pixels per model.
const MOST_PIXELS: u64 = 4 << 30;
const TOO_MANY_PIXELS: &str = "the images need more than 4 GiB of memory";

/// Pass width and height in pixels. Rejects oversized images or a total over 4 GiB.
pub fn check_images(sizes: impl Iterator<Item = [u32; 2]>) -> Result<()> {
    let mut total = 0;
    for [width, height] in sizes {
        ensure!(
            width.min(height) > 0 && width.max(height) <= LARGEST_IMAGE,
            "image dimensions must be 1 through {LARGEST_IMAGE} pixels"
        );
        total += 4 * u64::from(width) * u64::from(height);
    }
    ensure!(total <= MOST_PIXELS, TOO_MANY_PIXELS);
    Ok(())
}

/// Numeric section identifiers stored in the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
enum Kind {
    Description = 1,
    Vertices,
    Meshlets,
    Bounds,
    Groups,
    Nodes,
    EncodedTable,
    EncodedStream,
    /// Everything about one part's voxels except their contents.
    VoxelDescription,
    /// One voxel level of one part. See [`level_index`].
    Voxels,
    /// One GPU-ready texture level, indexed by slot and mip number.
    Image,
    /// Only for meshlets with [`ModelLod::grow_to`](crate::ModelLod::grow_to) above zero.
    Grown,
    /// Only for surfaces with [`Surface::vertex_colors`](crate::Surface::vertex_colors).
    Colors,
    PageMap,
    Page,
    Unused,
}

/// A vertex that was added to make a leaf larger.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct GrownVertex {
    pub position: [f32; 3],
    /// Index of the vertex that supplies the normal, texture coordinates, tangent and colour.
    pub vertex: u32,
}

/// Meshlets and compressed triangle data for one surface.
#[derive(Clone, Debug, PartialEq)]
pub struct FileLod {
    pub hierarchy: MeshletHierarchy,
    /// Location and size of each meshlet's lists in `stream`.
    pub table: Vec<EncodedMeshlet>,
    pub stream: Vec<u32>,
    /// Meshlets number these after the surface's own vertices.
    pub grown: Vec<GrownVertex>,
}

impl FileLod {
    /// Total vertex references and triangles, in that order, across all meshlets.
    pub fn lengths(&self) -> [u64; 2] {
        let meshlets = self.hierarchy.meshlets.iter();
        meshlets.fold([0; 2], |[v, t], m| {
            [
                v + u64::from(m.vertex_count),
                t + u64::from(m.triangle_count),
            ]
        })
    }

    /// Checks the hierarchy and table against the original surface triangle count.
    fn check_table(&self, triangles: u32) -> Result<usize> {
        validate_hierarchy(&self.hierarchy)?;
        let meshlets = &self.hierarchy.meshlets;

        // Only the finest meshlets have no source group. Count their triangles once.
        let original = meshlets.iter().filter(|m| m.source == u32::MAX);
        let total: u64 = original.map(|m| u64::from(m.triangle_count)).sum();
        ensure!(
            total == u64::from(triangles),
            "the most detailed meshlets have {total} triangles instead of {triangles}"
        );

        // Each list must start at the next word after the previous list.
        ensure!(
            self.table.len() == meshlets.len(),
            "there is compressed data for the wrong number of meshlets"
        );
        let mut next = 0;
        for (row, m) in self.table.iter().zip(meshlets) {
            // Pecania's meshlets::internal::stream pads the controls and codes
            // to at least 16 bytes, even if every index can be predicted.
            let tail = m.vertex_count.div_ceil(4) + m.triangle_count.div_ceil(2);
            ensure!(
                row.vertex_count > 0
                    && row.triangle_count > 0
                    && row.vertex_count == m.vertex_count
                    && row.triangle_count == m.triangle_count
                    && row.bytes >= tail.max(16)
                    && u64::from(row.first_word) == next,
                "a meshlet's compressed data has the wrong size"
            );
            next += u64::from(row.bytes).div_ceil(4);
        }
        Ok(usize::try_from(next)?)
    }
}

/// The scene and its parts, which determine what else the file must contain.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Description {
    paged: bool,
    textures: Vec<Option<TextureInfo>>,
    scene: ModelScene,
    parts: Vec<Part>,
    recipe: ModelConfig,
}

/// A combined model in CPU memory, ready to save as a `.lodlets` file.
///
/// Use [`Self::read`] or [`Self::from_bytes`] to load all data, including compressed
/// meshlet lists. You can inspect, validate and save the model without a device.
/// Drawing or unpacking meshlet lists is handled separately by `lodlets_wgpu`.
///
/// [`ModelFile::open`] leaves the finer voxels and larger mips in the file until they are needed.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelFile {
    fingerprint: [u8; 16],
    layout: ModelLayout,
    vertices: BTreeMap<usize, PackedVertices>,
    colors: BTreeMap<usize, Vec<VertexColor>>,
    lods: Vec<FileLod>,
    pages: Vec<TrianglePage>,
    voxels: Vec<Option<StoredVoxels>>,
    images: Vec<Option<StoredTexture>>,
}

impl ModelFile {
    /// Assembles a model from baked data. Key the original vertices and optional
    /// colours by surface index. Supply meshlet tables in [`ModelLayout::lods`] order,
    /// one optional voxel set per part, and one optional image per texture.
    /// The tables retain their compressed lists. This checks the metadata and list
    /// sizes, leaving the contents of the compressed lists to the meshlet decoder.
    pub fn new(
        fingerprint: [u8; 16],
        layout: ModelLayout,
        vertices: BTreeMap<usize, PackedVertices>,
        colors: BTreeMap<usize, Vec<VertexColor>>,
        lods: Vec<FileLod>,
        voxels: Vec<Option<StoredVoxels>>,
        images: Vec<Option<StoredTexture>>,
    ) -> Result<Self> {
        let checked = ModelLayout::new(layout.scene, layout.parts, layout.recipe)?;
        ensure!(
            checked.lods == layout.lods
                && checked.meshes == layout.meshes
                && checked.part_meshes == layout.part_meshes,
            "the derived model layout disagrees with its scene and parts"
        );
        Self::from_layout(fingerprint, checked, vertices, colors, lods, voxels, images)
    }

    // The reader has already checked the layout when it decoded the description.
    fn from_layout(
        fingerprint: [u8; 16],
        layout: ModelLayout,
        vertices: BTreeMap<usize, PackedVertices>,
        colors: BTreeMap<usize, Vec<VertexColor>>,
        lods: Vec<FileLod>,
        voxels: Vec<Option<StoredVoxels>>,
        images: Vec<Option<StoredTexture>>,
    ) -> Result<Self> {
        Self {
            fingerprint,
            layout,
            vertices,
            colors,
            lods,
            voxels,
            images,
            pages: vec![],
        }
        .checked()
    }
    fn checked(self) -> Result<Self> {
        let Self {
            layout,
            vertices,
            colors,
            lods,
            voxels,
            images,
            ..
        } = &self;
        ensure!(
            lods.len() == layout.lods.len()
                && voxels.len() == layout.parts.len()
                && images.len() == layout.used_textures().len(),
            "the model has the wrong number of meshlets, voxels or images"
        );
        let used: std::collections::BTreeSet<_> =
            layout.lods.iter().map(|lod| lod.surface).collect();
        ensure!(
            vertices
                .keys()
                .chain(colors.keys())
                .all(|i| used.contains(i)),
            "a surface without meshlets has vertex data"
        );
        for (lod, info) in lods.iter().zip(&layout.lods) {
            if !self.pages.is_empty() {
                continue;
            }
            let words = lod.check_table(layout.scene.surfaces[info.surface].triangles)?;
            ensure!(
                lod.stream.len() == words,
                "the compressed meshlets have the wrong length"
            );
            let vertices = vertices.get(&info.surface);
            ensure!(
                vertices.is_some_and(|v| !v.is_empty()),
                "some meshlets have no vertices"
            );
            let vertices = vertices.unwrap();
            let surface = &layout.scene.surfaces[info.surface];
            let material = &layout.scene.materials[surface.material];
            ensure!(
                [false, true]
                    .into_iter()
                    .any(|wide| VertexFormat::new(material, wide) == vertices.format()),
                "vertex format disagrees with material"
            );
            let count = vertices.len();
            ensure!(
                count
                    .checked_add(lod.grown.len())
                    .is_some_and(|n| n <= u32::MAX as usize),
                "too many vertices"
            );
            let colored = layout.scene.surfaces[info.surface].vertex_colors;
            ensure!(
                colors.get(&info.surface).map(Vec::len) == colored.then_some(count),
                "a surface has the wrong number of vertex colours"
            );
            let valid = |own: &GrownVertex| {
                (own.vertex as usize) < count && own.position.iter().all(|x| x.is_finite())
            };
            ensure!(
                lod.grown.iter().all(valid) && (info.grow_to > 0. || lod.grown.is_empty()),
                "a leaf that was made larger has a bad vertex"
            );
        }
        for (part, voxels) in layout.parts.iter().zip(voxels) {
            let policy = &part.policy;
            ensure!(
                voxels.is_some() == policy.lod.own.voxlets(),
                "a part's voxels don't match its settings"
            );
            let Some(voxels) = voxels else { continue };
            ensure!(
                voxels.source_hash() == self.fingerprint,
                "a part's voxels belong to another bake"
            );
            let suits = |level: &StoredLevel| {
                level.entry.density == policy.density && (policy.compact || !level.packed())
            };
            ensure!(
                voxels.levels().iter().all(suits),
                "a part's voxels don't match its settings"
            );
        }
        check_images(
            images
                .iter()
                .flatten()
                .map(|i| [i.info().width, i.info().height]),
        )?;
        for (image, used) in images.iter().zip(layout.used_textures()) {
            ensure!(image.is_some() == used, "an image is missing or unused");
        }
        for lod in &layout.lods {
            let m = &layout.scene.materials[layout.scene.surfaces[lod.surface].material];
            let info = |i: usize| images[i].as_ref().expect("used texture").info();
            ensure!(
                m.color_textures().all(|i| info(i).srgb)
                    && m.value_textures().all(|i| !info(i).srgb),
                "texture colour space does not match its material"
            );
            for slot in [
                m.metallic_roughness_texture,
                m.occlusion_texture,
                m.clearcoat_texture,
                m.clearcoat_roughness_texture,
            ]
            .into_iter()
            .flatten()
            {
                ensure!(
                    info(slot).format != TextureFormat::Bc5,
                    "only normal maps can use BC5"
                );
            }
        }
        Ok(self)
    }

    /// Creates a model with one part made entirely of voxels, with no triangles or placements.
    /// Derives the recipe's widths, fit, compact storage and opacity from the stored levels.
    ///
    /// The renderer uses the coarsest nonempty level to decide whether to optimise for voxels
    /// that block all light. If that level is unloaded or stored in compact form, the model
    /// defaults to `solid = true`. This hint affects drawing speed without changing the voxels.
    pub fn from_voxels(voxels: StoredVoxels) -> Result<Self> {
        Self::from_voxels_with_palette(voxels, vec![Default::default()])
    }

    /// Like [`Self::from_voxels`], with the surface finishes that go with the
    /// colour words. When extracting one part, pass its palette in the original order.
    /// Returns an error if the palette is empty, invalid or larger than 256 entries.
    pub fn from_voxels_with_palette(
        voxels: StoredVoxels,
        palette: Vec<crate::VoxelMaterial>,
    ) -> Result<Self> {
        let levels = voxels.levels();
        let mut recipe = ModelConfig::default();
        recipe.voxlets.finest = Some(levels[0].entry.grid.edge);
        recipe.voxlets.levels = Some(levels.len());
        recipe.defaults.lod = Some(Use::Voxlets.into());
        recipe.defaults.density = Some(levels[0].entry.density);
        recipe.defaults.compact = Some(levels.iter().any(StoredLevel::packed));
        // The solid hint can slow down drawing when rays pass through many translucent voxels.
        recipe.defaults.opaque = voxels.is_opaque();
        let part = Part {
            palette,
            part_name: None,
            policy: recipe.policy(None),
            placements: vec![],
            merges: 0,
            set: None,
        };
        let layout = ModelLayout::new(ModelScene::default(), vec![part], recipe)?;
        Self::from_layout(
            voxels.source_hash(),
            layout,
            BTreeMap::new(),
            BTreeMap::new(),
            vec![],
            vec![Some(voxels)],
            vec![],
        )
    }

    /// Compare this with a fresh fingerprint of the source and settings to detect changes.
    pub fn fingerprint(&self) -> [u8; 16] {
        self.fingerprint
    }

    /// The bake recipe, with rule order, presets and explicit overrides intact.
    pub fn recipe(&self) -> &ModelConfig {
        &self.layout.recipe
    }

    /// The scene, its parts and their placements.
    pub fn layout(&self) -> &ModelLayout {
        &self.layout
    }

    /// Bounds for framing the model without loading its finer levels. Parts baked directly
    /// from voxels have no source placements, so use their occupied cell bounds instead.
    /// Returns `None` when the file contains no geometry or occupied cells.
    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        let parts = self.layout.parts.iter().enumerate();
        parts
            .filter_map(|(i, part)| {
                if !part.placements.is_empty() {
                    return Some(self.layout.part_bounds(i));
                }
                self.voxels[i]
                    .as_ref()?
                    .levels()
                    .iter()
                    .filter_map(|level| level.entry.bounds)
                    .reduce(|(lo, hi), (a, b)| (lo.min(a), hi.max(b)))
            })
            .reduce(|(lo, hi), (a, b)| (lo.min(a), hi.max(b)))
    }

    /// One entry per [`ModelLayout::parts`] item, with `None` for triangle-only parts.
    pub fn voxels(&self) -> &[Option<StoredVoxels>] {
        &self.voxels
    }

    /// Textures by material index. Each mip holds ready-to-upload bytes. Unused slots contain `None`.
    pub fn images(&self) -> &[Option<StoredTexture>] {
        &self.images
    }

    /// A range-backed model keeps its encoded lists and vertex palettes in these pages.
    /// Empty for complete models and models small enough for an inline page.
    pub fn pages(&self) -> &[TrianglePage] {
        &self.pages
    }

    /// Vertices for each surface with meshlets, keyed by its position in the scene.
    /// For range-backed geometry see [`Self::pages`].
    pub fn vertices(&self) -> &BTreeMap<usize, PackedVertices> {
        &self.vertices
    }

    /// Maps surface indices to colours in vertex order. Omits surfaces without vertex colours.
    pub fn colors(&self) -> &BTreeMap<usize, Vec<VertexColor>> {
        &self.colors
    }

    /// One set of meshlet tables per [`ModelLayout::lods`] entry, in the same order.
    /// When [`Self::pages`] is nonempty, `stream` and `grown` are in the pages instead.
    pub fn lods(&self) -> &[FileLod] {
        &self.lods
    }

    /// Section kinds and indices in file order, up to the voxels themselves.
    fn sections(layout: &ModelLayout, paged: bool) -> Vec<(Kind, u32)> {
        let mut surfaces: Vec<_> = layout.lods.iter().map(|l| l.surface as u32).collect();
        surfaces.sort_unstable();
        surfaces.dedup();
        let mut sections = vec![(Kind::Description, 0)];
        let parts = (0..).zip(&layout.parts);
        let parts = parts.filter(|(_, part)| part.policy.lod.own.voxlets());
        sections.extend(parts.map(|(p, _)| (Kind::VoxelDescription, p)));
        for s in surfaces.into_iter().filter(|_| !paged) {
            let colored = layout.scene.surfaces[s as usize].vertex_colors;
            sections.push((Kind::Vertices, s));
            sections.extend(colored.then_some((Kind::Colors, s)));
        }
        for (i, lod) in (0..).zip(&layout.lods) {
            use Kind::*;
            let kinds = [Meshlets, Bounds, Groups, Nodes, EncodedTable];
            sections.extend(kinds.map(|kind| (kind, i)));
            if !paged {
                sections.push((EncodedStream, i));
                sections.extend((lod.grow_to > 0.).then_some((Grown, i)));
            }
        }
        sections
    }

    /// Encodes a complete `.lodlets` file in memory. Returns the same errors as
    /// [`Self::write`].
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut bytes = vec![];
        self.write(&mut bytes)?;
        Ok(bytes)
    }

    /// Writes a complete `.lodlets` file. Returns an error if an image can't be encoded, or if
    /// some voxels are still in another file, as after [`Self::open`].
    pub fn write(&self, out: impl Write) -> Result<()> {
        self.write_with_page_bytes(out, PAGE_BYTES)
    }

    /// Write with a custom target size for whole groups of triangles. The reader
    /// gets page boundaries from the file. A group can exceed the target.
    pub fn write_with_page_bytes(&self, out: impl Write, target: usize) -> Result<()> {
        ensure!(
            self.pages.is_empty(),
            "some triangle pages have not been loaded"
        );
        ensure!(target > 0, "empty triangle page target");
        let size = self
            .lods
            .iter()
            .zip(&self.layout.lods)
            .map(|(lod, info)| {
                let [v, t] = lod.lengths();
                let vertices = &self.vertices[&info.surface];
                let stride = vertices.format().stride()
                    + usize::from(self.colors.contains_key(&info.surface));
                4 * (v + t + (stride * (vertices.len() + lod.grown.len())) as u64)
            })
            .sum::<u64>();
        let paged = size > target as u64;
        let fixed = Self::sections(&self.layout, paged);
        #[cfg(feature = "parallel")]
        use rayon::prelude::*;
        #[cfg(feature = "parallel")]
        let fixed = fixed.into_par_iter();
        #[cfg(not(feature = "parallel"))]
        let fixed = fixed.into_iter();
        let fixed = fixed.map(|(kind, index)| {
            Ok(Content {
                kind: kind as u32,
                index,
                bytes: self.section(kind, index as usize, paged)?,
            })
        });
        let mut contents = fixed.collect::<Result<Vec<_>>>()?;

        let mut pages = vec![];
        if paged {
            let encoded = pages::encode(self, target)?;
            contents.extend(encoded.maps);
            contents.extend(encoded.pinned);
            pages = encoded.rest;
        }
        let (required, order) = self.refinements()?;
        let head = contents.len() + required;
        for (kind, index) in order {
            let bytes = match kind {
                Kind::Image => {
                    let image = self.images[(index >> 4) as usize].as_ref().unwrap();
                    image
                        .bytes((index & 15) as usize)
                        .context("some texture levels have not been loaded")?
                }
                Kind::Voxels => {
                    let (part, level) = split_level(index);
                    let voxels = self.voxels[part].as_ref().unwrap();
                    let words = voxels.levels()[level]
                        .words()
                        .context("some of the voxels haven't been loaded")?;
                    bytemuck::cast_slice(words)
                }
                _ => unreachable!(),
            };
            contents.push(Content {
                kind: kind as u32,
                index,
                bytes: Cow::Borrowed(bytes),
            });
        }
        contents.extend(pages);
        container::write((MAGIC, self.fingerprint), contents, head, out)?;
        Ok(())
    }

    /// Start with a complete coarse view. Keep each refinement together across the model.
    fn refinements(&self) -> Result<(usize, Vec<(Kind, u32)>)> {
        let counts = level_counts(&self.voxels);
        let required = required_levels(&counts);
        let (small, levels) = texture::order(&self.images);
        let mut mips = levels
            .into_iter()
            .map(|(slot, level)| (Kind::Image, texture::index(slot, level)));
        let mut voxels = level_order(&counts)
            .into_iter()
            .map(|[part, level]| {
                let index = level_index(part, level).context("the model has too many parts")?;
                Ok((Kind::Voxels, index))
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter();
        let head = voxels
            .by_ref()
            .take(required)
            .chain(mips.by_ref().take(small));
        let mut list: Vec<_> = head.collect();
        list.extend(voxels);
        list.extend(mips);
        Ok((required + small, list))
    }

    fn section(&self, kind: Kind, i: usize, paged: bool) -> Result<Cow<'_, [u8]>> {
        fn rows<T: Pod>(rows: &[T]) -> Cow<'_, [u8]> {
            bytemuck::cast_slice(rows).into()
        }
        Ok(match kind {
            Kind::Description => serde_json::to_vec(&Description {
                paged,
                textures: self
                    .images
                    .iter()
                    .map(|t| t.as_ref().map(StoredTexture::info))
                    .collect(),
                scene: self.layout.scene.clone(),
                parts: self.layout.parts.clone(),
                recipe: self.layout.recipe.clone(),
            })?
            .into(),
            Kind::VoxelDescription => {
                let voxels = self.voxels[i].as_ref().context("a part has no voxels")?;
                voxels.describe().into()
            }
            Kind::Vertices => rows(self.vertices[&i].words()),
            Kind::Colors => rows(&self.colors[&i]),
            Kind::Meshlets => rows(&self.lods[i].hierarchy.meshlets),
            Kind::Bounds => rows(&self.lods[i].hierarchy.bounds),
            Kind::Groups => rows(&self.lods[i].hierarchy.groups),
            Kind::Nodes => rows(&self.lods[i].hierarchy.nodes),
            Kind::EncodedTable => rows(&self.lods[i].table),
            Kind::EncodedStream => rows(&self.lods[i].stream),
            Kind::Grown => rows(&self.lods[i].grown),
            Kind::Voxels | Kind::Image | Kind::Page | Kind::PageMap | Kind::Unused => {
                unreachable!("written separately")
            }
        })
    }

    /// Reads a complete `.lodlets` file from disk. For range reads, use [`Self::open`].
    pub fn read(path: impl AsRef<std::path::Path>) -> Result<Self> {
        use std::io::Read;
        let mut file = std::fs::File::open(path)?;
        let mut bytes = Vec::new();
        Read::by_ref(&mut file)
            .take(container::PREFIX as u64)
            .read_to_end(&mut bytes)?;
        container::check_prefix(MAGIC, &bytes)?;
        file.read_to_end(&mut bytes)?;
        Self::from_bytes(&bytes)
    }

    /// Pass the complete contents of one `.lodlets` file.
    ///
    /// Rejects invalid signatures, unsupported versions, checksum failures, missing or unexpected sections
    /// and trailing bytes. Unpacking the meshlets can reveal additional errors.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let table = Table::decode(MAGIC, bytes)?;
        ensure!(
            table.file_len() == bytes.len() as u64,
            "the file has the wrong length"
        );
        Self::assemble(&table, bytes, None)
    }

    /// Opens a `.lodlets` file with coarse triangles, voxels and texture levels.
    /// Read each on demand with [`StoredLevel::read`] or [`StoredTexture::read`].
    ///
    /// Checks the table and required sections up front. Deferred data is checked by
    /// [`LevelBytes::decode`]. A [`RangeSource`] need not report the file's total length,
    /// so use [`Self::from_bytes`] to detect trailing bytes.
    pub async fn open(source: Arc<dyn RangeSource>) -> Result<Self> {
        let (table, head) = container::open(MAGIC, &*source).await?;
        Self::assemble(&table, &head, Some(&source))
    }

    /// Pass the start of the file, or all of it. Without a `source`, it has to be complete.
    fn assemble(
        table: &Table,
        bytes: &[u8],
        source: Option<&Arc<dyn RangeSource>>,
    ) -> Result<Self> {
        let mut sections = table.sections.iter();
        let mut next = |kind: Kind, i: u32| -> Result<Cow<[u8]>> {
            let found = sections
                .next()
                .filter(|s| (s.kind, s.index) == (kind as u32, i));
            let found = found.with_context(|| format!("section {kind:?} {i} is missing"))?;
            let stored = found.within(bytes).context("the file is too short")?;
            Ok(found.decode(stored)?)
        };

        // Read the description first to determine the exact order of the remaining sections.
        let description = next(Kind::Description, 0)?;
        let Description {
            paged,
            textures,
            scene,
            parts,
            recipe,
        } = serde_json::from_slice(&description)?;
        let layout = ModelLayout::new(scene, parts, recipe)?;
        let mut file = Self {
            fingerprint: table.fingerprint,
            vertices: BTreeMap::new(),
            colors: BTreeMap::new(),
            lods: vec![],
            pages: vec![],
            voxels: vec![None; layout.parts.len()],
            images: vec![None; layout.used_textures().len()],
            layout,
        };
        ensure!(
            textures.len() == file.images.len(),
            "wrong number of texture slots"
        );
        check_images(textures.iter().flatten().map(|t| [t.width, t.height]))?;
        let mut described = vec![];
        for (kind, i) in Self::sections(&file.layout, paged).into_iter().skip(1) {
            let bytes = next(kind, i)?;
            let at = i as usize;
            if kind == Kind::Meshlets {
                file.lods.push(FileLod {
                    hierarchy: Default::default(),
                    table: vec![],
                    stream: vec![],
                    grown: vec![],
                });
            }
            match kind {
                Kind::Description | Kind::Voxels => unreachable!("read separately"),
                Kind::VoxelDescription => described.push((at, bytes)),
                Kind::Vertices => drop(
                    file.vertices
                        .insert(at, PackedVertices::from_words(rows(&bytes)?)?),
                ),
                Kind::Colors => drop(file.colors.insert(at, rows(&bytes)?)),
                Kind::Meshlets => file.lods[at].hierarchy.meshlets = rows(&bytes)?,
                Kind::Bounds => file.lods[at].hierarchy.bounds = rows(&bytes)?,
                Kind::Groups => file.lods[at].hierarchy.groups = rows(&bytes)?,
                Kind::Nodes => file.lods[at].hierarchy.nodes = rows(&bytes)?,
                Kind::EncodedTable => file.lods[at].table = rows(&bytes)?,
                Kind::EncodedStream => file.lods[at].stream = rows(&bytes)?,
                Kind::Grown => file.lods[at].grown = rows(&bytes)?,
                Kind::Image | Kind::PageMap | Kind::Unused | Kind::Page => {
                    unreachable!("read separately")
                }
            }
        }

        let mut maps = vec![];
        if paged {
            ensure!(!file.lods.is_empty(), "empty geometry directory");
            for i in 0..file.lods.len() {
                maps.push(rows(&next(Kind::PageMap, i as u32)?)?);
            }
        }
        let rest: Vec<&Section> = sections.collect();
        let mips: HashMap<_, _> = rest
            .iter()
            .filter(|s| s.kind == Kind::Image as u32)
            .map(|s| (s.index, **s))
            .collect();
        for (slot, info) in textures.into_iter().enumerate() {
            if let Some(info) = info {
                file.images[slot] = Some(StoredTexture::open(info, bytes, source, |level| {
                    mips.get(&texture::index(slot, level)).copied()
                })?);
            }
        }
        let own = rest.iter().filter(|s| s.kind == Kind::Voxels as u32);
        let own: HashMap<_, _> = own.map(|s| (s.index, **s)).collect();
        for (part, description) in described {
            let voxels =
                StoredVoxels::from_description(table.fingerprint, &description, source, |level| {
                    let section = *own.get(&level_index(part, level)?)?;
                    Some((section, section.within(bytes)))
                })?;
            file.voxels[part] = Some(voxels);
        }
        let (mut needed, mut order) = file.refinements()?;
        if paged {
            let mut opened = pages::open(&mut file, maps, &rest, bytes, source)?;
            needed += opened.pinned.len();
            opened.pinned.append(&mut order);
            opened.pinned.append(&mut opened.rest);
            order = opened.pinned;
            if source.is_some() {
                file.pages = opened.pages;
            }
        }
        ensure!(
            rest.iter()
                .map(|s| (s.kind, s.index))
                .eq(order.into_iter().map(|(k, i)| (k as u32, i))),
            "the file has extra sections, or its levels are in the wrong order"
        );
        let required = table.sections.len() - rest.len() + needed;
        ensure!(
            table.sections[required - 1].range().end <= table.head,
            "the model header is missing a required section"
        );
        file.checked()
    }

    /// Writes a `.lodlets` file in an existing directory. Replaces the destination
    /// only after writing the whole model. Returns the same errors as [`Self::write`], and those
    /// of the file system.
    pub fn save(&self, path: &std::path::Path) -> Result<()> {
        // Distinguish concurrent saves by process ID and a counter within each process.
        static SAVES: AtomicU64 = AtomicU64::new(0);
        let save = SAVES.fetch_add(1, Ordering::Relaxed);
        let name = path.file_name().context("the output has no file name")?;
        let mut unfinished = name.to_owned();
        unfinished.push(format!(".{}.{save}.tmp", std::process::id()));
        let unfinished = path.with_file_name(unfinished);
        let bytes = self.to_bytes()?;
        let result = std::fs::File::create(&unfinished)
            .and_then(|mut file| file.write_all(&bytes))
            .and_then(|()| std::fs::rename(&unfinished, path));
        if result.is_err() {
            let _ = std::fs::remove_file(&unfinished);
        }
        result.with_context(|| format!("writing {}", path.display()))
    }
}

/// The part and level stored in a voxel section.
fn split_level(index: u32) -> (usize, usize) {
    (index as usize / MAX_LEVELS, index as usize % MAX_LEVELS)
}
/// The number of a voxel section. Returns `None` for part numbers that are too large.
fn level_index(part: usize, level: usize) -> Option<u32> {
    let part = part.checked_mul(MAX_LEVELS)?;
    u32::try_from(part.checked_add(level)?).ok()
}

/// How many voxel levels each part has, and which is the coarsest one with any voxels.
fn level_counts(voxels: &[Option<StoredVoxels>]) -> Vec<[usize; 2]> {
    let counts = |v: &StoredVoxels| [v.levels().len(), v.coarsest()];
    let voxels = voxels.iter();
    voxels.map(|v| v.as_ref().map_or([0; 2], counts)).collect()
}

/// Levels needed to draw every part before fetching any more of the file.
fn required_levels(counts: &[[usize; 2]]) -> usize {
    counts.iter().map(|[count, first]| count - first).sum()
}

/// Lists the part and level of each voxel section in file order. Pass the result of
/// [`level_counts`]. Levels count from the finest.
///
/// First comes what every part needs to be drawn at all. Then the parts take turns, from coarse
/// to fine.
fn level_order(counts: &[[usize; 2]]) -> Vec<[usize; 2]> {
    let parts = || counts.iter().enumerate();
    let head = parts()
        .flat_map(|(part, &[count, first])| (first..count).rev().map(move |level| [part, level]));
    let most = counts.iter().map(|[_, first]| *first).max().unwrap_or(0);
    let steps = (1..=most).flat_map(|step| parts().map(move |(part, own)| (part, own[1], step)));
    let rest = steps.filter_map(|(part, first, step)| Some([part, first.checked_sub(step)?]));
    head.chain(rest).collect()
}

/// Copies complete rows into a typed vector. Rejects a partial final row.
fn rows<T: Pod>(bytes: &[u8]) -> Result<Vec<T>> {
    ensure!(
        bytes.len().is_multiple_of(size_of::<T>()),
        "a table ends partway through a row"
    );
    Ok(bytemuck::pod_collect_to_vec(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_part_gets_what_it_needs_to_be_drawn_first() {
        // The first part has no voxels, the third has fewer levels than the second, and the
        // coarsest level of the last is empty.
        let order = level_order(&[[0, 0], [3, 2], [1, 0], [3, 1]]);
        let head = [[1, 2], [2, 0], [3, 2], [3, 1]];
        let rest = [[1, 1], [3, 0], [1, 0]];
        assert_eq!(order, [&head[..], &rest[..]].concat());
        assert_eq!(level_order(&[[0, 0], [0, 0]]), [[0; 2]; 0]);
    }
}
