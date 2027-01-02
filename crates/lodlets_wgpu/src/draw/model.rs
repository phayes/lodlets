//! Turns a baked model into something to draw.
use super::{
    draw::{self, Program, Shader},
    gpu::{Formats, guarded},
    handoff::Handoff,
    meshes::{MeshSource, Meshes, PartSource, PlacementSource, Surface},
    streamer::{StreamedVoxels, Streamer},
    voxels::{self, Finish, ModelVoxels, VoxelSource, Voxels},
};
use crate::{GpuModel, ModelLayout, Wrap};
use anyhow::{Context, Result};
use lodlets::rules::HandoffMode;
use pollster::block_on;
use std::{
    collections::{BTreeSet, HashMap},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};
use wgpu as w;

/// The shaders that give models their look.
#[derive(Clone)]
pub struct Programs {
    /// Only needed for applications using `Material::Pipelines`.
    pub placements: Option<draw::PlacementTable>,
    /// Draws meshlets that have no material.
    pub meshlets: Program,
    /// Draws far meshes. Their pixels are only partly covered, so set
    /// [`Program::always_fades`]. Far meshes never cast shadows.
    pub far: Program,
    pub voxels: voxels::Program,
    /// Numbers for the names of materials, so that shaders can tell materials apart. Read a
    /// pixel's number from `Surface.material` in your shader.
    ///
    /// Each name has the same number in every model, and several names can share one. Names match
    /// exactly, including capitals. Materials that aren't listed have the number 0. Far meshes
    /// blend materials and always have `lodlets::surface::MIXED`.
    pub materials: HashMap<String, u16>,
}

impl Programs {
    /// Lists what keeps the sources from compiling, one mistake per line. Each comes with the
    /// line of the source that it is in.
    pub(super) fn mistakes(&self, device: &w::Device) -> String {
        let voxels = &self.voxels;
        let sources = [&voxels.source, &self.meshlets.source, &self.far.source];
        let mut found = BTreeSet::new();
        for source in sources.into_iter().chain(&voxels.early_depth) {
            // The caller already knows that something failed, so only keep the details.
            _ = guarded(device, || {
                let module = device.create_shader_module(w::ShaderModuleDescriptor {
                    label: Some("LODlets mistakes"),
                    source: w::ShaderSource::Wgsl(source.clone()),
                });
                for own in block_on(module.get_compilation_info()).messages {
                    if own.message_type != w::CompilationMessageType::Error {
                        continue;
                    }
                    // Lines count from one.
                    let line = own.location.map(|own| own.line_number.saturating_sub(1));
                    let line = line.and_then(|line| source.lines().nth(line as usize));
                    let line = line.map_or("", str::trim);
                    found.insert(format!("{} in `{line}`", own.message.trim()));
                }
                Ok(())
            });
        }
        found.into_iter().collect::<Vec<_>>().join("\n")
    }
}

/// Everything compiled for drawing models.
pub struct Pipelines {
    pub meshlets: draw::Pipelines,
    pub(super) far: Arc<Shader>,
    pub(super) voxels: voxels::Pipelines,
    /// Splits samples between meshlets and voxels.
    pub(super) share: w::ComputePipeline,
    /// From [`Programs::materials`].
    materials: HashMap<String, u16>,
}

impl Pipelines {
    pub fn new(device: &w::Device, formats: Formats, programs: Programs) -> Self {
        let voxels = voxels::Pipelines::new(device, &formats, programs.voxels);
        Self {
            share: voxels.sharing(device, crate::SHARE, "decide"),
            voxels,
            meshlets: draw::Pipelines::new(device, formats, programs.meshlets, programs.placements),
            far: Shader::new(device, programs.far).into(),
            materials: programs.materials,
        }
    }

    /// The number that shaders see for a material.
    fn number(&self, material: &lodlets::Material) -> u16 {
        let name = material.name.as_ref();
        name.and_then(|name| self.materials.get(name))
            .copied()
            .unwrap_or(0)
    }

    /// What the voxels of each part look like, with the numbers of their materials.
    pub(super) fn palettes(&self, layout: &ModelLayout) -> Vec<Vec<Finish>> {
        let scene = &layout.scene;
        let parts = layout.parts.iter().map(|part| {
            let materials = part.palette_materials(scene);
            let own = part.palette.iter().zip(materials);
            let own = own.map(|(&look, id)| Finish {
                look,
                material: id.map_or(0, |id| self.number(&scene.materials[id])),
            });
            own.collect()
        });
        parts.collect()
    }
}

/// A model that is ready to draw.
pub struct DrawModel {
    /// Unique model ID that survives changes to the frame's model list.
    pub id: u64,
    pub(super) meshes: Arc<Meshes>,
    /// The voxels that are loaded now.
    pub(super) voxels: Arc<StreamedVoxels>,
    /// The voxels before any others were loaded. These always stay in memory. Use them for
    /// whatever loading doesn't change, such as bounds.
    pub(super) coarse: Arc<ModelVoxels>,
    pub(super) handoff: Handoff,
    /// Index of each mesh's material in the model.
    pub materials: Vec<usize>,
    pub(super) _triangles: Option<voxels::Reserved>,
    pub(super) geometry: Option<Arc<super::pages::Geometry>>,
    pub(super) appearance: Option<(Arc<super::textures::Appearance>, voxels::Reserved)>,
}

impl DrawModel {
    /// Generation and a snapshot of all current views, in file order. The generation
    /// changes when streamed mip levels change the views bound to materials.
    pub fn textures(&self) -> (u64, Arc<Vec<Option<w::TextureView>>>) {
        self.appearance
            .as_ref()
            .map(|(a, _)| a.views())
            .unwrap_or_default()
    }

    /// Material specialization data in the same order as [`Self::materials`].
    pub fn meshes(&self) -> &[super::DrawMesh] {
        &self.meshes.list
    }

    /// Pass the voxels of each part, which don't have to be in `model`, and the part's palette.
    /// Returns an error if placement or meshlet lists exceed device limits, a mesh is empty, a
    /// required texture is missing or the coarsest voxels can't be used.
    pub(super) fn new(
        (device, queue): (&w::Device, &w::Queue),
        pipelines: &Arc<Pipelines>,
        streamer: &Streamer,
        file: Option<&lodlets::ModelFile>,
        (model, voxels): (&GpuModel, &[Option<Voxels>]),
        palettes: &[Vec<Finish>],
    ) -> Result<Self> {
        let images = file.map_or(&[][..], |f| f.images());
        let pages = file.map_or(&[][..], |f| f.pages());
        let layout = &model.layout;
        // Use the outermost copy so the far mesh includes each placement only once.
        let mut merged = 0;
        let parts = layout.parts.iter().zip(voxels).enumerate();
        let sources = parts.map(|(p, (part, &voxels))| {
            let outermost = p >= merged;
            merged = merged.max(p + 1 + part.merges);
            VoxelSource {
                palette: &palettes[p],
                voxels,
                switch: part.policy.switch_scale,
                grouped: part.policy.far_mesh && outermost,
                merges: part.merges,
                gradual: part.set.is_some(),
                opaque: part.policy.opaque,
            }
        });
        let voxels = streamer.add(device, &pipelines.voxels, sources)?;
        let coarse = voxels.current();
        let handoff = Handoff::new(&layout.parts, coarse.as_ref());

        // Parts that switch to voxels must not fade out because of their size too.
        let parts = layout.parts.iter().zip(&layout.part_meshes).enumerate();
        let parts = parts.map(|(p, (part, meshes))| {
            let placements = part.placements.iter().zip(meshes).map(|(&i, &mesh)| {
                let own = &layout.scene.placements[i];
                PlacementSource {
                    mesh,
                    transform: own.transform,
                    color: own.color,
                }
            });
            let taker = handoff.taker(p);
            PartSource {
                placements: placements.collect(),
                fade_out: match taker {
                    Some(_) => 0.,
                    None => part.policy.fade_scale,
                },
                taker,
            }
        });
        let parts = parts.collect();
        let sources = (0..layout.meshes.len()).map(|mesh| source(device, pipelines, model, mesh));
        let (sources, materials): (Vec<_>, Vec<_>) =
            sources.collect::<Result<Vec<_>>>()?.into_iter().unzip();
        let feedback = super::pages::Feedback::new(
            device,
            pages.len(),
            coarse.id(),
            layout.parts.len() + images.len(),
        )?;
        let meshes = Meshes::new(
            (device, queue),
            &pipelines.meshlets,
            &sources,
            parts,
            feedback.as_ref().map(|f| &f.buffer),
        )?;

        let meshes: Arc<_> = meshes.into();
        let appearance = (!model.textures.is_empty() || feedback.is_some()).then(|| {
            let textures = super::textures::Appearance::new(
                (device, queue),
                pipelines,
                model,
                images,
                &meshes,
                &materials,
            );
            let bytes = textures.register(streamer, coarse.id(), images);
            (textures, bytes)
        });

        let geometry = feedback
            .map(|feedback| {
                super::pages::Geometry::new(
                    feedback,
                    model,
                    pages,
                    appearance.as_ref().unwrap().0.clone(),
                    streamer.page_buffers(),
                )
            })
            .transpose()?;
        let mut fixed = 0;
        for mesh in &layout.meshes {
            let shape = &model.lods[mesh.lod].meshlets;
            let h = &shape.hierarchy;
            fixed += 88 * h.meshlets.len() as u64 + 52 * h.groups.len() as u64;
            if geometry.is_none() {
                fixed += shape.triangles.size();
            }
        }
        let inline = if let Some(g) = &geometry {
            fixed += g.pinned + g.feedback.buffer.size();
            0
        } else {
            for lod in &model.lods {
                fixed += lod.vertices.size() + lod.meshlets.vertices.size();
            }
            model.lods.len()
        };
        let base = images
            .iter()
            .flatten()
            .map(|image| image.gpu_bytes(image.first()))
            .sum::<u64>()
            + file
                .into_iter()
                .flat_map(|f| f.voxels().iter().flatten())
                .map(|v| u64::from(v.levels()[v.coarsest()].entry.field_bytes))
                .sum::<u64>();
        let triangles = streamer.triangles(coarse.id(), geometry.as_ref(), fixed, inline, base);
        // Number each model even when several load at the same time.
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Ok(Self {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            meshes,
            voxels,
            coarse,
            handoff,
            materials,
            geometry,
            _triangles: Some(triangles),
            appearance,
        })
    }

    /// List parts a far mesh can replace in this mode, with their switch thresholds.
    pub(super) fn far_parts(&self, mode: HandoffMode) -> impl Iterator<Item = FarPart<'_>> {
        self.handoff
            .far_parts(self.coarse.as_ref(), mode)
            .filter_map(|part| {
                Some(FarPart {
                    number: part.number,
                    pixels_per_unit: part.pixels_per_unit,
                    coarsest: self.coarse.coarsest(part.number)?,
                })
            })
    }
}

/// Describes one mesh of a model. Also returns the index of its material.
fn source<'a>(
    device: &w::Device,
    pipelines: &Pipelines,
    model: &'a GpuModel,
    mesh: usize,
) -> Result<(MeshSource<'a>, usize)> {
    let layout = &model.layout;
    let lod = layout.meshes[mesh].lod;
    let surface = &layout.scene.surfaces[layout.lods[lod].surface];
    let material = &layout.scene.materials[surface.material];
    let (tables, lod) = (&model.tables[mesh], &model.lods[lod]);
    let texture = |id: Option<usize>| {
        let view = id.map(|id| model.textures[id].as_ref().context("a texture is missing"));
        view.transpose()
    };
    let look = Surface {
        color: material.color,
        cutoff: material.cutoff,
        normal_scale: material.normal_scale,
        roughness: material.roughness,
        metallic: material.metallic,
        reflectance: material.reflectance,
        glow: material.emissive,
        double_sided: material.double_sided,
        color_map: texture(material.color_texture)?,
        normal_map: texture(material.normal_texture)?,
        finish_map: texture(material.metallic_roughness_texture)?,
        clearcoat: material.clearcoat,
        clearcoat_roughness: material.clearcoat_roughness,
        diffuse_transmission: material.diffuse_transmission,
        transmission_color: material.transmission_color,
        unlit: material.unlit,
        clearcoat_map: texture(material.clearcoat_texture)?,
        clearcoat_roughness_map: texture(material.clearcoat_roughness_texture)?,
        sampler: sampler(device, (material.wrap, material.smooth)),
        number: pipelines.number(material),
    };
    let mut source = MeshSource::new(&lod.meshlets, tables, &lod.vertices, look)?;
    source.first_color = lod.first_color;
    Ok((source, surface.material))
}

/// Pass a material's horizontal and vertical wrap modes and whether to smooth enlarged pixels.
pub fn sampler(device: &w::Device, (wrap, smooth): ([Wrap; 2], bool)) -> w::Sampler {
    let [across, down] = wrap.map(|wrap| match wrap {
        Wrap::Repeat => w::AddressMode::Repeat,
        Wrap::Mirror => w::AddressMode::MirrorRepeat,
        Wrap::Clamp => w::AddressMode::ClampToEdge,
    });
    device.create_sampler(&w::SamplerDescriptor {
        label: Some("LODlets mesh"),
        address_mode_u: across,
        address_mode_v: down,
        mag_filter: if smooth {
            w::FilterMode::Linear
        } else {
            w::FilterMode::Nearest
        },
        anisotropy_clamp: if smooth {
            std::env::var("LODLETS_ANISOTROPY")
                .ok()
                .and_then(|s| s.parse().ok())
                .filter(|n| matches!(n, 1 | 2 | 4 | 8 | 16))
                .unwrap_or(4)
        } else {
            1
        },
        min_filter: w::FilterMode::Linear,
        mipmap_filter: w::MipmapFilterMode::Linear,
        ..Default::default()
    })
}

pub(super) struct FarPart<'a> {
    pub number: usize,
    pub coarsest: &'a voxels::Coarsest,
    pub pixels_per_unit: f32,
}
