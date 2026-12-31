//! Bake a complete model from CPU memory, without an adapter or a graphics runtime.
mod builder;
mod growth;
mod hierarchy;

use crate::{
    ModelConfig, ModelFile, ModelLayout, ModelLod, ModelPlan, SourceModel, StoredVoxels, Vertex,
    bake, voxels::Voxels,
};
use anyhow::{Context, Result, ensure};
use glam::Vec3;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};

/// Choose the meshlet implementation independently of voxel rasterisation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CpuBaker {
    /// Rust cluster LOD, processing independent surfaces concurrently with `parallel`.
    #[cfg_attr(not(feature = "parallel"), default)]
    Rust,
    /// Split individual surfaces across the same Rayon pool. This opts out of
    /// meshoptimizer's memory and work limits and needs extra scratch per worker.
    #[cfg(feature = "parallel")]
    #[default]
    RustParallel,
    /// Use meshoptimizer through the meshopt C++ bindings.
    #[cfg(feature = "native-meshopt")]
    Native,
}

/// When the supplied voxel baker runs relative to triangle processing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoxelSchedule {
    /// Release the meshlet builder's scratch space before preparing voxels.
    Sequential,
    /// Allow both to run at once in a `parallel` build. The voxel callback
    /// still runs on the calling thread and is never called concurrently.
    /// Overlap needs a free worker. Both jobs finish even if one fails.
    /// If both fail, the triangle error takes precedence.
    Overlap,
}

impl VoxelSchedule {
    fn run<T: Send, U>(
        self,
        triangles: impl FnOnce() -> Result<T> + Send,
        voxels: impl FnOnce() -> Result<U>,
    ) -> Result<(T, U)> {
        #[cfg(feature = "parallel")]
        if self == Self::Overlap {
            let mut built = None;
            let fields = rayon::in_place_scope(|scope| {
                scope.spawn(|_| built = Some(triangles()));
                voxels()
            });
            return Ok((built.expect("scoped meshlet job joined")?, fields?));
        }
        Ok((triangles()?, voxels()?))
    }
}

impl CpuBaker {
    /// Build all requested LODs and voxel fields. Use [`ModelConfig::fingerprint`]
    /// with the identity of the source to label the result.
    pub fn bake(
        self,
        model: &SourceModel,
        plan: &ModelPlan,
        config: &ModelConfig,
        fingerprint: [u8; 16],
    ) -> Result<ModelFile> {
        self.bake_with_voxels(
            model,
            plan,
            config,
            fingerprint,
            VoxelSchedule::Sequential,
            |source, edges, settings| {
                let levels = source.levels(edges, settings)?;
                Ok(Voxels::new(fingerprint, levels)?)
            },
        )
    }

    /// Use a supplied voxel baker for each prepared part, keeping vertex
    /// indexing, meshlets and file construction on the CPU. Return all the
    /// requested levels, finest first, labelled with the model fingerprint.
    pub fn bake_with_voxels(
        self,
        model: &SourceModel,
        plan: &ModelPlan,
        config: &ModelConfig,
        fingerprint: [u8; 16],
        schedule: VoxelSchedule,
        mut bake_field: impl FnMut(&bake::Prepared, &[f32], bake::Settings) -> Result<Voxels>,
    ) -> Result<ModelFile> {
        ensure!(
            plan.parts.iter().all(|part| !part.placements.is_empty()),
            "a part has no placements"
        );
        let mut layout = ModelLayout::new(model.scene.clone(), plan.parts.clone(), config.clone())?;
        ensure!(
            model.meshes.len() == layout.scene.surfaces.len(),
            "wrong number of surface meshes"
        );
        for material in &layout.scene.materials {
            let name = material.name.as_deref().unwrap_or_default();
            ensure!(
                material.keep_uvs || !config.keep_uvs.contains(name),
                "reload material {name} with keep_uvs enabled"
            );
            ensure!(
                material.textures().all(|i| i < model.images.len()),
                "missing texture for material {name}"
            );
        }
        for (mesh, surface) in model.meshes.iter().zip(&layout.scene.surfaces) {
            ensure!(
                mesh.faces.len() == surface.triangles as usize && !mesh.faces.is_empty(),
                "surface triangle count mismatch"
            );
            ensure!(
                mesh.colors.len()
                    == if surface.vertex_colors {
                        mesh.vertices.len()
                    } else {
                        0
                    },
                "surface vertex colour count mismatch"
            );
        }
        let has_fields = layout.parts.iter().any(|p| p.policy.lod.own.voxlets());
        if has_fields {
            let means = model.finish_maps()?;
            for part in &mut layout.parts {
                part.set_palette(&layout.scene, &means)?;
            }
        }
        let schedule = if has_fields && !layout.lods.is_empty() {
            schedule
        } else {
            VoxelSchedule::Sequential
        };
        let (
            Triangles {
                vertices,
                colors,
                lods,
            },
            fields,
        ) = schedule.run(
            || self.triangles(model, &layout, config),
            || {
                let mut fields = Vec::with_capacity(layout.parts.len());
                for part in &layout.parts {
                    let policy = &part.policy;
                    if !policy.lod.own.voxlets() {
                        fields.push(None);
                        continue;
                    }
                    let prepared = part.source(model, config)?.prepare()?;
                    let settings = bake::Settings {
                        density: policy.density,
                        samples: config.voxlets.samples_per_axis,
                        seed: config.voxlets.seed,
                        opaque: policy.opaque,
                        keep_filled: policy.keep_filled,
                    };
                    let edges = config.widths(part.set.as_deref());
                    let voxels = bake_field(&prepared, &edges, settings)?;
                    ensure!(
                        voxels
                            .levels()
                            .iter()
                            .map(|l| l.grid().edge)
                            .eq(edges.iter().copied()),
                        "voxel baker returned the wrong level sizes"
                    );
                    fields.push(Some(StoredVoxels::new(&voxels, policy.compact)));
                }
                Ok(fields)
            },
        )?;
        let images = layout
            .used_textures()
            .into_iter()
            .enumerate()
            .map(|(i, used)| {
                used.then(|| {
                    let mut image = model.images[i].clone();
                    if layout.is_color(i) && !layout.is_masked(i) {
                        image.make_opaque();
                    }
                    image
                })
            })
            .collect();
        let images = crate::bake_textures(&mut layout, images)?;
        ModelFile::new(fingerprint, layout, vertices, colors, lods, fields, images)
    }

    fn triangles(
        self,
        model: &SourceModel,
        layout: &ModelLayout,
        config: &ModelConfig,
    ) -> Result<Triangles> {
        let mut inputs = BTreeMap::new();
        for lod in &layout.lods {
            if let std::collections::btree_map::Entry::Vacant(entry) = inputs.entry(lod.surface) {
                entry.insert(
                    Indexed::new(model, lod.surface)
                        .with_context(|| format!("indexing surface {}", lod.surface))?,
                );
            }
        }
        for neighbours in layout.neighbours() {
            lock_shared(&mut inputs, &neighbours);
        }
        let build = |lod: &ModelLod| {
            let input = &inputs[&lod.surface];
            let mut positions: Vec<_> = input
                .vertices
                .iter()
                .map(|v| v.position.to_array())
                .collect();
            let groups = self.build(input, lod, &config.meshlets, &mut positions)?;
            hierarchy::encode(self, input, lod.grow_to, groups, positions)
        };
        #[cfg(feature = "parallel")]
        let lods = layout.lods.par_iter();
        #[cfg(not(feature = "parallel"))]
        let lods = layout.lods.iter();
        let lods = lods
            .map(|lod| build(lod).with_context(|| format!("baking surface {}", lod.surface)))
            .collect::<Result<Vec<_>>>()?;
        let mut vertices = BTreeMap::new();
        let mut colors = BTreeMap::new();
        for (id, input) in inputs {
            let surface = &layout.scene.surfaces[id];
            let material = &layout.scene.materials[surface.material];
            vertices.insert(id, crate::PackedVertices::pack(material, &input.vertices)?);
            if !input.colors.is_empty() {
                colors.insert(
                    id,
                    input
                        .colors
                        .into_iter()
                        .map(crate::VertexColor::pack)
                        .collect::<Result<_>>()?,
                );
            }
        }

        Ok(Triangles {
            vertices,
            colors,
            lods,
        })
    }
}

struct Triangles {
    vertices: BTreeMap<usize, crate::PackedVertices>,
    colors: BTreeMap<usize, Vec<crate::VertexColor>>,
    lods: Vec<crate::file::FileLod>,
}

struct Indexed {
    vertices: Vec<Vertex>,
    colors: Vec<Vec3>,
    indices: Vec<u32>,
    locks: Vec<bool>,
}

fn bits(x: f32) -> u32 {
    if x == 0. { 0 } else { x.to_bits() }
}

impl Indexed {
    fn new(model: &SourceModel, id: usize) -> Result<Self> {
        let surface = &model.scene.surfaces[id];
        let material = &model.scene.materials[surface.material];
        let mesh = &model.meshes[id];
        ensure!(
            mesh.faces.len() <= i32::MAX as usize / 3,
            "too many triangle corners"
        );
        let mut index = HashMap::with_capacity(mesh.vertices.len().min(mesh.faces.len() * 3));
        // Repeated source indices have already passed validation and welding.
        let mut remap = vec![u32::MAX; mesh.vertices.len()];
        let mut vertices = vec![];
        let mut colors = vec![];
        let mut indices = Vec::with_capacity(mesh.faces.len() * 3);
        // Order by first use. Compare all retained attributes, including split
        // normals and UV seams. Signed zeros compare equal in gather.wesl.
        for &corner in mesh.faces.iter().flatten() {
            let id = remap
                .get_mut(corner as usize)
                .context("vertex outside surface")?;
            if *id != u32::MAX {
                indices.push(*id);
                continue;
            }
            let mut v = mesh.vertices[corner as usize];
            if !material.has_uvs() {
                v.uv = Default::default();
            }
            if !material.has_tangents() {
                v.tangent = Default::default();
            }
            let color = mesh
                .colors
                .get(corner as usize)
                .copied()
                .unwrap_or(Vec3::ONE);
            let floats = bytemuck::cast::<Vertex, [f32; 12]>(v);
            ensure!(
                floats.iter().all(|x| x.is_finite()) && bake::valid_color(color),
                "invalid vertex attributes"
            );
            let key = (floats.map(bits), color.to_array().map(bits));
            *id = *index.entry(key).or_insert_with(|| {
                let id = vertices.len() as u32;
                vertices.push(v);
                if surface.vertex_colors {
                    colors.push(color);
                }
                id
            });
            indices.push(*id);
        }
        Ok(Self {
            locks: vec![false; vertices.len()],
            vertices,
            colors,
            indices,
        })
    }
}

fn lock_shared(inputs: &mut BTreeMap<usize, Indexed>, neighbours: &[usize]) {
    let key = |v: &Vertex| v.position.to_array().map(bits);
    let mut owners = HashMap::new();
    for &id in neighbours {
        for v in &inputs[&id].vertices {
            let owner = owners.entry(key(v)).or_insert(id);
            if *owner != id {
                *owner = usize::MAX;
            }
        }
    }
    for id in neighbours {
        let input = inputs.get_mut(id).unwrap();
        for (lock, v) in input.locks.iter_mut().zip(&input.vertices) {
            *lock = owners[&key(v)] == usize::MAX;
        }
    }
}
