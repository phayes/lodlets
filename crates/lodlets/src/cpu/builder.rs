//! Both cluster LOD implementations receive the same indexed attributes and locks.
use super::*;
use crate::MeshletSettings;
use meshoptimizer_rs::{self as mo, clusterlod as clod};

pub(super) struct Cluster {
    pub source: u32,
    pub area: f64,
    pub indices: Vec<u32>,
}

pub(super) struct Group {
    pub level: u32,
    pub error: f32,
    pub clusters: Vec<Cluster>,
}

impl CpuBaker {
    pub(super) fn build(
        self,
        input: &Indexed,
        lod: &ModelLod,
        limits: &MeshletSettings,
        positions: &mut [[f32; 3]],
    ) -> Result<Vec<Group>> {
        let mut weights = vec![lod.normal_weight; 3];
        weights.extend([lod.uv_weight; 2]);
        if !input.colors.is_empty() {
            weights.extend([lod.color_weight; 3]);
        }
        let width = weights.len();
        let mut attributes = Vec::with_capacity(positions.len() * width);
        for (i, v) in input.vertices.iter().enumerate() {
            attributes.extend(v.normal.to_array());
            attributes.extend(v.uv.to_array());
            if let Some(c) = input.colors.get(i) {
                attributes.extend(c.to_array());
            }
        }

        // The default config constructor requires at least four triangles.
        // The clusterizer itself accepts smaller limits.
        let triangles = limits.max_triangles as usize;
        let vertices = limits.max_vertices as usize;
        let partition = limits.group_size as usize;
        #[cfg(feature = "native-meshopt")]
        if self == Self::Native {
            use meshopt::SimplifyVertex;
            let locks: Vec<_> = input
                .locks
                .iter()
                .map(|&lock| {
                    if lock {
                        SimplifyVertex::Lock
                    } else {
                        SimplifyVertex::None
                    }
                })
                .collect();
            let adapter = meshopt::VertexDataAdapter::new(bytemuck::cast_slice(positions), 12, 0)?;
            let mut mesh = meshopt::ClodMesh::new(&input.indices, &adapter);
            mesh.vertex_attributes = &attributes;
            mesh.vertex_attributes_stride = width * size_of::<f32>();
            mesh.attribute_weights = &weights;
            mesh.vertex_lock = Some(&locks);
            let mut cfg = meshopt::clod_default_config(128);
            cfg.max_vertices = vertices;
            cfg.min_triangles = triangles.min(42);
            cfg.max_triangles = triangles;
            cfg.partition_size = partition;
            cfg.simplify_permissive = false;
            cfg.simplify_fallback_permissive = true;
            cfg.simplify_fallback_sloppy = false;
            cfg.simplify_dilate_borders = false;
            let mut groups = vec![];
            meshopt::clod_build(cfg, &mesh, |g, clusters| {
                let id = groups.len() as i32;
                groups.push(Group {
                    level: g.depth as u32,
                    error: g.simplified.error,
                    clusters: clusters
                        .iter()
                        .map(|c| Cluster {
                            source: c.refined as u32,
                            area: 0.,
                            indices: c.indices.to_vec(),
                        })
                        .collect(),
                });
                id
            });
            return Ok(groups);
        }

        let mut cfg = clod::default_config(128)?;
        cfg.max_vertices = vertices;
        cfg.min_triangles = triangles.min(42);
        cfg.max_triangles = triangles;
        cfg.partition_size = partition;
        cfg.simplify_permissive = false;
        cfg.simplify_fallback_permissive = true;
        cfg.simplify_fallback_sloppy = false;
        cfg.simplify_dilate_borders = false;
        let locks: Vec<_> = input
            .locks
            .iter()
            .map(|&lock| {
                if lock {
                    mo::VertexFlags::LOCK
                } else {
                    mo::VertexFlags::EMPTY
                }
            })
            .collect();
        let attrs =
            mo::Attributes::from_interleaved(&attributes, positions.len(), width, width, 0)?;
        let mesh = clod::Mesh {
            indices: &input.indices,
            positions,
            attributes: Some(attrs),
            vertex_lock: Some(&locks),
            attribute_weights: &weights,
            attribute_protect_mask: 0,
        };
        let groups = match self {
            #[cfg(feature = "parallel")]
            Self::RustParallel => {
                // Finite limits force meshoptimizer-rs to use its serial loop.
                let mut workspace = mo::Workspace::new(mo::Limits {
                    max_bytes: usize::MAX,
                    max_work: u64::MAX,
                });
                clod::build_parallel(cfg, mesh, &mut workspace)?
            }
            _ => clod::build(cfg, mesh, &mut mo::Workspace::default())?,
        };
        Ok(groups
            .into_iter()
            .map(|g| Group {
                level: g.group.depth as u32,
                error: g.group.simplified.error,
                clusters: g
                    .clusters
                    .into_iter()
                    .map(|c| Cluster {
                        source: c.refined as u32,
                        area: 0.,
                        indices: c.indices,
                    })
                    .collect(),
            })
            .collect())
    }
}
