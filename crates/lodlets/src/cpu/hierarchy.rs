//! Convert cluster LOD output to the tables used for both selection and drawing.
use super::{builder::Group, *};
use crate::file::{FileLod, meshlets::*};
use bytemuck::Zeroable;
use meshoptimizer_rs as mo;

pub(super) fn encode(
    baker: CpuBaker,
    input: &Indexed,
    grow: f32,
    mut groups: Vec<Group>,
    mut positions: Vec<[f32; 3]>,
) -> Result<FileLod> {
    ensure!(!groups.is_empty(), "no meshlets produced");
    let mut result = FileLod {
        hierarchy: MeshletHierarchy::default(),
        table: vec![],
        stream: vec![],
        grown: vec![],
    };
    let stats = growth::measure(input, &mut groups, grow, &mut positions, &mut result.grown)?;
    // Growth is complete. Cache validation of this immutable surface once.
    let bounds_positions = mo::BoundsPositions::new(mo::Positions::from_packed(&positions));
    let h = &mut result.hierarchy;
    let mut first_vertex = 0u32;
    let mut first_triangle = 0u32;
    let mut workspace = mo::Workspace::default();
    // Encode independent groups in bounded batches. Source group bounds and
    // stream offsets still accumulate in refinement order.
    const BATCH: usize = 256;
    for (batch, chunk) in groups.chunks(BATCH).enumerate() {
        let encode_group = |workspace: &mut mo::Workspace, group: &Group| {
            group
                .clusters
                .iter()
                .map(|c| encode_cluster(baker, c, &positions, bounds_positions, workspace))
                .collect::<Result<Vec<_>>>()
        };
        let mut sequential = || {
            chunk
                .iter()
                .map(|group| encode_group(&mut workspace, group))
                .collect::<Result<Vec<_>>>()
        };
        #[cfg(feature = "parallel")]
        let encoded = if matches!(baker, CpuBaker::RustParallel | CpuBaker::Batched(_))
            && chunk.len() >= 16
        {
            chunk
                .par_iter()
                .map_init(mo::Workspace::default, encode_group)
                .collect::<Result<Vec<_>>>()?
        } else {
            sequential()?
        };
        #[cfg(not(feature = "parallel"))]
        let encoded = sequential()?;
        for (index, (g, encoded)) in chunk.iter().zip(encoded).enumerate() {
            let id = batch * BATCH + index;
            let stat = &stats[id];
            let first_meshlet = u32::try_from(h.meshlets.len())?;
            let meshlet_count = u32::try_from(g.clusters.len())?;
            // Both cuts are measured against the unexpanded surface. Account
            // for movement even when a replacement stops growing.
            let mut error = g.error + stat.moved.max(stat.inherited);
            let mut spheres = Vec::with_capacity(2 * g.clusters.len());
            for (
                c,
                Encoded {
                    bounds,
                    vertex_count,
                    triangle_count,
                    bytes,
                },
            ) in g.clusters.iter().zip(encoded)
            {
                let sphere = bounds.sphere;
                spheres.push(sphere);
                if c.source != u32::MAX {
                    let source = &h.groups[c.source as usize];
                    spheres.push(source.sphere);
                    error = error.max(raise(source.error));
                }
                h.bounds.push(bounds);
                h.meshlets.push(Meshlet {
                    first_vertex,
                    vertex_count,
                    first_triangle,
                    triangle_count,
                    group: id as u32,
                    source: c.source,
                });
                first_vertex = first_vertex
                    .checked_add(vertex_count)
                    .context("too many meshlet vertices")?;
                first_triangle = first_triangle
                    .checked_add(triangle_count)
                    .context("too many meshlet triangles")?;
                let word = result.stream.len();
                result.table.push(EncodedMeshlet {
                    first_word: u32::try_from(word)?,
                    bytes: u32::try_from(bytes.len())?,
                    vertex_count,
                    triangle_count,
                });
                result.stream.resize(word + bytes.len().div_ceil(4), 0);
                bytemuck::cast_slice_mut(&mut result.stream[word..])[..bytes.len()]
                    .copy_from_slice(&bytes);
            }
            let status = if stat.replaced {
                MeshletGroupStatus::Simplified
            } else if meshlet_count == 1 {
                MeshletGroupStatus::Root
            } else {
                MeshletGroupStatus::Stalled
            };
            let mut group = with_status(status);
            group.error = if stat.replaced { error } else { f32::MAX };
            group.sphere = enclose(&spheres);
            group.first_meshlet = first_meshlet;
            group.meshlet_count = meshlet_count;
            group.level = g.level;
            group.kept = stat.kept;
            group.area_left = stat.area_left;
            h.groups.push(group);
        }
    }
    h.nodes.push(MeshletNode::zeroed());
    tree(&mut h.nodes, 0, &h.groups, 0);
    Ok(result)
}

struct Encoded {
    bounds: MeshletBounds,
    vertex_count: u32,
    triangle_count: u32,
    bytes: Vec<u8>,
}

fn encode_cluster(
    baker: CpuBaker,
    c: &builder::Cluster,
    positions: &[[f32; 3]],
    bounds_positions: mo::BoundsPositions<'_>,
    workspace: &mut mo::Workspace,
) -> Result<Encoded> {
    let (vertices, triangles, bytes) = encode_list(baker, &c.indices, workspace)?;
    let vertex_count = vertices.len() as u32;
    let triangle_count = (triangles.len() / 3) as u32;
    let b = mo::compute_meshlet_bounds_with_positions(
        &vertices,
        &triangles,
        bounds_positions,
        workspace,
    )?;
    let mut low = Vec3::INFINITY;
    let mut high = Vec3::NEG_INFINITY;
    let center = Vec3::from(b.center);
    let mut radius = b.radius;
    for &v in &vertices {
        let p = Vec3::from(positions[v as usize]);
        low = low.min(p);
        high = high.max(p);
        // Include vertices used only by degenerate faces, too.
        radius = radius.max(p.distance(center));
    }
    let sphere = center.extend(radius.next_up()).to_array();
    let bounds = MeshletBounds {
        sphere,
        cone: Vec3::from(b.cone_axis).extend(b.cone_cutoff).to_array(),
        low: low.to_array(),
        high: high.extend(0.).to_array(),
        area: c.area as f32,
    };
    Ok(Encoded {
        bounds,
        vertex_count,
        triangle_count,
        bytes,
    })
}

fn encode_list(
    _baker: CpuBaker,
    indices: &[u32],
    workspace: &mut mo::Workspace,
) -> Result<(Vec<u32>, Vec<u8>, Vec<u8>)> {
    #[cfg(feature = "native-meshopt")]
    if matches!(_baker, CpuBaker::Native) {
        let (vertices, triangles) = meshopt::clod_local_indices(indices);
        let bytes = meshopt::encode_meshlet(meshopt::Meshlet {
            vertices: &vertices,
            triangles: &triangles,
        })?;
        return Ok((vertices, triangles, bytes));
    }
    let local = mo::clusterlod::local_indices(indices, workspace)?;
    let bytes = mo::codec::encode_meshlet(&local.vertices, &local.triangles, workspace)?;
    Ok((local.vertices, local.triangles, bytes))
}

// Pecania exposes the POD file layout and the status getter, but no constructor.
// Keep the private status word here and check its location against the adjacent field.
fn with_status(status: MeshletGroupStatus) -> MeshletGroup {
    const {
        assert!(std::mem::offset_of!(MeshletGroup, area_left) == 40);
    }
    let mut words = [0u32; 12];
    words[9] = status as u32;
    let group: MeshletGroup = bytemuck::cast(words);
    assert_eq!(group.status(), status);
    group
}

fn raise(x: f32) -> f32 {
    (x * (1. + 1. / 65536.)).next_up().min(f32::MAX)
}

fn enclose(spheres: &[[f32; 4]]) -> [f32; 4] {
    let mut low = Vec3::INFINITY;
    let mut high = Vec3::NEG_INFINITY;
    for &[x, y, z, r] in spheres {
        let p = Vec3::new(x, y, z);
        low = low.min(p - r);
        high = high.max(p + r);
    }
    let center = low * 0.5 + high * 0.5;
    let radius = spheres
        .iter()
        .map(|&[x, y, z, r]| {
            center.as_dvec3().distance(Vec3::new(x, y, z).as_dvec3()) + f64::from(r)
        })
        .fold(0., f64::max);
    center.extend(raise(radius as f32)).to_array()
}

// Reserve siblings together before descending so child ranges are contiguous.
fn tree(nodes: &mut Vec<MeshletNode>, at: usize, groups: &[MeshletGroup], base: u32) {
    if groups.len() == 1 {
        let g = groups[0];
        nodes[at] = MeshletNode {
            sphere: g.sphere,
            error: g.error,
            first_child: 0,
            child_count: 0,
            group: base,
        };
        return;
    }
    let size = groups.len().div_ceil(8);
    let first = nodes.len();
    let count = groups.len().div_ceil(size);
    nodes.resize(first + count, MeshletNode::zeroed());
    let mut spheres = [[0.; 4]; 8];
    let mut error = 0f32;
    for (i, chunk) in groups.chunks(size).enumerate() {
        tree(nodes, first + i, chunk, base + (i * size) as u32);
        spheres[i] = nodes[first + i].sphere;
        error = error.max(nodes[first + i].error);
    }
    nodes[at] = MeshletNode {
        sphere: enclose(&spheres[..count]),
        error: raise(error),
        first_child: first as u32,
        child_count: count as u32,
        group: u32::MAX,
    };
}
