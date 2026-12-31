use super::*;
#[cfg(feature = "gpu")]
mod device;
mod locality;
#[cfg(test)]
mod tests;
use crate::{processing::OwnedBytes, Limits, Usage};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Builds independent runs of initial meshlets before grouping the entire
/// surface. Triangle order affects the initial cut. Runs and group identifiers
/// have the same order for any number of workers.
#[derive(Debug)]
pub struct BatchBuilder {
    triangles: usize,
    #[cfg(feature = "gpu")]
    device: Option<device::Device>,
}

impl Default for BatchBuilder {
    fn default() -> Self {
        Self {
            triangles: 8192,
            #[cfg(feature = "gpu")]
            device: None,
        }
    }
}

struct Run {
    clusters: Vec<Pending>,
    indices: Vec<u32>,
}

impl OwnedBytes for Run {
    fn owned_bytes(&self) -> Result<usize, Error> {
        self.clusters
            .owned_bytes()?
            .checked_add(self.indices.owned_bytes()?)
            .ok_or(Error::SizeOverflow)
    }
}

/// Divide the remaining budget across a wave. An empty slot requests a
/// serial retry with the remaining global budget, including the cost of
/// the first attempt. Other failures abort the wave.
pub(super) fn jobs<T: Send + OwnedBytes>(
    count: usize,
    ctx: &mut Context<'_>,
    build: impl Fn(usize, Limits, &mut Usage) -> Result<T, Error> + Sync,
) -> Result<Vec<Option<T>>, Error> {
    let mut slots = ctx.alloc::<Option<T>>(count)?;
    let mut usage = ctx.alloc::<Usage>(count)?;
    let remaining = ctx.remaining_limits()?;
    let limits = Limits {
        max_bytes: remaining.max_bytes / count,
        max_work: remaining.max_work / count as u64,
    };
    #[cfg(feature = "parallel")]
    let tasks = slots.par_iter_mut().zip(usage.par_iter_mut());
    #[cfg(not(feature = "parallel"))]
    let tasks = slots.iter_mut().zip(&mut usage);
    let status = tasks
        .enumerate()
        .try_for_each(|(i, (slot, used))| -> Result<(), Error> {
            match build(i, limits, used) {
                Ok(item) => *slot = Some(item),
                Err(Error::LimitExceeded) if count > 1 => (),
                Err(e) => return Err(e),
            }
            Ok(())
        });
    let mut peak = 0usize;
    let mut work = 0u64;
    for used in &usage {
        peak = peak.checked_add(used.bytes).ok_or(Error::SizeOverflow)?;
        work = work.checked_add(used.work).ok_or(Error::SizeOverflow)?;
    }
    let mut live = 0usize;
    for item in slots.iter().flatten() {
        live = live
            .checked_add(item.owned_bytes()?)
            .ok_or(Error::SizeOverflow)?;
    }
    ctx.absorb(peak, work, live)?;
    ctx.free(usage)?;
    status?;
    Ok(slots)
}

impl BatchBuilder {
    /// Use a shared native device and its queue to spatially sort and cluster
    /// disordered surfaces with at least 524,288 triangles, at most 128 vertices per
    /// cluster and at most 384 MiB of device buffers. Unsupported inputs
    /// or device limits select CPU batches. A failed submission or readback
    /// disables GPU grouping on this builder and redoes the sort on the CPU.
    /// Malformed GPU data returns `Error::Device`.
    /// The first eligible surface compiles the device pipelines. Each later
    /// surface reuses them. Use a worker thread because build waits for readback.
    #[cfg(feature = "gpu")]
    pub fn with_gpu(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        Self {
            device: Some(device::Device::new(device, queue)),
            ..Self::default()
        }
    }

    /// Whether this builder has a device that can accept another sort.
    /// Waits for any active readback. Input limits can still select the CPU.
    #[cfg(feature = "gpu")]
    pub fn gpu_available(&self) -> bool {
        self.device.as_ref().is_some_and(device::Device::available)
    }

    /// Build triangle clusters from an indexed surface. With `parallel`, the
    /// current Rayon pool runs independent batches. Surfaces below 65,536
    /// triangles and builds requesting `cluster_spatial` keep the original
    /// first pass. Simplification still operates on the entire surface.
    pub fn build(
        &self,
        config: Config,
        mesh: Mesh<'_>,
        workspace: &mut Workspace,
    ) -> Result<Vec<GroupOutput>, Error> {
        build_mode(true, config, mesh.into(), workspace, Some(self))
            .map(|groups| groups.into_iter().map(Into::into).collect())
    }

    pub(super) fn start(
        &self,
        indices: &[u32],
        p: Positions<'_>,
        c: Config,
        ctx: &mut Context<'_>,
    ) -> Result<Option<Initial<'_>>, Error> {
        if c.cluster_spatial || indices.len() < 65_536 * 3 {
            return Ok(None);
        }
        let order = locality::classify(indices, p, ctx)?;
        #[cfg(feature = "gpu")]
        let readback = match (&self.device, p.packed_values()) {
            (Some(device), Some(positions)) if ctx.moderate && order.needs_sort() => device
                .submit(
                    indices,
                    positions,
                    c,
                    order == locality::Order::ByVertex,
                    ctx,
                )?,
            _ => None,
        };
        Ok(Some(Initial {
            builder: self,
            order,
            #[cfg(feature = "gpu")]
            readback,
        }))
    }
}

pub(super) struct Initial<'a> {
    builder: &'a BatchBuilder,
    order: locality::Order,
    #[cfg(feature = "gpu")]
    readback: Option<device::Readback<'a>>,
}

impl Initial<'_> {
    pub(super) fn finish(
        self,
        indices: &[u32],
        p: Positions<'_>,
        c: Config,
        moderate: bool,
        ctx: &mut Context<'_>,
    ) -> Result<(Vec<Pending>, Vec<u32>, bool), Error> {
        use locality::Order;
        let order = self.order;
        #[cfg(not(feature = "gpu"))]
        let tags: Option<Vec<u32>> = None;
        #[cfg(feature = "gpu")]
        let tags = self.readback.map(|r| r.finish(ctx)).transpose()?.flatten();
        #[cfg(feature = "profile")]
        if std::env::var_os("MESHOPT_PROFILE").is_some() {
            eprintln!(
                "initial {} {order:?} gpu={}",
                indices.len() / 3,
                tags.is_some()
            );
        }
        let sorted = if order.needs_sort() && tags.is_none() {
            Some(if order == Order::ByVertex {
                sort_by_vertex(indices, p.len(), ctx)?
            } else {
                ctx.child(|ws| crate::spatial_sort_triangles(indices, p, ws))?
            })
        } else {
            None
        };
        let indices = sorted.as_deref().unwrap_or(indices);
        let mut clusters = Vec::new();
        let mut idx = Vec::new();
        ctx.grow(&mut idx, indices.len())?;
        // A wave caps outstanding work independently of surface size.
        let batch_count = (ctx.remaining_limits()?.max_bytes / (4 << 20)).clamp(1, 32);
        let size = 3 * self.builder.triangles;
        for (_wave_id, wave) in indices.chunks(size * batch_count).enumerate() {
            let count = wave.len().div_ceil(size);
            let build = |id: usize, worker: &mut Context<'_>| -> Result<Run, Error> {
                let input = &wave[id * size..wave.len().min((id + 1) * size)];
                let (mut clusters, indices) = match order {
                    Order::Local => clusterize(input, p, c, -1, moderate, worker)?,
                    #[cfg(feature = "gpu")]
                    Order::ByVertex | Order::Scattered if tags.is_some() => {
                        let tags = tags.as_ref().ok_or(Error::Device)?;
                        let start = (_wave_id * batch_count + id) * self.builder.triangles;
                        device::decode(&tags[start..start + input.len() / 3], indices, c, worker)?
                    }
                    _ => scan(input, c, worker)?,
                };
                initial_bounds(&mut clusters, &indices, p, moderate, worker)?;
                Ok(Run { clusters, indices })
            };
            let mut slots = jobs(count, ctx, |id, limits, usage| {
                let mut ws = Workspace::new(limits);
                let result = build(id, &mut Context::new(&mut ws)?);
                *usage = ws.usage();
                result
            })?;
            let length = slots.iter().flatten().map(|run| run.clusters.len()).sum();
            ctx.grow(&mut clusters, length)?;
            for (id, slot) in slots.iter_mut().enumerate() {
                let mut run = match slot.take() {
                    Some(run) => run,
                    None => build(id, ctx)?,
                };
                ctx.grow(&mut clusters, run.clusters.len())?;
                for cl in &mut run.clusters {
                    cl.offset += idx.len();
                }
                clusters.extend_from_slice(&run.clusters);
                idx.extend_from_slice(&run.indices);
                ctx.free(run.clusters)?;
                ctx.free(run.indices)?;
            }
            ctx.free(slots)?;
        }
        if let Some(sorted) = sorted {
            ctx.free(sorted)?;
        }
        if let Some(tags) = tags {
            ctx.free(tags)?;
        }
        Ok((
            clusters,
            idx,
            order != Order::Local && !c.simplify_dilate_borders,
        ))
    }
}

pub(super) fn parents(
    indices: &[u32],
    p: Positions<'_>,
    c: Config,
    refined: i32,
    moderate: bool,
    rescan: bool,
    ctx: &mut Context<'_>,
) -> Result<(Vec<Pending>, Vec<u32>), Error> {
    if !rescan || indices.is_empty() {
        return clusterize(indices, p, c, refined, moderate, ctx);
    }
    let (mut clusters, idx) = scan(indices, c, ctx)?;
    for cl in &mut clusters {
        cl.refined = refined;
    }
    Ok((clusters, idx))
}

/// Consecutive triangles already occupy a small region. Keep the source
/// vertex order and stop a run at either meshlet capacity.
fn scan(
    input: &[u32],
    c: Config,
    ctx: &mut Context<'_>,
) -> Result<(Vec<Pending>, Vec<u32>), Error> {
    let mut pending = Vec::new();
    let mut lookup = [u32::MAX; 512];
    let mut first = 0;
    let mut vertices = 0usize;
    let minimum = (c.max_vertices / 3).min(c.max_triangles);
    ctx.grow(&mut pending, (input.len() / 3).div_ceil(minimum))?;
    ctx.tick(input.len())?;
    // At most 256 occupied slots plus three trial vertices. Charge extra
    // probes per face, including retries when a run fills.
    for (i, face) in input.as_chunks::<3>().0.iter().enumerate() {
        let mut probes = 0;
        let mut insert = |lookup: &mut [u32; 512]| {
            let mut extra = 0;
            for &v in face {
                let mut slot = (v.wrapping_mul(0x9e3779b9) >> 23) as usize;
                while lookup[slot] != v && lookup[slot] != u32::MAX {
                    slot = (slot + 1) & 511;
                    probes += 1;
                }
                if lookup[slot] != v {
                    lookup[slot] = v;
                    extra += 1;
                }
            }
            extra
        };
        let mut extra = insert(&mut lookup);
        if vertices + extra > c.max_vertices || i - first == c.max_triangles {
            pending.push(Pending {
                vertices,
                offset: first * 3,
                count: (i - first) * 3,
                refined: -1,
                bounds: LodBounds::default(),
            });
            first = i;
            vertices = 0;
            lookup.fill(u32::MAX);
            extra = insert(&mut lookup);
        }
        ctx.tick(probes)?;
        vertices += extra;
    }
    pending.push(Pending {
        vertices,
        offset: first * 3,
        count: input.len() - first * 3,
        refined: -1,
        bounds: LodBounds::default(),
    });
    Ok((pending, ctx.copy(input)?))
}

// The graph and the boundary test need the same list of distinct welded
// vertices. Build it once in cluster order before reordering any clusters.
pub(super) fn partition(
    clusters: &[Pending],
    indices: &[u32],
    remap: &[u32],
    locks: &mut [support::VertexFlags],
    mesh: &MeshGeneric<'_>,
    c: Config,
    ctx: &mut Context<'_>,
) -> Result<crate::Partitions, Error> {
    if clusters.len() > i32::MAX as usize || indices.len() > u32::MAX as usize {
        return Err(Error::SizeOverflow);
    }
    let moderate = ctx.moderate;
    ctx.child(|workspace| {
        let mut child = Context::new(workspace)?;
        child.moderate = moderate;
        child.large_memo();
        let mut owner = child.filled(remap.len(), u32::MAX)?;
        let mut offsets = child.alloc::<u32>(clusters.len() + 1)?;
        let mut filtered = Vec::new();
        let bound = clusters.iter().map(|cl| cl.vertices).sum();
        child.grow(&mut filtered, bound)?;
        for (i, cl) in clusters.iter().enumerate() {
            child.tick(cl.count)?;
            for &v in &indices[cl.offset..cl.offset + cl.count] {
                let r = remap[v as usize];
                let tag = &mut owner[r as usize];
                if *tag != i as u32 {
                    *tag = i as u32;
                    if filtered.len() == bound {
                        return Err(Error::InvalidLayout);
                    }
                    filtered.push(r);
                }
            }
            offsets[i + 1] = filtered.len() as u32;
        }
        let mut assignments = child.alloc::<u32>(clusters.len())?;
        let limit = c
            .partition_size
            .checked_add(c.partition_size / 3)
            .ok_or(Error::SizeOverflow)?;
        let count = crate::partition::partition_unique(
            &mut assignments,
            &filtered,
            &offsets,
            None,
            remap.len(),
            c.partition_spatial
                .then(|| Positions::from_packed(mesh.positions)),
            c.partition_size,
            limit,
            &mut child,
        )?;
        child.tick(locks.len())?;
        child.tick(filtered.len())?;
        owner.fill(u32::MAX);
        for v in locks.iter_mut() {
            *v.boundary_bits_mut() &= 2;
        }
        for (&group, pair) in assignments.iter().zip(offsets.windows(2)) {
            for &v in &filtered[pair[0] as usize..pair[1] as usize] {
                let prev = &mut owner[v as usize];
                if *prev != group && *prev != u32::MAX {
                    *locks[v as usize].boundary_bits_mut() |= 1;
                }
                *prev = group;
            }
        }
        propagate_locks(locks, remap, mesh.vertex_lock);
        Ok(crate::Partitions { assignments, count })
    })
}

// Stable counting sort by the smallest vertex of each face. The caller
// bounds the number of buckets by the input length.
fn sort_by_vertex(indices: &[u32], n: usize, ctx: &mut Context<'_>) -> Result<Vec<u32>, Error> {
    let mut offsets = ctx.alloc::<u32>(n)?;
    let mut output = ctx.alloc::<u32>(indices.len())?;
    let key = |t: &[u32; 3]| t[0].min(t[1]).min(t[2]) as usize;
    let faces = indices.as_chunks::<3>().0;
    ctx.tick(n)?;
    ctx.tick(indices.len())?;
    for t in faces {
        offsets[key(t)] += 1;
    }
    let mut sum = 0;
    for offset in &mut offsets {
        let count = *offset;
        *offset = sum;
        sum += count;
    }
    let target = output.as_chunks_mut::<3>().0;
    for t in faces {
        let write = &mut offsets[key(t)];
        target[*write as usize] = *t;
        *write += 1;
    }
    ctx.free(offsets)?;
    Ok(output)
}
