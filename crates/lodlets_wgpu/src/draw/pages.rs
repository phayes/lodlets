//! Upload and relocate complete meshlet groups in a shared per-model buffer.
use super::{
    gpu::binding_limit,
    streamer::Stats,
    textures::Appearance,
    voxels::{Reserved, Want},
};
use crate::{GpuModel, meshlets::MeshletTables};
use anyhow::{Result, ensure};
use lodlets::file::{
    TrianglePage,
    meshlets::{Meshlet, MeshletGroup},
};
use std::sync::{
    Arc, Mutex, PoisonError,
    atomic::{AtomicU64, Ordering},
};
use wgpu::{self as w, BufferUsages as U, util::DeviceExt};

#[derive(Clone)]
pub(crate) struct Feedback {
    pub buffer: w::Buffer,
    pub id: u64,
    pub first: usize,
}
impl Feedback {
    pub(super) fn new(
        device: &w::Device,
        count: usize,
        id: u64,
        first: usize,
    ) -> Result<Option<Self>> {
        if count == 0 {
            return Ok(None);
        }
        let size = count as u64 * 12;
        ensure!(size <= binding_limit(device), "too many geometry pages");
        let buffer = device.create_buffer(&w::BufferDescriptor {
            label: Some("LODlets requests"),
            size,
            usage: U::STORAGE | U::COPY_SRC | U::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Some(Self { buffer, id, first }))
    }
    pub(super) fn collect(
        &self,
        words: &[u32],
        requests: &mut Vec<Want>,
        shadows: &mut crate::voxels::streamer::ShadowPages,
    ) -> u64 {
        let mut layers = 0;
        for (index, &[rank, lo, hi]) in words.as_chunks::<3>().0.iter().enumerate() {
            let mask = u64::from(lo) | (u64::from(hi) << 32);
            layers |= mask;
            if mask != 0 {
                shadows.record(mask, (self.id, self.first + index), rank);
            }
            if rank == 0 {
                continue;
            }
            requests.push(Want {
                model: self.id,
                part: self.first + index,
                level: (!rank) as usize,
            });
        }
        layers
    }
}

struct Shape {
    meshlets: Vec<Meshlet>,
    /// Group to page.
    owner: Vec<usize>,
    pages: std::ops::Range<usize>,
}
struct Mesh {
    shape: usize,
    groups: Vec<MeshletGroup>,
}

pub(crate) struct Geometry {
    pub feedback: Feedback,
    pub pages: Vec<Arc<TrianglePage>>,
    limit: u64,
    /// Maximum bytes of non-root pages, excluding slack for a moving working set.
    pub capacity: u64,
    pub pinned: u64,
    blocks: u32,
    shapes: Vec<Shape>,
    meshes: Vec<Mesh>,
    formats: Vec<u32>,
    appearance: Arc<Appearance>,
    version: AtomicU64,
    current: Mutex<Arena>,
}
struct Slot {
    /// A new page waiting for its first copy, or its current offset in bytes.
    place: Place,
    _reserved: Option<Reserved>,
}
enum Place {
    Incoming(w::Buffer),
    Ready(u64),
}
struct Arena {
    buffer: Option<w::Buffer>,
    slots: Vec<Option<Slot>>,
    visible: Vec<bool>,
    dirty: bool,
}

/// Return offsets for new pages, reusing the smallest gap that fits each one.
/// None means the arena needs to be repacked or resized.
fn fit_pages(
    directory: u64,
    capacity: u64,
    mut live: Vec<(u64, u64)>,
    mut incoming: Vec<(u64, usize)>,
    count: usize,
) -> Option<Vec<u64>> {
    use std::collections::BTreeSet;
    live.sort_unstable();
    let mut gaps = BTreeSet::new();
    let mut end = directory;
    for (offset, bytes) in live.into_iter().chain([(capacity, 0)]) {
        debug_assert!(offset >= end);
        if offset > end {
            gaps.insert((offset - end, end));
        }
        end = offset + bytes;
    }
    let mut places = vec![0; count];
    incoming.sort_unstable();
    for (bytes, index) in incoming.into_iter().rev() {
        let &(len, start) = gaps.range((bytes, 0)..).next()?;
        gaps.remove(&(len, start));
        places[index] = start;
        if len > bytes {
            gaps.insert((len - bytes, start + bytes));
        }
    }
    Some(places)
}

impl Geometry {
    pub(super) fn new(
        feedback: Feedback,
        model: &GpuModel,
        pages: &[TrianglePage],
        appearance: Arc<Appearance>,
    ) -> Result<Arc<Self>> {
        let device = &appearance.device;
        let mut shapes = vec![];
        let mut first = 0;
        for (i, lod) in model.lods.iter().enumerate() {
            let hierarchy = &lod.meshlets.hierarchy;
            let mut owner = vec![0; hierarchy.groups.len()];
            let start = first;
            while first < pages.len() && pages[first].lod == i {
                owner[pages[first].groups.clone()].fill(first);
                first += 1;
            }
            shapes.push(Shape {
                meshlets: hierarchy.meshlets.clone(),
                owner,
                pages: start..first,
            });
        }
        let mut formats = vec![];
        let meshes = model
            .layout
            .meshes
            .iter()
            .map(|mesh| {
                let lod = &model.lods[mesh.lod];
                formats.push(lod.format.header());
                let mut groups =
                    MeshletTables::from_valid(&lod.meshlets.hierarchy, mesh.keep_area).groups;
                for (g, &index) in groups.iter_mut().zip(&shapes[mesh.lod].owner) {
                    // The selector uses this word only for page feedback. Zero skips the atomic.
                    g.level = if pages[index].pinned {
                        0
                    } else {
                        index as u32 + 1
                    };
                }
                Mesh {
                    shape: mesh.lod,
                    groups,
                }
            })
            .collect();
        let limit = binding_limit(device).min(u64::from(u32::MAX) * 4);
        let blocks = pages.last().unwrap().blocks().end;
        let pinned = 4 * u64::from(blocks)
            + pages
                .iter()
                .filter(|p| p.pinned)
                .map(TrianglePage::gpu_bytes)
                .sum::<u64>();
        ensure!(
            pinned <= limit,
            "coarse triangles exceed the device's storage binding limit"
        );
        // When the model can never fit in one binding, leave space to absorb changes
        // in page sizes as the camera moves. Always allow any page that fits on its own.
        let available = limit - pinned;
        let extra = pages
            .iter()
            .filter(|p| !p.pinned)
            .map(TrianglePage::gpu_bytes);
        let capacity = if extra.clone().sum::<u64>() > available {
            let largest = extra.filter(|&size| size <= available).max().unwrap_or(0);
            (available - available / 8).max(largest)
        } else {
            available
        };
        let mut slots = Vec::with_capacity(pages.len());
        for page in pages {
            slots.push(page.resident()?.map(|data| {
                let buffer = device.create_buffer_init(&w::util::BufferInitDescriptor {
                    label: Some("LODlets coarse page"),
                    usage: U::COPY_SRC,
                    contents: bytemuck::cast_slice(&data.words),
                });
                Slot {
                    place: Place::Incoming(buffer),
                    _reserved: None,
                }
            }));
        }
        let current = Mutex::new(Arena {
            buffer: None,
            slots,
            visible: vec![false; pages.len()],
            dirty: true,
        });
        let result = Arc::new(Self {
            feedback,
            shapes,
            meshes,
            formats,
            limit,
            capacity,
            pinned,
            blocks,
            appearance,
            pages: pages.iter().cloned().map(Arc::new).collect(),
            version: AtomicU64::new(0),
            current,
        });
        result.flush(&mut Stats::default());
        Ok(result)
    }
    pub(super) fn version(&self) -> u64 {
        self.version.load(Ordering::Relaxed)
    }
    pub(crate) fn change(&self, index: usize, new: Option<(w::Buffer, Reserved)>) {
        let mut current = self.current.lock().unwrap_or_else(PoisonError::into_inner);
        current.slots[index] = new.map(|(buffer, r)| Slot {
            place: Place::Incoming(buffer),
            _reserved: Some(r),
        });
        current.dirty = true;
    }

    /// Publish all this frame's arrivals and evictions together, before any camera prepares.
    /// Returns the most bytes of page buffers that existed at once.
    pub(crate) fn flush(&self, stats: &mut Stats) -> u64 {
        let mut lock = self.current.lock().unwrap_or_else(PoisonError::into_inner);
        let current = &mut *lock;
        if !std::mem::take(&mut current.dirty) {
            return current.buffer.as_ref().map_or(0, w::Buffer::size);
        }
        let device = &self.appearance.device;
        let q = &self.appearance.queue;
        let directory = 4 * u64::from(self.blocks);
        let mut used = directory;
        let mut added = 0;
        for (slot, page) in current.slots.iter().zip(&self.pages) {
            if let Some(s) = slot {
                used += page.gpu_bytes();
                if matches!(s.place, Place::Incoming(_)) {
                    added += page.gpu_bytes();
                }
            }
        }
        debug_assert!(used <= self.limit);
        let capacity = current.buffer.as_ref().map_or(0, w::Buffer::size);
        let first = current.buffer.is_none();
        let reuse = if first || used > capacity || used * 2 < capacity {
            None
        } else if added == 0 {
            Some(Vec::new())
        } else {
            let mut live = Vec::new();
            let mut incoming = Vec::new();
            for (i, (page, slot)) in self.pages.iter().zip(&current.slots).enumerate() {
                let Some(slot) = slot else { continue };
                match slot.place {
                    Place::Ready(offset) => live.push((offset, page.gpu_bytes())),
                    Place::Incoming(_) => incoming.push((page.gpu_bytes(), i)),
                }
            }
            fit_pages(directory, capacity, live, incoming, self.pages.len())
        };
        let moves = reuse.is_none();
        if moves && !first {
            stats.moved_bytes += used - added;
            let reason = if used > capacity {
                &mut stats.buffers_grown
            } else if used * 2 < capacity {
                &mut stats.buffers_shrunk
            } else {
                &mut stats.buffers_packed
            };
            *reason += 1;
        }
        let mut end = directory;
        let buffer = if moves {
            let size = (used + used / 4).next_multiple_of(4).min(self.limit).max(4);
            device.create_buffer(&w::BufferDescriptor {
                label: Some("LODlets triangle pages"),
                size,
                usage: U::STORAGE | U::COPY_DST | U::COPY_SRC,
                mapped_at_creation: false,
            })
        } else {
            current.buffer.as_ref().unwrap().clone()
        };
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut moved = vec![false; self.pages.len()];
        let mut changed = vec![false; self.pages.len()];
        for (i, (page, slot)) in self.pages.iter().zip(&mut current.slots).enumerate() {
            if let Some(slot) = slot {
                let source = match &slot.place {
                    Place::Incoming(b) => Some((b, 0)),
                    Place::Ready(at) if moves => Some((current.buffer.as_ref().unwrap(), *at)),
                    _ => None,
                };
                if let Some((source, offset)) = source {
                    let at = reuse.as_ref().map_or(end, |offsets| offsets[i]);
                    encoder.copy_buffer_to_buffer(source, offset, &buffer, at, page.gpu_bytes());
                    moved[i] = true;
                    slot.place = Place::Ready(at);
                    end = at + page.gpu_bytes();
                }
            }
            let visible =
                slot.is_some() && page.parents.iter().all(|&index| current.visible[index]);
            changed[i] = first || current.visible[i] != visible;
            current.visible[i] = visible;
        }
        debug_assert!(end <= buffer.size());
        if moves || added > 0 {
            let mut blocks = vec![0u32; self.blocks as usize];
            for (page, slot) in self.pages.iter().zip(&current.slots) {
                if let Some(Slot {
                    place: Place::Ready(offset),
                    ..
                }) = slot
                {
                    let start = (*offset / 4) as u32 + page.first_vertex();
                    for (j, b) in page.blocks().enumerate() {
                        blocks[b as usize] = start + j as u32 * lodlets::file::VERTEX_BLOCK;
                    }
                }
            }
            q.write_buffer(&buffer, 0, bytemuck::cast_slice(&blocks));
        }
        self.appearance
            .geometry(moves.then_some(&buffer), &self.formats, |meshes| {
                for (index, mesh) in self.meshes.iter().enumerate() {
                    let shape = &self.shapes[mesh.shape];
                    let own = meshes.list[index].own();
                    let mut selection = false;
                    for i in shape.pages.clone() {
                        let page = &self.pages[i];
                        if moved[i] {
                            let Place::Ready(offset) = current.slots[i].as_ref().unwrap().place
                            else {
                                unreachable!()
                            };
                            let mut data = shape.meshlets[page.meshlets.clone()].to_vec();
                            // A GPU bake may allocate lists out of meshlet order. Page decode
                            // emits tightly packed lists in table order regardless of their origin.
                            let start = (offset / 4) as u32;
                            let mut vertex = start;
                            let mut triangle = start + page.first_triangle();
                            for m in &mut data {
                                m.first_vertex = vertex;
                                m.first_triangle = triangle;
                                vertex += m.vertex_count;
                                triangle += m.triangle_count;
                            }
                            debug_assert_eq!(vertex, start + page.first_triangle());
                            debug_assert_eq!(triangle, start + page.first_vertex());
                            own.update_meshlets(q, page.meshlets.start, &data);
                        }
                        if changed[i] {
                            selection = true;
                            let groups = &mesh.groups[page.groups.clone()];
                            if current.visible[i] {
                                own.update_groups(q, page.groups.start, groups);
                            } else {
                                let mut missing = groups.to_vec();
                                for g in &mut missing {
                                    g.meshlet_count = 0;
                                }
                                own.update_groups(q, page.groups.start, &missing);
                            }
                        }
                    }
                    if selection {
                        let loaded = |g: u32| current.visible[shape.owner[g as usize]];
                        let errors = shape.meshlets.iter().filter(|m| loaded(m.group)).map(|m| {
                            let source = if m.source == u32::MAX || !loaded(m.source) {
                                0.
                            } else {
                                mesh.groups[m.source as usize].error
                            };
                            [mesh.groups[m.group as usize].error, source]
                        });
                        let limits = &mut meshes.limits[index];
                        *limits = limits.with_resident(errors).into();
                    }
                }
            });
        q.submit([encoder.finish()]);
        let allocated = buffer.size() + if moves { capacity } else { 0 };
        current.buffer = Some(buffer);
        if changed.iter().any(|&x| x) {
            self.version.fetch_add(1, Ordering::Relaxed);
        }
        allocated
    }
}

pub(crate) async fn read(
    device: &w::Device,
    page: &TrianglePage,
) -> lodlets::voxels::Result<w::Buffer> {
    let data = page.read().await?;
    let buffer = device.create_buffer(&w::BufferDescriptor {
        label: Some("LODlets incoming page"),
        usage: U::COPY_SRC,
        size: page.gpu_bytes(),
        mapped_at_creation: true,
    });
    buffer
        .slice(..)
        .get_mapped_range_mut()
        .map_err(std::io::Error::other)?
        .copy_from_slice(bytemuck::cast_slice(&data.words));
    Ok(buffer)
}

#[cfg(test)]
mod tests {
    use super::fit_pages;

    #[test]
    fn pages_reuse_internal_gaps_before_moving_live_data() {
        // [directory 8][free 20][live 28][free 8][live 12][free 4]
        let live = vec![(64, 12), (28, 28)];
        let fit = fit_pages(8, 80, live.clone(), vec![(4, 0), (8, 1), (16, 2)], 3).unwrap();
        assert_eq!(fit, [24, 56, 8]);
        assert!(fit_pages(8, 80, live, vec![(24, 0)], 1).is_none());
    }
}
