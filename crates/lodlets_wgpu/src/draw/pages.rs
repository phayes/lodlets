//! Upload and relocate complete meshlet groups in a shared per-model buffer.
mod space;

use super::{
    gpu::binding_limit,
    meshes::Meshes,
    streamer::Stats,
    textures::Appearance,
    voxels::{Memory, Reserved, Want},
};
use crate::{GpuModel, meshlets::MeshletTables};
use anyhow::{Result, ensure};
use lodlets::file::{
    TrianglePage, VERTEX_BLOCK,
    meshlets::{Meshlet, MeshletGroup},
};
use space::{Goal, Move, Space};
use std::sync::{
    Arc, Mutex, MutexGuard, PoisonError,
    atomic::{AtomicU64, Ordering},
};
use wgpu::{self as w, BufferUsages as U, util::DeviceExt};

/// Updates in a row that a buffer must be less than half full before it shrinks.
const PATIENCE: u32 = 120;

/// How much [`Geometry::flush`] may still copy in this update, across all models.
pub(crate) struct Work<'a> {
    pub stats: &'a mut Stats,
    /// Counts temporary buffers until the GPU is done with them.
    pub moving: &'a Memory,
    /// Most bytes to copy. Zero stops all moves.
    pub most: u64,
    /// Bytes copied so far.
    pub done: u64,
}

impl Work<'_> {
    /// Takes the bytes of a page if they fit. The first page always does, so that a page larger
    /// than the limit can still move.
    fn take(&mut self, bytes: u64) -> bool {
        let fits = self.most > 0 && (self.done == 0 || self.done + bytes <= self.most);
        if fits {
            self.done += bytes;
        }
        fits
    }

    /// Takes up to `bytes`, in multiples of four.
    fn take_some(&mut self, bytes: u64) -> u64 {
        let left = self.most.saturating_sub(self.done) / 4 * 4;
        let taken = bytes.min(left);
        self.done += taken;
        taken
    }

    /// Whether [`Self::take_some`] would return anything.
    fn open(&self) -> bool {
        self.most.saturating_sub(self.done) >= 4
    }
}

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
    /// Error and group of each meshlet, smallest error first.
    own: Vec<(f32, u32)>,
    /// Error of the group that each meshlet came from, that group and the meshlet's own group,
    /// smallest error first. Leaves out meshlets of the original surface.
    source: Vec<(f32, u32, u32)>,
}

impl Mesh {
    fn new(shape: usize, groups: Vec<MeshletGroup>, meshlets: &[Meshlet]) -> Self {
        let error = |group: u32| groups[group as usize].error;
        let mut own: Vec<_> = meshlets.iter().map(|m| (error(m.group), m.group)).collect();
        own.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let simplified = meshlets.iter().filter(|m| m.source != u32::MAX);
        let mut source: Vec<_> = simplified
            .map(|m| (error(m.source), m.source, m.group))
            .collect();
        source.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        Self {
            shape,
            groups,
            own,
            source,
        }
    }

    /// The errors of the meshlets in loaded groups and of their sources, each in increasing
    /// order. A source that isn't loaded counts as zero.
    fn errors(&self, loaded: impl Fn(u32) -> bool) -> [Vec<f32>; 2] {
        let own = self.own.iter().filter(|&&(_, group)| loaded(group));
        let own: Vec<_> = own.map(|&(error, _)| error).collect();
        let known = self.source.iter();
        let known = known.filter(|&&(_, source, group)| loaded(source) && loaded(group));
        let known: Vec<_> = known.map(|&(error, ..)| error).collect();
        let mut source = vec![0.; own.len() - known.len()];
        source.extend(known);
        [own, source]
    }
}

pub(crate) struct Geometry {
    pub feedback: Feedback,
    pub pages: Vec<Arc<TrianglePage>>,
    limit: u64,
    /// Maximum bytes of non-root pages, excluding slack for a moving working set.
    pub capacity: u64,
    pub pinned: u64,
    shapes: Vec<Shape>,
    meshes: Vec<Mesh>,
    formats: Vec<u32>,
    appearance: Arc<Appearance>,
    version: AtomicU64,
    current: Mutex<Arena>,
}
struct Slot {
    /// Offset in bytes.
    at: u64,
    /// The contents of a new page until they are copied to that offset.
    incoming: Option<w::Buffer>,
    _reserved: Option<Reserved>,
}
struct Arena {
    /// The buffer that shaders read.
    buffer: w::Buffer,
    space: Space,
    slots: Vec<Option<Slot>>,
    visible: Vec<bool>,
    dirty: bool,
    first: bool,
    /// Size of the first page that found no gap since the last flush.
    waiting: Option<u64>,
    /// Whether pages are moving to make a gap for a waiting page.
    packing: bool,
    /// Updates in a row with less than half of the buffer in use.
    calm: u32,
    next: Option<Next>,
    /// Holds pages on their way to another place in the same buffer.
    scratch: Option<(w::Buffer, Reserved)>,
    /// Memory of dropped buffers that the GPU may still use.
    unused: Vec<Reserved>,
}
/// A larger or smaller buffer that is being filled. Every page keeps its offset.
struct Next {
    buffer: w::Buffer,
    reserved: Reserved,
    /// Everything before this offset is ready.
    ready: u64,
    grows: bool,
}

/// Size of a buffer for this many bytes of pages, with a quarter more to spare if it fits the limit.
fn roomy(bytes: u64, limit: u64) -> u64 {
    (bytes + bytes / 4).next_multiple_of(4).min(limit).max(4)
}

fn page_buffer(device: &w::Device, size: u64) -> w::Buffer {
    device.create_buffer(&w::BufferDescriptor {
        label: Some("LODlets triangle pages"),
        size,
        usage: U::STORAGE | U::COPY_DST | U::COPY_SRC,
        mapped_at_creation: false,
    })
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
                Mesh::new(mesh.lod, groups, &shapes[mesh.lod].meshlets)
            })
            .collect();
        let limit = binding_limit(device).min(u64::from(u32::MAX) * 4) / 4 * 4;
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
        let size = roomy(pinned, limit);
        let mut space = Space::new(4 * u64::from(blocks), size);
        let mut slots = Vec::with_capacity(pages.len());
        for (index, page) in pages.iter().enumerate() {
            slots.push(page.resident()?.map(|data| {
                let buffer = device.create_buffer_init(&w::util::BufferInitDescriptor {
                    label: Some("LODlets coarse page"),
                    usage: U::COPY_SRC,
                    contents: bytemuck::cast_slice(&data.words),
                });
                let at = space.place(index, page.gpu_bytes());
                Slot {
                    at: at.expect("the buffer has room for all coarse pages"),
                    incoming: Some(buffer),
                    _reserved: None,
                }
            }));
        }
        let current = Mutex::new(Arena {
            buffer: page_buffer(device, size),
            space,
            slots,
            visible: vec![false; pages.len()],
            dirty: true,
            first: true,
            waiting: None,
            packing: false,
            calm: 0,
            next: None,
            scratch: None,
            unused: vec![],
        });
        let result = Arc::new(Self {
            feedback,
            shapes,
            meshes,
            formats,
            limit,
            capacity,
            pinned,
            appearance,
            pages: pages.iter().cloned().map(Arc::new).collect(),
            version: AtomicU64::new(0),
            current,
        });
        // Loading happens before the first frame, so the coarse pages need no limit.
        let work = &mut Work {
            stats: &mut Stats::default(),
            moving: &Memory::default(),
            most: 0,
            done: 0,
        };
        result.flush(work, pinned);
        Ok(result)
    }
    pub(super) fn version(&self) -> u64 {
        self.version.load(Ordering::Relaxed)
    }
    fn lock(&self) -> MutexGuard<'_, Arena> {
        self.current.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Finds room for a page that isn't loaded. Then call [`Self::load`] before the next
    /// [`Self::flush`]. Returns false if the page has to wait, and asks the next flush to make
    /// room. Offer waiting pages again in the same order after every flush.
    pub(crate) fn place(&self, index: usize) -> bool {
        let mut arena = self.lock();
        let grows = arena.next.as_ref().is_some_and(|next| next.grows);
        // Later pages must not fill the gap that is being made for the first one. A larger
        // buffer adds its room at the end, where nothing can take it yet.
        if arena.waiting.is_some() && !grows {
            return false;
        }
        let bytes = self.pages[index].gpu_bytes();
        let Some(at) = arena.space.place(index, bytes) else {
            arena.waiting.get_or_insert(bytes);
            return false;
        };
        let old = arena.slots[index].replace(Slot {
            at,
            incoming: None,
            _reserved: None,
        });
        assert!(old.is_none(), "the page is loaded already");
        true
    }

    /// Fills the place that [`Self::place`] found. The next flush copies the buffer.
    pub(crate) fn load(&self, index: usize, buffer: w::Buffer, memory: Reserved) {
        let mut arena = self.lock();
        let slot = arena.slots[index].as_mut().expect("the page has a place");
        slot.incoming = Some(buffer);
        slot._reserved = Some(memory);
        arena.dirty = true;
    }

    pub(crate) fn evict(&self, index: usize) {
        let mut arena = self.lock();
        if let Some(slot) = arena.slots[index].take() {
            arena.space.remove(slot.at);
            arena.dirty = true;
        }
    }

    /// Publishes all arrivals and evictions of this update together, and continues to make room.
    /// Call this once per update, before any camera prepares. Everything stays drawable.
    ///
    /// `expected` is the size of all pages that are loaded or should be, with the pinned ones.
    /// Returns the size of the buffer that shaders read. [`Work::moving`] counts temporary ones.
    pub(crate) fn flush(&self, work: &mut Work, expected: u64) -> u64 {
        let mut lock = self.lock();
        let arena = &mut *lock;
        let q = &self.appearance.queue;
        let mut encoder = None;
        let mut encode = || {
            let device = &self.appearance.device;
            device.create_command_encoder(&Default::default())
        };

        // Copy new pages first, because the moves below can include them.
        let mut moved = vec![];
        if arena.dirty {
            let encoder = encoder.get_or_insert_with(&mut encode);
            for (index, slot) in arena.slots.iter_mut().enumerate() {
                let Some(slot) = slot else { continue };
                let Some(source) = slot.incoming.take() else {
                    continue;
                };
                let next = arena.next.iter().map(|next| &next.buffer);
                for buffer in next.chain([&arena.buffer]) {
                    encoder.copy_buffer_to_buffer(&source, 0, buffer, slot.at, source.size());
                }
                moved.push(index);
            }
        }

        // Make room.
        if let Some(goal) = self.plan(arena, work, expected) {
            let moves = arena.space.slide(goal, |bytes| work.take(bytes));
            if !moves.is_empty() {
                self.slide(arena, work, encoder.get_or_insert_with(&mut encode), &moves);
                moved.extend(moves.iter().map(|own| own.page));
            }
        } else {
            let scratch = arena.scratch.take();
            arena.unused.extend(scratch.map(|(_, reserved)| reserved));
        }
        moved.sort_unstable();
        moved.dedup();

        // Tell the shaders where everything is now. These writes happen before the copies in the
        // encoder, and nothing draws in between. The current buffer needs them even if the next
        // one is about to replace it, because its contents get copied.
        self.write_directory(arena, &moved);
        let mut switched = false;
        if arena.next.is_some() && work.open() {
            switched = self.fill(arena, work, encoder.get_or_insert_with(&mut encode));
        }

        self.publish(arena, &moved, switched);
        if let Some(encoder) = encoder {
            q.submit([encoder.finish()]);
        }

        // The GPU can still use these buffers for everything that was submitted so far.
        let unused = std::mem::take(&mut arena.unused);
        if !unused.is_empty() {
            q.on_submitted_work_done(move || drop(unused));
        }
        arena.buffer.size()
    }

    /// Decides how to make room, and starts or drops the next buffer. Returns what to achieve by
    /// moving pages within the current one, if anything.
    fn plan(&self, arena: &mut Arena, work: &mut Work, expected: u64) -> Option<Goal> {
        let waiting = arena.waiting.take();
        let size = arena.buffer.size();
        let expected = expected.max(arena.space.used());
        let goal = roomy(expected, self.limit);

        // A buffer that is only briefly too large would soon have to grow again.
        let calm = expected * 2 < size;
        arena.calm = if calm {
            arena.calm.saturating_add(1)
        } else {
            0
        };
        let shrinks = arena.calm >= PATIENCE && goal < size;
        if let Some(next) = &arena.next {
            // Stop shrinking once the space is needed after all.
            if next.grows || (calm && waiting.is_none()) {
                return None;
            }
            let next = arena.next.take().expect("checked above");
            arena.unused.push(next.reserved);
            arena.space.resize(size);
        }

        // Keep an eighth free, so that a new page seldom needs others to move.
        let grows = expected > size - size / 8 && goal > size;
        let fits = arena.space.end() <= goal;
        if grows || (shrinks && fits && waiting.is_none()) {
            arena.packing = false;
            if work.open() {
                arena.next = Some(Next {
                    buffer: page_buffer(&self.appearance.device, goal),
                    reserved: work.moving.reserve(goal),
                    ready: 0,
                    grows,
                });
                if !grows {
                    // New pages must fit both buffers.
                    arena.space.resize(goal);
                }
            }
            return None;
        }
        if waiting.is_some() && !arena.packing {
            work.stats.buffers_packed += 1;
        }
        arena.packing = waiting.is_some();
        let gap = waiting.map(Goal::Gap);
        gap.or(shrinks.then_some(Goal::Pack))
    }

    /// Copies pages within the current buffer. wgpu can't do that directly, so they take a detour.
    fn slide(
        &self,
        arena: &mut Arena,
        work: &mut Work,
        encoder: &mut w::CommandEncoder,
        moves: &[Move],
    ) {
        let bytes = moves.iter().map(|own| own.bytes).sum();
        if arena.scratch.as_ref().is_none_or(|(b, _)| b.size() < bytes) {
            let new = (
                page_buffer(&self.appearance.device, bytes),
                work.moving.reserve(bytes),
            );
            let old = arena.scratch.replace(new);
            arena.unused.extend(old.map(|(_, reserved)| reserved));
        }
        let (scratch, _) = arena.scratch.as_ref().expect("allocated above");

        // The pages end up right behind each other, so one copy can put them all in place.
        let mut at = 0;
        for own in moves {
            encoder.copy_buffer_to_buffer(&arena.buffer, own.from, scratch, at, own.bytes);
            at += own.bytes;
            let slot = arena.slots[own.page].as_mut();
            slot.expect("only loaded pages move").at = own.to;
        }
        encoder.copy_buffer_to_buffer(scratch, 0, &arena.buffer, moves[0].to, bytes);
        work.stats.moved_bytes += bytes;
    }

    /// Fills more of the next buffer. Returns true once it has replaced the current one.
    fn fill(&self, arena: &mut Arena, work: &mut Work, encoder: &mut w::CommandEncoder) -> bool {
        let Some(next) = &mut arena.next else {
            return false;
        };
        let size = next.buffer.size();
        let start = next.ready;
        let end = start + work.take_some(size - start);
        let pages = arena.space.end().clamp(start, end);
        if pages > start {
            let bytes = pages - start;
            encoder.copy_buffer_to_buffer(&arena.buffer, start, &next.buffer, start, bytes);
            work.stats.moved_bytes += bytes;
        }
        // Otherwise wgpu clears the rest all at once when a shader first reads the buffer.
        if end > pages {
            encoder.clear_buffer(&next.buffer, pages, Some(end - pages));
        }
        next.ready = end;
        if end < size {
            return false;
        }

        // Earlier frames can still read the old buffer.
        let next = arena.next.take().expect("checked above");
        let old = std::mem::replace(&mut arena.buffer, next.buffer);
        arena.unused.push(work.moving.reserve(old.size()));
        arena.calm = 0;
        if next.grows {
            arena.space.resize(size);
            work.stats.buffers_grown += 1;
        } else {
            work.stats.buffers_shrunk += 1;
        }
        true
    }

    /// Updates where the vertices of these pages start, in the current buffer and in the next one.
    fn write_directory(&self, arena: &Arena, moved: &[usize]) {
        let q = &self.appearance.queue;
        for &index in moved {
            let page = &self.pages[index];
            let start = arena.at(index) + page.first_vertex();
            let range = page.blocks();
            let blocks = (0..range.len() as u32).map(|i| start + i * VERTEX_BLOCK);
            let blocks: Vec<_> = blocks.collect();
            let next = arena.next.iter().map(|next| &next.buffer);
            for buffer in next.chain([&arena.buffer]) {
                let at = 4 * u64::from(range.start);
                q.write_buffer(buffer, at, bytemuck::cast_slice(&blocks));
            }
        }
    }

    /// Updates which groups can be drawn and where their meshlets are. Pass the pages with a new
    /// place, and whether the buffer is a new one.
    fn publish(&self, arena: &mut Arena, moved: &[usize], switched: bool) {
        let q = &self.appearance.queue;
        // A page can only be drawn together with its coarser replacements.
        let mut changed = vec![];
        let first = std::mem::take(&mut arena.first);
        if std::mem::take(&mut arena.dirty) {
            for (i, page) in self.pages.iter().enumerate() {
                let parents = page.parents.iter();
                let visible = arena.slots[i].is_some()
                    && parents.into_iter().all(|&index| arena.visible[index]);
                if first || arena.visible[i] != visible {
                    changed.push(i);
                }
                arena.visible[i] = visible;
            }
        }

        // Changing the meshes copies them if an earlier frame still holds them.
        if !(first || switched || !changed.is_empty()) {
            if !moved.is_empty() {
                self.place_meshlets(arena, moved, &self.appearance.meshes());
            }
            return;
        }
        let buffer = (first || switched).then_some(&arena.buffer);
        self.appearance.geometry(buffer, &self.formats, |meshes| {
            self.place_meshlets(arena, moved, meshes);
            for (index, mesh) in self.meshes.iter().enumerate() {
                let shape = &self.shapes[mesh.shape];
                let own = meshes.list[index].own();
                let changed = within(&changed, &shape.pages);
                for &i in changed {
                    let page = &self.pages[i];
                    let groups = &mesh.groups[page.groups.clone()];
                    if arena.visible[i] {
                        own.update_groups(q, page.groups.start, groups);
                    } else {
                        let mut missing = groups.to_vec();
                        for g in &mut missing {
                            g.meshlet_count = 0;
                        }
                        own.update_groups(q, page.groups.start, &missing);
                    }
                }
                if !changed.is_empty() {
                    let errors = mesh.errors(|g| arena.visible[shape.owner[g as usize]]);
                    let limits = &mut meshes.limits[index];
                    *limits = limits.with_resident(errors).into();
                }
            }
        });
        if !changed.is_empty() {
            self.version.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Points the meshlets of these pages to their current place.
    fn place_meshlets(&self, arena: &Arena, moved: &[usize], meshes: &Meshes) {
        for (mesh, list) in self.meshes.iter().zip(&meshes.list) {
            let shape = &self.shapes[mesh.shape];
            for &i in within(moved, &shape.pages) {
                let page = &self.pages[i];
                let mut data = shape.meshlets[page.meshlets.clone()].to_vec();
                // A GPU bake may allocate lists out of meshlet order. Page decode
                // emits tightly packed lists in table order regardless of their origin.
                let start = arena.at(i);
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
                let q = &self.appearance.queue;
                list.own().update_meshlets(q, page.meshlets.start, &data);
            }
        }
    }
}

impl Arena {
    /// First word of a loaded page.
    fn at(&self, index: usize) -> u32 {
        let slot = self.slots[index].as_ref();
        (slot.expect("the page is loaded").at / 4) as u32
    }
}

/// The part of a sorted list inside this range.
fn within<'a>(sorted: &'a [usize], range: &std::ops::Range<usize>) -> &'a [usize] {
    let [start, end] = [range.start, range.end].map(|n| sorted.partition_point(|&i| i < n));
    &sorted[start..end]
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
impl Geometry {
    /// Which pages are loaded.
    pub(crate) fn loaded(&self) -> Vec<bool> {
        self.lock().slots.iter().map(Option::is_some).collect()
    }

    /// Whether the next buffer is larger than the current one, if there is one.
    pub(crate) fn growing(&self) -> Option<bool> {
        self.lock().next.as_ref().map(|next| next.grows)
    }

    /// Reads everything that shaders use to find pages back from the GPU, and compares it with
    /// the contents of the pages. Call this after [`Self::flush`].
    pub(crate) fn check(&self, contents: &[Vec<u32>]) {
        let arena = self.lock();
        let device = &self.appearance.device;
        let read = |buffer: &w::Buffer| -> Vec<u32> {
            let mut encoder = device.create_command_encoder(&Default::default());
            let data = crate::readback::Readback::record(device, &mut encoder, buffer);
            self.appearance.queue.submit([encoder.finish()]);
            device.poll(w::PollType::wait_indefinitely()).unwrap();
            data.wait().unwrap()
        };

        // The next buffer must match as far as it is filled.
        let buffers = [(&arena.buffer, arena.buffer.size())];
        let next = arena.next.iter().map(|next| (&next.buffer, next.ready));
        for (buffer, ready) in buffers.into_iter().chain(next) {
            let words = read(buffer);
            for (i, page) in self.pages.iter().enumerate() {
                let Some(slot) = &arena.slots[i] else {
                    continue;
                };
                let start = (slot.at / 4) as usize;
                if slot.at + page.gpu_bytes() <= ready {
                    let found = &words[start..start + contents[i].len()];
                    assert!(found == contents[i], "page {i} has the wrong contents");
                }
                for (block, k) in page.blocks().zip(0..) {
                    let row = start as u32 + page.first_vertex() + k * VERTEX_BLOCK;
                    if 4 * u64::from(block) < ready {
                        assert_eq!(
                            words[block as usize], row,
                            "page {i} isn't in the directory"
                        );
                    }
                }
            }
        }

        // Each meshlet must point at its lists in the current buffer.
        let meshes = self.appearance.meshes();
        for (mesh, list) in self.meshes.iter().zip(&meshes.list) {
            let (table, start) = list.own().meshlets();
            let words = read(table);
            let table: &[Meshlet] = bytemuck::cast_slice(&words[(start / 4) as usize..]);
            for i in self.shapes[mesh.shape].pages.clone() {
                if arena.slots[i].is_none() {
                    continue;
                }
                let (page, start) = (&self.pages[i], arena.at(i));
                let mut at = [start, start + page.first_triangle()];
                for own in &table[page.meshlets.clone()] {
                    assert_eq!([own.first_vertex, own.first_triangle], at, "page {i}");
                    at[0] += own.vertex_count;
                    at[1] += own.triangle_count;
                }
            }
        }
    }
}
