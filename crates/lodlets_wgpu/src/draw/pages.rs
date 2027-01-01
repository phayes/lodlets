//! Upload and relocate complete meshlet groups in a shared per-model buffer.
mod mover;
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
pub(crate) use mover::Mover;
#[cfg(test)]
pub(crate) use mover::Used;
use mover::{PageBuffer, Temporary, Work};
use space::{Goal, Move, Space};
use std::sync::{
    Arc, Mutex, MutexGuard, PoisonError,
    atomic::{AtomicU64, Ordering},
};
use wgpu::{self as w, BufferUsages as U, util::DeviceExt};

/// Number of consecutive low-demand updates required before shrinking.
const PATIENCE: u32 = 120;

/// Number of consecutive idle updates before discarding a larger replacement buffer.
const REST: u32 = 8;

/// Cap on the 50% spare space allowance. Large buffers can still reserve 25%.
const SPARE: u64 = 16 << 20;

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
    /// One entry per meshlet, sorted by increasing group error. Each entry pairs the error with
    /// the group index.
    own: Vec<(f32, u32)>,
    /// For each simplified meshlet, stores the error of its finer source group, the source
    /// group index and the current group index. Entries are sorted by increasing source error.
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

    /// Returns two independently sorted lists for meshlets in loaded groups. The first gives
    /// each meshlet's group error. The second gives its finer source group's error, or zero if
    /// that group is missing or the meshlet already has full detail.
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
    /// Maximum buffer size in bytes, limited by the model size and the device.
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
/// Space reserved for one triangle page, including any upload awaiting the next flush.
struct Slot {
    /// Byte offset of the page in the triangle buffer.
    at: u64,
    /// Page data to copy into the buffer on the next flush.
    incoming: Option<w::Buffer>,
    _reserved: Option<Reserved>,
}
struct Arena {
    /// Current triangle buffer used for drawing.
    buffer: PageBuffer,
    /// Offsets of vertex blocks, stored at the start of the triangle buffer.
    directory: Vec<u32>,
    space: Space,
    slots: Vec<Option<Slot>>,
    visible: Vec<bool>,
    dirty: bool,
    first: bool,
    /// Size in bytes of the first page that could not fit since the last flush.
    waiting: Option<u64>,
    /// Whether the buffer is being packed to fit a waiting page.
    packing: bool,
    /// Consecutive updates in which a replacement would use at most five eighths of the current
    /// size.
    calm: u32,
    next: Option<Next>,
    /// Reservations for retired buffers still in use by the GPU.
    unused: Vec<(Reserved, Temporary)>,
}
/// Replacement buffer being prepared over one or more updates. Page offsets stay the same.
struct Next {
    /// New triangle buffer to use once every byte is ready.
    buffer: PageBuffer,
    /// Memory counted as temporary while the current buffer is still in use.
    temporary: Temporary,
    /// Byte offset up to which the replacement has been copied or cleared.
    ready: u64,
    /// Byte ranges below `ready` that need another copy after new uploads.
    stale: Vec<(u64, u64)>,
    /// Pause new arrivals so repeated copies cannot stall the resize.
    late: bool,
    /// Consecutive updates with growth paused because demand fell.
    idle: u32,
    /// True for a larger replacement and false for a smaller one.
    grows: bool,
}

/// Adds 50% spare space up to [`SPARE`], or 25% if larger. Rounds up to whole 32-bit words and caps
/// the result at `limit`, with a minimum of one word.
fn roomy(bytes: u64, limit: u64) -> u64 {
    let spare = (bytes / 2).min(SPARE).max(bytes / 4);
    (bytes + spare).next_multiple_of(4).min(limit).max(4)
}

/// Joins byte ranges that touch or overlap.
fn join(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort_unstable();
    let mut joined: Vec<(u64, u64)> = vec![];
    for (start, end) in ranges {
        match joined.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => joined.push((start, end)),
        }
    }
    joined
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
        allocated: &Memory,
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
        let limit = limit.min(pinned + extra.clone().sum::<u64>());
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
            buffer: PageBuffer::new(device, size, allocated),
            directory: vec![0; blocks as usize],
            space,
            slots,
            visible: vec![false; pages.len()],
            dirty: true,
            first: true,
            waiting: None,
            packing: false,
            calm: 0,
            next: None,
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
        // Upload the coarse pages before the first frame. This requires no page moves.
        let mut mover = Mover::new(allocated.clone(), Memory::default());
        let mut stats = Stats::default();
        result.flush(&mut Work::new(&mut mover, &mut stats, (0, 0)), pinned);
        Ok(result)
    }
    pub(super) fn version(&self) -> u64 {
        self.version.load(Ordering::Relaxed)
    }
    fn lock(&self) -> MutexGuard<'_, Arena> {
        self.current.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Reserves space for a page that is not loaded. On success, call [`Self::load`] for the
    /// same index before the next [`Self::flush`]. Reserving a page twice can panic.
    ///
    /// If this returns `false`, the next flush will try to make room. Retry waiting pages in
    /// their original order after each flush.
    pub(crate) fn place(&self, index: usize) -> bool {
        let mut arena = self.lock();
        let grows = arena.next.as_ref().is_some_and(|next| next.grows);
        // Save the gap for the first waiting page. During growth, later pages can use existing
        // gaps because the new space will be at the end.
        if arena.waiting.is_some() && !grows {
            return false;
        }
        if arena.next.as_ref().is_some_and(|next| next.late) {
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

    /// Queues the page buffer and its memory reservation for the next [`Self::flush`]. Call
    /// after [`Self::place`] succeeds. Panics if the page has no slot.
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

    /// Applies uploads and evictions and moves pages within the remaining budget. The current
    /// buffer stays drawable until its replacement is ready.
    ///
    /// For `expected`, count the directory and all loaded or requested pages in bytes,
    /// including pinned pages. Count a page only once even if it is both loaded and requested.
    fn flush(&self, work: &mut Work, expected: u64) {
        let mut lock = self.lock();
        let arena = &mut *lock;
        let q = &self.appearance.queue;
        let mut encoder = None;
        let encode = |work: &Work| {
            let device = &self.appearance.device;
            let mut encoder = device.create_command_encoder(&Default::default());
            work.mark(&mut encoder, "start");
            encoder
        };

        // Upload new pages before moving any of them.
        let mut moved = vec![];
        if arena.dirty {
            let encoder = encoder.get_or_insert_with(|| encode(work));
            for (index, slot) in arena.slots.iter_mut().enumerate() {
                let Some(slot) = slot else { continue };
                let Some(source) = slot.incoming.take() else {
                    continue;
                };
                let (at, bytes) = (slot.at, source.size());
                encoder.copy_buffer_to_buffer(&source, 0, &arena.buffer.raw, at, bytes);
                // Only the part already copied into the replacement needs another copy.
                if let Some(next) = &mut arena.next
                    && at < next.ready
                {
                    next.stale.push((at, next.ready.min(at + bytes)));
                }
                moved.push(index);
            }
            work.mark(encoder, "copy arrivals");
        }

        if let Some(goal) = self.plan(arena, work, expected) {
            let moves = arena.space.slide(goal, |bytes| work.take(bytes));
            if !moves.is_empty() {
                if matches!(goal, Goal::Gap(_)) && !arena.packing {
                    work.stats.buffers_packed += 1;
                    arena.packing = true;
                }
                let encoder = encoder.get_or_insert_with(|| encode(work));
                self.slide(arena, work, encoder, &moves);
                moved.extend(moves.iter().map(|own| own.page));
            }
        }
        moved.sort_unstable();
        moved.dedup();
        work.copied();

        // Write the vertex directory to both buffers, even if the replacement takes over in
        // this flush. The GPU runs these writes before the queued copies, which can copy the
        // directory from the current buffer over the new one. No draw runs between them.
        self.write_directory(arena, &moved);
        work.published();
        let mut switched = false;
        if let Some(next) = &mut arena.next {
            if next.idle > 0 {
                next.late = false;
            } else if work.open() {
                let encoder = encoder.get_or_insert_with(|| encode(work));
                switched = self.fill(arena, work, encoder);
            } else {
                next.late = !next.stale.is_empty();
            }
        }
        work.copied();

        self.publish(arena, &moved, switched);
        work.published();
        if let Some(mut encoder) = encoder {
            work.mark(&mut encoder, "move pages");
            q.submit([encoder.finish()]);
        }
        work.copied();

        // Keep counting old buffers until the GPU finishes the submitted commands.
        let unused = std::mem::take(&mut arena.unused);
        if !unused.is_empty() {
            q.on_submitted_work_done(move || drop(unused));
        }
    }

    /// Starts or cancels a resize as demand changes. Returns a goal if pages need to move
    /// within the current buffer.
    fn plan(&self, arena: &mut Arena, work: &mut Work, expected: u64) -> Option<Goal> {
        let waiting = arena.waiting.take();
        let size = arena.buffer.raw.size();
        let expected = expected.max(arena.space.used());
        let goal = roomy(expected, self.limit);
        let model = self.feedback.id;

        // Wait for sustained savings so a brief drop in demand does not trigger a resize.
        arena.calm = if goal <= size / 8 * 5 {
            arena.calm.saturating_add(1)
        } else {
            0
        };
        if let Some(next) = &mut arena.next {
            let needed = if next.grows {
                waiting.is_some() || expected > size / 4 * 3
            } else {
                waiting.is_none() && expected <= comfortable(next.buffer.raw.size())
            };
            next.idle = if needed { 0 } else { next.idle + 1 };
            if needed || (next.grows && next.idle < REST) {
                return None;
            }
            self.cancel(arena);
        }

        // If the replacement exceeds the free memory budget, wait until demand exceeds capacity.
        let short = goal > work.room;
        let most = if short { size } else { comfortable(size) };
        let device = &self.appearance.device;
        if expected > most && goal > size {
            arena.packing = false;
            if let Some(buffer) = work.grow(model, device, goal) {
                arena.next = Some(Next::new(buffer, true));
            }
            return None;
        }
        work.give_up(model);

        // Limit new pages to the smaller buffer's range so their offsets stay valid after the
        // switch.
        let shrinks = arena.calm >= PATIENCE;
        if shrinks && waiting.is_none() && arena.space.end() <= goal {
            if let Some(buffer) = work.shrink(device, goal) {
                arena.next = Some(Next::new(buffer, false));
                arena.space.resize(goal);
            }
            return None;
        }
        arena.packing &= waiting.is_some();
        let gap = waiting.map(Goal::Gap);
        gap.or(shrinks.then_some(Goal::Pack))
    }

    /// Cancels the resize, restores the current capacity and resets the wait before shrinking.
    fn cancel(&self, arena: &mut Arena) {
        if let Some(next) = arena.next.take() {
            arena.unused.push((next.buffer.held, next.temporary));
            arena.space.resize(arena.buffer.raw.size());
            arena.calm = 0;
        }
    }

    /// Moves a nonempty list of pages to consecutive destinations in the current buffer. Pass
    /// the moves in destination order. wgpu requires a temporary buffer for this copy.
    fn slide(
        &self,
        arena: &mut Arena,
        work: &mut Work,
        encoder: &mut w::CommandEncoder,
        moves: &[Move],
    ) {
        let bytes = moves.iter().map(|own| own.bytes).sum();
        let appearance = &self.appearance;
        let scratch = &work.scratch(&appearance.device, &appearance.queue, bytes);
        let buffer = &arena.buffer.raw;

        // Collect the pages in order so a single copy fills the destination range.
        let mut at = 0;
        for own in moves {
            encoder.copy_buffer_to_buffer(buffer, own.from, scratch, at, own.bytes);
            at += own.bytes;
            let slot = arena.slots[own.page].as_mut();
            slot.expect("only loaded pages move").at = own.to;
        }
        encoder.copy_buffer_to_buffer(scratch, 0, buffer, moves[0].to, bytes);
        work.stats.moved_bytes += bytes;
    }

    /// Uses the remaining budget to copy data and clear unused space in the replacement buffer.
    /// Returns `true` only on the update that switches to it. Call this only while the budget is
    /// [open](Work::open).
    fn fill(&self, arena: &mut Arena, work: &mut Work, encoder: &mut w::CommandEncoder) -> bool {
        let Some(next) = &mut arena.next else {
            return false;
        };
        let size = next.buffer.raw.size();
        let (from, to) = (&arena.buffer.raw, &next.buffer.raw);

        // First refresh any ranges overwritten by new arrivals.
        let mut left = vec![];
        for (start, end) in join(std::mem::take(&mut next.stale)) {
            let bytes = work.take_some(end - start);
            if bytes > 0 {
                encoder.copy_buffer_to_buffer(from, start, to, start, bytes);
                work.stats.moved_bytes += bytes;
            }
            if start + bytes < end {
                left.push((start + bytes, end));
            }
        }
        next.stale = left;

        // Use the remaining budget to continue from the first unprepared byte.
        let start = next.ready;
        let end = start + work.take_some(size - start);
        let pages = arena.space.end().clamp(start, end);
        if pages > start {
            let bytes = pages - start;
            encoder.copy_buffer_to_buffer(from, start, to, start, bytes);
            work.stats.moved_bytes += bytes;
        }
        // Clear spare space in steps to avoid a single large clear on the first draw.
        if end > pages {
            encoder.clear_buffer(to, pages, Some(end - pages));
        }
        next.ready = end;
        // Pause arrivals if refreshing earlier bytes left no budget to advance.
        next.late = end == start;
        if end < size {
            return false;
        }
        debug_assert!(next.stale.is_empty(), "refreshed before the last new byte");

        // Keep counting the old buffer while earlier frames may still read it.
        let next = arena.next.take().expect("checked above");
        let old = std::mem::replace(&mut arena.buffer, next.buffer);
        let temporary = work.temporary(old.raw.size());
        arena.unused.push((old.held, temporary));
        drop(next.temporary);
        arena.calm = 0;
        if next.grows {
            arena.space.resize(size);
            work.stats.buffers_grown += 1;
        } else {
            work.stats.buffers_shrunk += 1;
        }
        true
    }

    /// Records the starting offset of each vertex block on new or relocated pages in both the
    /// current buffer and any pending replacement.
    fn write_directory(&self, arena: &mut Arena, moved: &[usize]) {
        let mut changed: Option<std::ops::Range<usize>> = None;
        for &index in moved {
            let page = &self.pages[index];
            let start = arena.at(index) + page.first_vertex();
            let blocks = page.blocks();
            for (block, i) in blocks.clone().zip(0..) {
                arena.directory[block as usize] = start + i * VERTEX_BLOCK;
            }
            let [first, end] = [blocks.start, blocks.end].map(|n| n as usize);
            let all = changed.get_or_insert(first..end);
            *all = all.start.min(first)..all.end.max(end);
        }

        // Include unchanged entries between edits so one write covers the whole range.
        let Some(changed) = changed else { return };
        let at = 4 * changed.start as u64;
        let next = arena.next.iter().filter(|next| at < next.ready);
        for buffer in next.map(|next| &next.buffer).chain([&arena.buffer]) {
            let rows = bytemuck::cast_slice(&arena.directory[changed.clone()]);
            self.appearance.queue.write_buffer(&buffer.raw, at, rows);
        }
    }

    /// Updates which groups can be drawn and where to find their meshlets. Pass the sorted
    /// indices of new or relocated pages. Set `switched` when the buffer changes.
    fn publish(&self, arena: &mut Arena, moved: &[usize], switched: bool) {
        let q = &self.appearance.queue;
        // Draw a page only when all its coarser fallback pages are available.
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

        // If only offsets changed, update them directly. Editing the mesh list can copy it
        // while an earlier frame still uses it.
        if !(first || switched || !changed.is_empty()) {
            if !moved.is_empty() {
                self.place_meshlets(arena, moved, &self.appearance.meshes());
            }
            return;
        }
        let buffer = (first || switched).then_some(&arena.buffer.raw);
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

    /// Updates vertex and triangle offsets for each meshlet on the listed pages. Pass loaded
    /// page indices in ascending order.
    fn place_meshlets(&self, arena: &Arena, moved: &[usize], meshes: &Meshes) {
        for (mesh, list) in self.meshes.iter().zip(&meshes.list) {
            let shape = &self.shapes[mesh.shape];
            // Update adjacent meshlet table entries in one write.
            let follows =
                |&a: &usize, &b: &usize| self.pages[a].meshlets.end == self.pages[b].meshlets.start;
            for run in within(moved, &shape.pages).chunk_by(follows) {
                let first = self.pages[run[0]].meshlets.start;
                let end = self.pages[run[run.len() - 1]].meshlets.end;
                let mut data = shape.meshlets[first..end].to_vec();
                for &i in run {
                    let page = &self.pages[i];
                    // Decoded vertex and triangle lists follow meshlet table order.
                    let start = arena.at(i);
                    let mut vertex = start;
                    let mut triangle = start + page.first_triangle();
                    for m in &mut data[page.meshlets.start - first..page.meshlets.end - first] {
                        m.first_vertex = vertex;
                        m.first_triangle = triangle;
                        vertex += m.vertex_count;
                        triangle += m.triangle_count;
                    }
                    debug_assert_eq!(vertex, start + page.first_triangle());
                    debug_assert_eq!(triangle, start + page.first_vertex());
                }
                let q = &self.appearance.queue;
                list.own().update_meshlets(q, first, &data);
            }
        }
    }
}

impl Drop for Geometry {
    fn drop(&mut self) {
        // Keep counting an unfinished replacement while the GPU may still copy into it.
        let arena = self.current.get_mut();
        let next = arena.unwrap_or_else(PoisonError::into_inner).next.take();
        if let Some(next) = next {
            let counts = (next.buffer.held, next.temporary);
            let queue = &self.appearance.queue;
            queue.on_submitted_work_done(move || drop(counts));
        }
    }
}

impl Next {
    fn new((buffer, temporary): (PageBuffer, Temporary), grows: bool) -> Self {
        Self {
            buffer,
            temporary,
            ready: 0,
            stale: vec![],
            late: false,
            idle: 0,
            grows,
        }
    }
}

/// Returns the target capacity in bytes, leaving one eighth of the buffer free.
fn comfortable(size: u64) -> u64 {
    size - size / 8
}

impl Arena {
    /// Returns the page's offset in 32-bit words. Panics if the page has no slot.
    fn at(&self, index: usize) -> u32 {
        let slot = self.slots[index].as_ref();
        (slot.expect("the page is loaded").at / 4) as u32
    }
}

/// Returns the entries in `range` from a list sorted in ascending order. The end is exclusive.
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
    /// Returns one flag per page indicating whether it has a slot, including pending uploads.
    pub(crate) fn loaded(&self) -> Vec<bool> {
        self.lock().slots.iter().map(Option::is_some).collect()
    }

    /// Returns `Some(true)` during growth, `Some(false)` during shrinkage and `None` between
    /// resizes.
    pub(crate) fn growing(&self) -> Option<bool> {
        self.lock().next.as_ref().map(|next| next.grows)
    }

    /// Returns the current drawing buffer size in bytes.
    pub(crate) fn size(&self) -> u64 {
        self.lock().buffer.raw.size()
    }

    /// After [`Mover::update`], pass the expected words for each page. Reads GPU data
    /// and panics if page contents, vertex directory entries or meshlet offsets disagree.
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

        // Check only complete pages and directory entries in the portion already prepared.
        // Skip pages that still need a second copy after an upload.
        let buffers = [(&arena.buffer.raw, arena.buffer.raw.size(), &[][..])];
        let next = arena.next.iter();
        let next = next.map(|next| (&next.buffer.raw, next.ready, &next.stale[..]));
        for (buffer, ready, stale) in buffers.into_iter().chain(next) {
            let words = read(buffer);
            for (i, page) in self.pages.iter().enumerate() {
                let Some(slot) = &arena.slots[i] else {
                    continue;
                };
                let start = (slot.at / 4) as usize;
                let end = slot.at + page.gpu_bytes();
                let stale = stale.iter().any(|own| own.0 < end && slot.at < own.1);
                if end <= ready && !stale {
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

        // Verify each meshlet's vertex and triangle offsets in the buffer used for drawing.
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
