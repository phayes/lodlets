//! Models take turns moving triangle pages within a shared budget each update.
use super::{Geometry, page_buffer};
use crate::voxels::{
    draw::{Memory, Reserved},
    streamer::{Stats, Watch},
};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};
use wgpu as w;

/// Combined byte limit for overlapping replacements. Larger replacements run one at a time.
const TOGETHER: u64 = 8 << 20;

/// A triangle page buffer and its memory reservation.
pub(super) struct PageBuffer {
    pub raw: w::Buffer,
    /// Keep counting these bytes until the GPU finishes using the buffer.
    pub held: Reserved,
}

impl PageBuffer {
    pub fn new(device: &w::Device, size: u64, allocated: &Memory) -> Self {
        Self {
            raw: page_buffer(device, size),
            held: allocated.reserve(size),
        }
    }
}

/// Temporary space for pages on their way to another place in the same buffer.
struct Scratch {
    buffer: PageBuffer,
    /// Counts the buffer as temporary memory.
    moving: Reserved,
    /// The queue that runs all copies from and to this buffer.
    queue: w::Queue,
}

impl Scratch {
    /// Gives up the buffer, but keeps counting it until the GPU has finished all work submitted so
    /// far.
    fn retire(self) {
        let counts = (self.buffer.held, self.moving);
        self.queue.on_submitted_work_done(move || drop(counts));
    }
}

/// Schedules page moves for all models that share a memory budget.
pub(crate) struct Mover {
    /// Total bytes in page buffers, including spare space and temporary buffers.
    allocated: Memory,
    /// Bytes used by temporary buffers for packing and resizing.
    moving: Memory,
    /// Bytes in replacements being filled and old buffers still in use by the GPU.
    replacing: Memory,
    /// Shared workspace for moving pages within a buffer.
    scratch: Option<Scratch>,
    /// First model in line for a larger buffer.
    claim: Option<u64>,
    /// Start the next update at or above this model ID, wrapping to the lowest ID if needed.
    turn: u64,
}

impl Mover {
    /// Tracks all page buffers in `allocated` and the temporary subset in `moving`.
    pub fn new(allocated: Memory, moving: Memory) -> Self {
        Self {
            allocated,
            moving,
            replacing: Memory::default(),
            scratch: None,
            claim: None,
            turn: 0,
        }
    }

    /// Applies uploads and evictions and advances page moves before any camera is prepared. Call
    /// once per update with every model and its expected size in bytes, including the directory and
    /// all loaded or requested pages.
    ///
    /// `most` limits bytes moved or cleared across all models. Zero pauses both. `room` is the
    /// remaining memory budget in bytes. Records bytes moved and buffer changes in `stats`.
    pub fn update(
        &mut self,
        stats: &mut Stats,
        (most, room): (u64, u64),
        models: &mut [(Arc<Geometry>, u64)],
        watch: Option<&dyn Watch>,
    ) -> Used {
        // Rotate the starting model so a busy model cannot use the entire budget every time.
        let id = |model: &(Arc<Geometry>, u64)| model.0.feedback.id;
        models.sort_unstable_by_key(id);
        let first = models.partition_point(|model| id(model) < self.turn);
        models.rotate_left(first);
        if !models.iter().any(|model| self.claim == Some(id(model))) {
            self.claim = None;
        }

        let mut work = Work::new(self, stats, (most, room));
        work.watch = watch;
        for model in models.iter() {
            let before = work.done;
            work.last = Instant::now();
            model.0.flush(&mut work, model.1);
            if before == 0 && work.done > 0 {
                work.mover.turn = id(model) + 1;
            }
        }
        let used = Used {
            peak: work.peak,
            done: work.done,
        };
        if let Some(watch) = watch {
            watch.cpu("load: copy pages", work.copying);
            watch.cpu("load: publish pages", work.publishing);
        }
        if !work.packed
            && let Some(scratch) = self.scratch.take()
        {
            scratch.retire();
        }
        used
    }
}

/// Page buffer memory and work recorded for one update.
pub(crate) struct Used {
    /// Peak bytes allocated to triangle page buffers during this update.
    pub peak: u64,
    /// Bytes moved or cleared. A single page can exceed a nonzero limit.
    #[cfg_attr(not(test), expect(dead_code))]
    pub done: u64,
}

/// Tracks the shared budget, memory use and timings for one update.
pub(super) struct Work<'a> {
    mover: &'a mut Mover,
    pub stats: &'a mut Stats,
    /// Free bytes in the memory budget.
    pub room: u64,
    /// Byte limit for moves and clears. Zero pauses both.
    most: u64,
    /// Bytes moved and cleared so far.
    done: u64,
    /// Peak page buffer allocation in bytes so far.
    peak: u64,
    /// Whether any model used scratch space this update.
    packed: bool,
    pub watch: Option<&'a dyn Watch>,
    /// CPU time spent on copies and on updating drawing data, tracked separately.
    copying: Duration,
    publishing: Duration,
    /// Start of the current timing interval.
    last: Instant,
}

/// Counts a replacement or retired buffer against both temporary memory and the replacement limit
/// until dropped.
pub(super) struct Temporary {
    _moving: Reserved,
    _replacing: Reserved,
}

impl<'a> Work<'a> {
    /// Starts an update with a byte limit for moves and clears (`most`) and available memory in
    /// bytes (`room`).
    pub fn new(mover: &'a mut Mover, stats: &'a mut Stats, (most, room): (u64, u64)) -> Self {
        Self {
            peak: mover.allocated.bytes(),
            mover,
            stats,
            room,
            most,
            done: 0,
            packed: false,
            watch: None,
            copying: Duration::ZERO,
            publishing: Duration::ZERO,
            last: Instant::now(),
        }
    }

    /// Adds the elapsed CPU time to the cost of preparing and submitting copies.
    pub fn copied(&mut self) {
        let time = self.lap();
        self.copying += time;
    }

    /// Adds the elapsed CPU time to the cost of updating the data used for drawing.
    pub fn published(&mut self) {
        let time = self.lap();
        self.publishing += time;
    }

    fn lap(&mut self) -> Duration {
        let now = Instant::now();
        now - std::mem::replace(&mut self.last, now)
    }

    /// Lets the benchmark record a GPU timestamp at this point in the command sequence.
    pub fn mark(&self, encoder: &mut w::CommandEncoder, done: &'static str) {
        if let Some(watch) = self.watch {
            watch.gpu(encoder, done);
        }
    }

    /// Reserves the full page size if the move can proceed. A nonzero budget allows one oversized
    /// page as the first move so it never has to wait for a higher limit.
    pub fn take(&mut self, bytes: u64) -> bool {
        let fits = self.most > 0 && (self.done == 0 || self.done + bytes <= self.most);
        if fits {
            self.done += bytes;
        }
        fits
    }

    /// Reserves and returns as many of the requested bytes as fit in the remaining budget. Request
    /// a multiple of four bytes.
    pub fn take_some(&mut self, bytes: u64) -> u64 {
        let left = self.most.saturating_sub(self.done) / 4 * 4;
        let taken = bytes.min(left);
        self.done += taken;
        taken
    }

    /// Returns whether the budget covers at least one more 32-bit word.
    pub fn open(&self) -> bool {
        self.most.saturating_sub(self.done) >= 4
    }

    /// Requests a larger buffer. On `None`, retry each update or call [`Self::give_up`] to let
    /// other models proceed.
    pub fn grow(
        &mut self,
        model: u64,
        device: &w::Device,
        size: u64,
    ) -> Option<(PageBuffer, Temporary)> {
        let now = self.mover.replacing.bytes();
        let fits = now == 0 || now + size <= TOGETHER.min(self.room);
        let turn = self.mover.claim.is_none_or(|claim| claim == model);
        if turn && fits && self.open() {
            self.mover.claim = None;
            return Some(self.replacement(device, size));
        }
        self.mover.claim.get_or_insert(model);
        None
    }

    /// Releases this model's place in line for a larger buffer.
    pub fn give_up(&mut self, model: u64) {
        self.mover.claim.take_if(|claim| *claim == model);
    }

    /// Starts a shrink only if budget remains, no replacement is in use and no model is waiting to
    /// grow.
    pub fn shrink(&mut self, device: &w::Device, size: u64) -> Option<(PageBuffer, Temporary)> {
        let free = self.mover.replacing.bytes() == 0 && self.mover.claim.is_none();
        (free && self.open()).then(|| self.replacement(device, size))
    }

    fn replacement(&mut self, device: &w::Device, size: u64) -> (PageBuffer, Temporary) {
        let buffer = PageBuffer::new(device, size, &self.mover.allocated);
        self.peak = self.peak.max(self.mover.allocated.bytes());
        (buffer, self.temporary(size))
    }

    /// Counts `size` bytes as temporary replacement memory until the returned value is dropped.
    pub fn temporary(&self, size: u64) -> Temporary {
        Temporary {
            _moving: self.mover.moving.reserve(size),
            _replacing: self.mover.replacing.reserve(size),
        }
    }

    /// Returns at least `bytes` of scratch space. Finish using it in this submission because the
    /// next model can reuse it.
    pub fn scratch(&mut self, device: &w::Device, queue: &w::Queue, bytes: u64) -> w::Buffer {
        self.packed = true;
        let current = &mut self.mover.scratch;
        if let Some(small) = current.take_if(|own| own.buffer.raw.size() < bytes) {
            small.retire();
        }
        let scratch = current.get_or_insert_with(|| Scratch {
            buffer: PageBuffer::new(device, bytes, &self.mover.allocated),
            moving: self.mover.moving.reserve(bytes),
            queue: queue.clone(),
        });
        let raw = scratch.buffer.raw.clone();
        self.peak = self.peak.max(self.mover.allocated.bytes());
        raw
    }
}
