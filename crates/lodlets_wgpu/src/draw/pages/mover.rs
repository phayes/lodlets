//! Shares the cost of moving triangle pages fairly between all models.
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

/// Most bytes of replacement buffers that can exist together. A larger one has to be alone.
const TOGETHER: u64 = 8 << 20;

/// A buffer for triangle pages that counts towards the total of all page buffers.
pub(super) struct PageBuffer {
    pub raw: w::Buffer,
    /// Keep this until the GPU no longer uses the buffer.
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

/// Moves the triangle pages of any number of models. Keep one for all models that share a
/// memory budget.
pub(crate) struct Mover {
    /// Bytes of all triangle page buffers, including temporary ones.
    allocated: Memory,
    /// Bytes of temporary buffers.
    moving: Memory,
    /// Bytes of buffers that are being filled, and of replaced ones that the GPU still uses.
    replacing: Memory,
    /// Holds pages on their way to another place in the same buffer.
    scratch: Option<(PageBuffer, Reserved)>,
    /// The model that gets the next replacement buffer, if one had to wait.
    claim: Option<u64>,
    /// The first model with at least this ID goes first in the next update.
    turn: u64,
}

impl Mover {
    /// Pass where to count all triangle page buffers and the temporary ones among them.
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

    /// Publishes the arrivals and evictions of all models and continues their moves. Call this
    /// once per update, before preparing any camera. Pass all models, each with the bytes of
    /// its directory and of all pages that are loaded or requested.
    ///
    /// `most` limits the bytes to move and clear. Zero stops all moves. `room` is the number of
    /// free bytes in the memory budget.
    ///
    /// Adds moved bytes and changes of buffers to `stats`.
    pub fn update(
        &mut self,
        stats: &mut Stats,
        (most, room): (u64, u64),
        models: &mut [(Arc<Geometry>, u64)],
        watch: Option<&dyn Watch>,
    ) -> Used {
        // Take turns, so that one busy model can't use up the budget in every update.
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
        let packed = work.packed;

        // The GPU can still use the scratch buffer for everything that was submitted so far.
        if !packed && let Some((buffer, reserved)) = self.scratch.take() {
            let counts = (buffer.held, reserved);
            match models.first() {
                Some((model, _)) => model.queue().on_submitted_work_done(move || drop(counts)),
                None => drop(counts),
            }
        }
        used
    }
}

/// What one update of a [`Mover`] needed.
pub(crate) struct Used {
    /// Most bytes of triangle page buffers that existed at any time.
    pub peak: u64,
    /// Bytes moved and cleared. Stays within the limit, except for a single larger page.
    #[cfg_attr(not(test), expect(dead_code))]
    pub done: u64,
}

/// What is left of the limits for one update.
pub(super) struct Work<'a> {
    mover: &'a mut Mover,
    pub stats: &'a mut Stats,
    /// Free bytes in the memory budget.
    pub room: u64,
    /// Most bytes to move and clear. Zero stops both.
    most: u64,
    /// Bytes moved and cleared so far.
    done: u64,
    /// Most bytes of page buffers so far.
    peak: u64,
    /// Whether any model used the scratch buffer.
    packed: bool,
    pub watch: Option<&'a dyn Watch>,
    /// CPU time for recording and submitting copies, and for telling shaders about them.
    copying: Duration,
    publishing: Duration,
    /// When the last of these steps ended.
    last: Instant,
}

/// Memory counts for a buffer that isn't the one being drawn, until the GPU is done with it.
pub(super) struct Temporary {
    _moving: Reserved,
    _replacing: Reserved,
}

impl<'a> Work<'a> {
    /// Pass the most bytes to move and the free bytes in the memory budget.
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

    /// Counts the CPU time since the last step as copying.
    pub fn copied(&mut self) {
        let time = self.lap();
        self.copying += time;
    }

    /// Counts the CPU time since the last step as publishing.
    pub fn published(&mut self) {
        let time = self.lap();
        self.publishing += time;
    }

    fn lap(&mut self) -> Duration {
        let now = Instant::now();
        now - std::mem::replace(&mut self.last, now)
    }

    /// Tells a benchmark that the commands of a step are complete.
    pub fn mark(&self, encoder: &mut w::CommandEncoder, done: &'static str) {
        if let Some(watch) = self.watch {
            watch.gpu(encoder, done);
        }
    }

    /// Charges a whole page and returns `true` if the move can proceed. With a nonzero budget,
    /// the first move may exceed the limit so even a large page can make progress.
    pub fn take(&mut self, bytes: u64) -> bool {
        let fits = self.most > 0 && (self.done == 0 || self.done + bytes <= self.most);
        if fits {
            self.done += bytes;
        }
        fits
    }

    /// Pass a multiple of four bytes. Returns and charges the portion that fits, rounded down
    /// to a whole number of 32-bit words.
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

    /// Returns a larger buffer for this model, or `None` if it has to wait for those of other
    /// models. Ask again in every update until it succeeds, or call [`Self::give_up`].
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

    /// Lets other models go first if this one no longer wants a larger buffer.
    pub fn give_up(&mut self, model: u64) {
        self.mover.claim.take_if(|claim| *claim == model);
    }

    /// Returns a smaller buffer if nobody needs the memory for a larger one.
    pub fn shrink(&mut self, device: &w::Device, size: u64) -> Option<(PageBuffer, Temporary)> {
        let free = self.mover.replacing.bytes() == 0 && self.mover.claim.is_none();
        (free && self.open()).then(|| self.replacement(device, size))
    }

    fn replacement(&mut self, device: &w::Device, size: u64) -> (PageBuffer, Temporary) {
        let buffer = PageBuffer::new(device, size, &self.mover.allocated);
        self.peak = self.peak.max(self.mover.allocated.bytes());
        (buffer, self.temporary(size))
    }

    /// Counts a buffer of this size as temporary until the result is dropped.
    pub fn temporary(&self, size: u64) -> Temporary {
        Temporary {
            _moving: self.mover.moving.reserve(size),
            _replacing: self.mover.replacing.reserve(size),
        }
    }

    /// Returns a buffer with room for this many bytes. All models share it, so use it only
    /// within the current submission.
    pub fn scratch(&mut self, device: &w::Device, queue: &w::Queue, bytes: u64) -> w::Buffer {
        self.packed = true;
        let old = self.mover.scratch.take_if(|(b, _)| b.raw.size() < bytes);
        if let Some((buffer, reserved)) = old {
            let used = (buffer.held, reserved);
            queue.on_submitted_work_done(move || drop(used));
        }
        if self.mover.scratch.is_none() {
            let buffer = PageBuffer::new(device, bytes, &self.mover.allocated);
            self.peak = self.peak.max(self.mover.allocated.bytes());
            self.mover.scratch = Some((buffer, self.mover.moving.reserve(bytes)));
        }
        let (buffer, _) = self.mover.scratch.as_ref().expect("allocated above");
        buffer.raw.clone()
    }
}
