//! Shares one memory budget among requested voxel levels, texture mips and geometry pages.
//!
//! 1. Add a model with [`Streamer::add`]. Its coarsest voxels are ready at once.
//! 2. Draw with [`StreamedVoxels::current`]. The GPU works out which voxels each view wants, and
//!    draws the nearest coarser ones until they are loaded.
//! 3. Collect what the views want in [`Wants`]. The LODlets renderer does
//!    this for you.
//! 4. Call [`Streamer::update`] once per frame, before drawing.
use crate::buffer::binding_limit;
use crate::draw::{
    pages::{self, Geometry, Mover},
    textures::Chain,
};
use crate::voxels::{
    Error,
    draw::{Field, Memory, ModelVoxels, Pipelines, Reserved, VoxelSource, Voxels, Want},
};
use lodlets::file::TrianglePage;
use lodlets::{StoredLevel, StoredVoxels, ids::ViewId};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, HashMap},
    future::Future,
    pin::Pin,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError, Weak,
        atomic::{AtomicBool, Ordering},
        mpsc::{Receiver, Sender, channel},
    },
    task::{Context, Poll, Waker},
    time::{Duration, Instant},
};
use wgpu as w;

/// Reports after which levels that nobody wants anymore are dropped.
const KEEP: u64 = 120;
/// Let fine geometry from a previous camera position go after a shorter pause.
const KEEP_PAGE: u64 = 24;
/// Age, model, part and level. On ties, children and finer levels leave first.
type Spare = (u64, u64, usize, Reverse<usize>);
/// Frames without being drawn after which a view no longer wants anything.
const IDLE: u32 = 30;
/// The wait before trying a failed read again. It doubles with each failure in a row.
const RETRY: Duration = Duration::from_millis(250);
/// How often the wait can double.
const DOUBLINGS: u32 = 6;

/// Loads one level. It mostly waits for the file, and then unpacks the data.
pub type Job = Pin<Box<dyn Future<Output = ()> + Send>>;

/// Runs a [`Job`] in the background.
pub type Spawn = Arc<dyn Fn(Job) + Send + Sync>;

pub use lodlets::selection::Residency;

/// Memory and upload budgets for [`Loader::update`](crate::draw::Loader::update).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    /// GPU memory for triangles, voxels and textures, in bytes. The default is 256 MiB.
    ///
    /// The coarsest geometry, voxels and textures of each model always stay loaded, even if they need more than this.
    /// So do models that were baked on the GPU.
    ///
    /// This budget excludes unused space in shared GPU buffers. A new buffer for
    /// triangles has 25 to 50% extra space, but is never larger than the whole model. Small
    /// allocations and unloading can leave more.
    pub memory_bytes: u64,
    /// Per-frame upload budget in bytes. Defaults to 16 MiB. The first level can exceed the
    /// budget because each level uploads in full.
    ///
    /// Moving triangle pages and clearing replacement buffers share a separate budget of the
    /// same size, but at least four bytes. The first whole page moved can exceed that budget. New detail may have to
    /// wait for space. Set this to zero to stop both uploads and moves.
    pub upload_bytes: u64,
    /// Concurrent load limit across all models. Defaults to 32 and treats zero as one. Ready
    /// triangle pages waiting for space or coarser pages count toward `Stats::jobs` but release
    /// their load slots. A model with this many waiting pages pauses new triangle reads.
    pub jobs: usize,
    /// Memory for levels on their way to the GPU, in bytes. Levels that need more than this are
    /// never loaded. The default is 128 MiB.
    pub staging_bytes: u64,
    /// Memory for data read from files, in bytes. Levels that need more than this are never
    /// loaded. The default is 128 MiB.
    pub compressed_bytes: u64,
    /// Start no new loads. Those already running still finish.
    pub paused: bool,
    /// Request every model at full detail. Check [`Stats::pending`] before capturing.
    pub load_all: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            memory_bytes: 256 << 20,
            upload_bytes: 16 << 20,
            jobs: 32,
            staging_bytes: 128 << 20,
            compressed_bytes: 128 << 20,
            paused: false,
            load_all: false,
        }
    }
}

/// Current streaming activity and totals since the loader was created.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Parts awaiting more detail, including those requested before they appear.
    pub coarse_parts: usize,
    /// Triangle pages in GPU memory, including inline and coarse pages.
    pub pages_loaded: usize,
    /// Pages requested by any camera, or explicitly requested for residency.
    pub pages_wanted: usize,
    /// Wanted pages that have not arrived.
    pub pages_missing: usize,
    /// GPU data in resident triangle pages and selection tables, without alignment gaps.
    pub triangle_bytes: u64,
    /// GPU bytes that would be used by exactly the pages wanted now and selection tables.
    pub triangle_wanted_bytes: u64,
    /// Most GPU bytes allocated to triangle page buffers during this update, including unused
    /// space and temporary buffers.
    pub triangle_buffer_bytes: u64,
    /// GPU bytes used by temporary triangle buffers at the end of this update. Memory use can
    /// exceed the budget while pages move. New loads can wait for this space so existing detail
    /// stays visible.
    pub temporary_bytes: u64,
    /// Total bytes copied to rearrange or resize triangle buffers. Counts each page move once
    /// and excludes uploads and clears.
    pub moved_bytes: u64,
    /// Total number of times a larger triangle buffer took over from a smaller one.
    pub buffers_grown: u64,
    /// Total number of times a smaller triangle buffer took over from a larger one.
    pub buffers_shrunk: u64,
    /// Number of times packing began because no single gap could hold a waiting triangle page.
    pub buffers_packed: u64,
    /// Decoded bytes of ready fields from streamed voxel sources.
    pub voxel_bytes: u64,
    /// Ready texture chains including the retained fallback for a higher resolution image.
    pub texture_bytes: u64,
    /// Parts still missing detail for `Keep` or `load_all`. Failed or blocked reads count too.
    pub pending: usize,
    /// Loads running now, including those waiting for their upload.
    pub jobs: usize,
    /// Bytes of data on their way to the GPU.
    pub staging_bytes: u64,
    /// Bytes of files being read or unpacked.
    pub compressed_bytes: u64,
    /// How many times levels were loaded.
    pub loaded: u64,
    pub loaded_bytes: u64,
    /// How many times levels were dropped.
    pub dropped: u64,
    /// Loads that were stopped because nobody wanted the level anymore.
    pub cancelled: u64,
    /// Reads that failed. They are tried again after a while.
    pub failed: u64,
    /// Levels with damaged data. They are never loaded again.
    pub damaged: u64,
}

/// Receives CPU timings and GPU timing markers for streaming benchmarks.
#[doc(hidden)]
pub trait Watch {
    /// Reports CPU time for one occurrence of a step. A step may repeat in an update.
    fn cpu(&self, step: &'static str, time: Duration);

    /// Record a timestamp after the commands for `done`. The `start` marker begins a new sequence
    /// of measurements.
    fn gpu(&self, encoder: &mut w::CommandEncoder, done: &'static str);
}

type PageRanks = HashMap<(u64, usize), usize>;

#[derive(Debug, Default)]
pub(crate) struct ShadowPages {
    layers: Vec<(ViewId, PageRanks)>,
}
impl ShadowPages {
    fn update(&mut self, views: &[(ViewId, Option<u64>)]) {
        if !self
            .layers
            .iter()
            .map(|(id, _)| id)
            .eq(views.iter().map(|(id, _)| id))
        {
            let mut old = std::mem::take(&mut self.layers)
                .into_iter()
                .collect::<HashMap<_, _>>();
            self.layers = views
                .iter()
                .map(|&(id, _)| (id, old.remove(&id).unwrap_or_default()))
                .collect();
        }
        for ((_, requests), &(_, drawn)) in self.layers.iter_mut().zip(views) {
            if drawn.is_some() {
                requests.clear();
            }
        }
    }

    pub(crate) fn record(&mut self, mut mask: u64, key: (u64, usize), rank: u32) {
        // The final bit covers all remaining views, as in meshlet visibility masks.
        let rank = (!(rank & 0x7fff_ffff)) as usize;
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if i == 63 {
                for (_, requests) in self.layers.iter_mut().skip(i) {
                    requests.insert(key, rank);
                }
            } else if let Some((_, requests)) = self.layers.get_mut(i) {
                requests.insert(key, rank);
            }
        }
    }
}

/// The levels that each view wants.
#[derive(Debug, Default)]
pub struct Wants {
    /// What each view wants, and for how many frames in a row it hasn't been drawn.
    views: HashMap<ViewId, (Vec<Want>, u32)>,
    /// Set by each report.
    fresh: bool,
    shadow_pages: HashMap<ViewId, ShadowPages>,
}

impl Wants {
    /// Replaces everything that a view wanted before.
    pub fn replace(&mut self, view: ViewId, wants: Vec<Want>) {
        self.views.entry(view).or_default().0 = wants;
        self.fresh = true;
    }

    /// Forgets views that are gone. Call this once per frame, and pass whether each view was
    /// drawn. Otherwise their voxels stay loaded.
    ///
    /// A view is forgotten after 30 frames without being drawn, so views don't have to be drawn
    /// in every frame.
    pub fn retain(&mut self, drawn: impl Fn(ViewId) -> bool) {
        self.views.retain(|&view, (_, idle)| {
            *idle = if drawn(view) { 0 } else { *idle + 1 };
            *idle < IDLE
        });
        self.shadow_pages
            .retain(|id, _| self.views.contains_key(id));
    }

    /// Cached layers keep their requests even if lights change order between frames.
    pub(crate) fn shadow_pages(
        &mut self,
        camera: ViewId,
        views: &[(ViewId, Option<u64>)],
    ) -> &mut ShadowPages {
        let held = self.shadow_pages.entry(camera).or_default();
        held.update(views);
        held
    }

    /// The finest level that any view wants of each part.
    fn merge(&self) -> HashMap<(u64, usize), usize> {
        let mut merged = HashMap::new();
        for want in self.views.values().flat_map(|(wants, _)| wants) {
            let level = merged.entry((want.model, want.part)).or_insert(want.level);
            *level = want.level.min(*level);
        }
        for pages in self.shadow_pages.values() {
            for (_, requests) in &pages.layers {
                for (&key, &rank) in requests {
                    let level = merged.entry(key).or_insert(rank);
                    *level = (*level).min(rank);
                }
            }
        }
        merged
    }
}

/// A model whose voxels a [`Streamer`] loads and drops. It stops when you drop this.
pub struct StreamedVoxels(Mutex<Arc<ModelVoxels>>);

#[cfg(test)]
impl From<Arc<ModelVoxels>> for StreamedVoxels {
    fn from(model: Arc<ModelVoxels>) -> Self {
        Self(Mutex::new(model))
    }
}

impl StreamedVoxels {
    /// The voxels to draw. They only change in [`Streamer::update`].
    pub fn current(&self) -> Arc<ModelVoxels> {
        lock(&self.0).clone()
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Loads and drops the levels of any number of models that share a memory budget. Threads can
/// share it.
pub struct Streamer {
    state: Mutex<State>,
    spawn: Spawn,
    /// Memory that is never freed while its model exists.
    fixed: Memory,
    /// Memory of voxels that can be dropped, or are being loaded.
    streamed: Memory,
    /// Tracks temporary GPU allocations while triangle pages move or buffers change size.
    moving: Memory,
    /// Total GPU memory for triangle page buffers, including unused space and temporary buffers.
    page_buffers: Memory,
}

struct State {
    models: BTreeMap<u64, Model>,
    /// Counts reports, so that voxels don't get old while the GPU is behind.
    clock: u64,
    /// Number of the next job.
    next: u64,
    done: Receiver<Done>,
    reply: Sender<Done>,
    stats: Stats,
    /// Shares the page movement budget across models.
    mover: Mover,
}

struct Model {
    voxels: Weak<StreamedVoxels>,
    /// `None` for parts that need no streaming.
    parts: Vec<Option<Part>>,
    geometry: Weak<Geometry>,
    mode: Residency,
    small: bool,
    triangle_bytes: u64,
    pinned_pages: usize,
}

impl Model {
    /// Counts each loaded or requested triangle page once, in bytes. The caller accounts for
    /// pages that always stay loaded separately.
    fn page_bytes(&self) -> u64 {
        let parts = self.parts.iter().flatten();
        let pages = parts.filter_map(|part| match &part.stored {
            Stored::Page(page) if part.loaded == 0 || part.target == 0 => Some(page.gpu_bytes()),
            _ => None,
        });
        pages.sum()
    }

    /// A parent that is waiting to retry must have room to restart. Otherwise a full
    /// queue of children waiting for that parent could block the retry indefinitely.
    fn can_start(&self, p: usize) -> bool {
        let Some(Part {
            stored: Stored::Page(page),
            ..
        }) = &self.parts[p]
        else {
            return true;
        };
        let Some(g) = self.geometry.upgrade() else {
            return false;
        };
        page.parents.iter().all(|&i| {
            self.parts[g.feedback.first + i]
                .as_ref()
                .is_none_or(|parent| parent.loaded == 0 || parent.job.is_some())
        })
    }
}

#[derive(Clone)]
enum Stored {
    Voxels(StoredVoxels),
    Texture(Chain),
    Page(Arc<TrianglePage>),
}

struct Part {
    stored: Stored,
    /// The coarsest level with voxels, which always stays loaded.
    pinned: usize,
    /// The finest level that isn't known to be damaged.
    intact: usize,
    /// This level and all coarser ones are ready to draw.
    loaded: usize,
    /// The finest level worth loading now.
    target: usize,
    wanted: bool,
    /// When each level was last within the target.
    used: Vec<u64>,
    /// Failed reads in a row, and when to try again.
    failures: u32,
    retry: Option<Instant>,
    /// Whether a warning about voxels that are too large was logged.
    warned: bool,
    job: Option<Running>,
}

/// A load in progress. Dropping it stops the load.
struct Running {
    id: u64,
    level: usize,
    /// Moves to the voxels when they are uploaded.
    memory: Option<Reserved>,
    cancel: Arc<Cancel>,
    /// The loaded voxels, still mapped, and when they arrived.
    ready: Option<(w::Buffer, u64)>,
    /// The page is ready but needs buffer space or a coarser page before it can be drawn.
    waits: bool,
}

impl Drop for Running {
    fn drop(&mut self) {
        self.cancel.stop();
    }
}

/// The result of a job.
struct Done {
    model: u64,
    part: usize,
    job: u64,
    result: Result<w::Buffer, Error>,
}

impl Streamer {
    /// Pass how to run jobs, or `None` to start a thread for each one.
    pub fn new(spawn: Option<Spawn>) -> Self {
        let threads = || -> Spawn {
            Arc::new(|job| {
                let name = std::thread::Builder::new().name("Voxlets loading".into());
                // A job that can't start reports a failure when it's dropped.
                drop(name.spawn(move || pollster::block_on(job)));
            })
        };
        let (reply, done) = channel();
        let [moving, page_buffers] = [(); 2].map(|_| Memory::default());
        Self {
            state: Mutex::new(State {
                models: BTreeMap::new(),
                clock: 0,
                next: 0,
                done,
                reply,
                stats: Stats::default(),
                mover: Mover::new(page_buffers.clone(), moving.clone()),
            }),
            spawn: spawn.unwrap_or_else(threads),
            fixed: Memory::default(),
            streamed: Memory::default(),
            moving,
            page_buffers,
        }
    }

    /// Returns the shared memory counter for all triangle page buffers.
    pub(crate) fn page_buffers(&self) -> &Memory {
        &self.page_buffers
    }

    /// Returns GPU bytes reserved across all models, including pending loads and temporary
    /// buffers for triangle page moves. Unused capacity in shared buffers is excluded from this
    /// count and from [`Settings::memory_bytes`].
    pub fn bytes(&self) -> u64 {
        self.fixed.bytes() + self.streamed.bytes() + self.moving.bytes()
    }

    pub fn pinned_bytes(&self) -> u64 {
        self.fixed.bytes()
    }

    /// Prepares a model for drawing. Its finer voxels are loaded when a view wants them.
    ///
    /// This copies the coarsest voxels, so call it from a background thread if an app is drawing.
    /// Returns the same errors as [`ModelVoxels::new`].
    pub fn add<'a>(
        &self,
        device: &w::Device,
        pipelines: &Pipelines,
        parts: impl IntoIterator<Item = VoxelSource<'a>>,
    ) -> anyhow::Result<Arc<StreamedVoxels>> {
        let sources: Vec<_> = parts.into_iter().collect();
        let stored = sources.iter().map(|source| match source.voxels {
            Some(Voxels::Stored(stored)) => Some(stored.clone()),
            _ => None,
        });
        let stored: Vec<_> = stored.collect();
        let voxels = ModelVoxels::within(&self.fixed, device, pipelines, sources)?;
        let parts = stored.into_iter().enumerate().map(|(p, stored)| {
            let stored = stored?;
            let pinned = stored.coarsest();
            Some(Part {
                pinned,
                intact: 0,
                loaded: voxels.loaded_level(p),
                target: pinned,
                wanted: false,
                used: vec![0; stored.levels().len()],
                failures: 0,
                retry: None,
                warned: false,
                job: None,
                stored: Stored::Voxels(stored),
            })
        });
        let parts = parts.collect();

        let id = voxels.id();
        let shared = Arc::new(StreamedVoxels(Mutex::new(voxels.into())));
        let model = Model {
            voxels: Arc::downgrade(&shared),
            parts,
            geometry: Weak::new(),
            mode: Residency::Stream,
            small: false,
            triangle_bytes: 0,
            pinned_pages: 0,
        };
        lock(&self.state).models.insert(id, model);
        Ok(shared)
    }

    /// Add the texture slots after the voxel parts, in material index order.
    pub(crate) fn textures(
        &self,
        model: u64,
        bytes: u64,
        chains: impl Iterator<Item = Option<Chain>>,
    ) -> Reserved {
        let parts = chains.map(|chain| {
            let chain = chain?;
            let pinned = chain.image.first();
            Some(Part {
                pinned,
                intact: 0,
                loaded: pinned,
                target: pinned,
                wanted: false,
                used: vec![0; pinned],
                failures: 0,
                retry: None,
                warned: false,
                job: None,
                stored: Stored::Texture(chain),
            })
        });
        lock(&self.state)
            .models
            .get_mut(&model)
            .expect("new model")
            .parts
            .extend(parts);
        self.fixed.reserve(bytes)
    }

    pub(crate) fn triangles(
        &self,
        id: u64,
        geometry: Option<&Arc<Geometry>>,
        fixed: u64,
        inline: usize,
        base: u64,
    ) -> Reserved {
        let mut state = lock(&self.state);
        let model = state.models.get_mut(&id).expect("new model");
        model.triangle_bytes = fixed;
        model.pinned_pages = inline;
        if let Some(g) = geometry {
            model.geometry = Arc::downgrade(g);
            assert_eq!(model.parts.len(), g.feedback.first);
            model.pinned_pages = g.pages.iter().filter(|p| p.pinned).count();
            for page in &g.pages {
                model.parts.push((!page.pinned).then(|| Part {
                    stored: Stored::Page(page.clone()),
                    pinned: 1,
                    intact: 0,
                    loaded: 1,
                    target: 1,
                    wanted: false,
                    used: vec![0],
                    failures: 0,
                    retry: None,
                    warned: false,
                    job: None,
                }));
            }
        }
        let extra = model
            .parts
            .iter()
            .flatten()
            .flat_map(Part::sizes)
            .sum::<u64>();
        model.small = fixed + extra + base <= 4 << 20;
        self.fixed.reserve(fixed)
    }

    pub(crate) fn mode(&self, id: u64, mode: Residency) {
        if let Some(m) = lock(&self.state).models.get_mut(&id) {
            m.mode = mode;
        }
    }
    pub(crate) fn complete(&self, id: u64) -> bool {
        lock(&self.state)
            .models
            .get(&id)
            .is_some_and(|m| m.parts.iter().flatten().all(|part| part.loaded == 0))
    }

    /// Loads and drops voxels and texture levels according to what the views want. Call this once per frame, before
    /// drawing anything, and submit work to the GPU afterwards. This also updates triangle pages.
    /// Pass `None` for `watch` unless benchmarking individual steps.
    pub fn update(
        &self,
        (device, pipelines): (&w::Device, &Pipelines),
        wants: &mut Wants,
        settings: &Settings,
        watch: Option<&dyn Watch>,
    ) -> Stats {
        let mut last = Instant::now();
        let mut lap = |step| {
            let now = Instant::now();
            if let Some(watch) = watch {
                watch.cpu(step, now - last);
            }
            last = now;
        };
        let mut state = lock(&self.state);
        let state = &mut *state;
        state.models.retain(|_, m| m.voxels.strong_count() > 0);
        state.receive();

        // Work out what should be loaded, and give up on everything else.
        if std::mem::take(&mut wants.fresh) || wants.views.is_empty() {
            state.clock += 1;
        }
        let keep_bytes = state
            .models
            .values()
            .filter(|m| settings.load_all || m.mode == Residency::Keep)
            .flat_map(|m| m.parts.iter().flatten())
            .flat_map(Part::sizes)
            .sum();
        let room = settings
            .memory_bytes
            .saturating_sub(self.fixed.bytes())
            .max(keep_bytes);
        let merged = wants.merge();
        let order = state.aim(&merged, room, (binding_limit(device), settings));
        state.cancel();
        lap("load: choose");

        state.publish(pipelines, settings.upload_bytes);
        lap("load: hand over arrivals");
        let spare = state.trim(room);
        if !settings.paused {
            self.start(state, device, &order, room, settings, spare);
        }
        lap("load: start reads");

        // All models share one budget for moving pages, separate from the upload budget.
        // A nonzero copy budget must allow at least one 32-bit word.
        let most = match settings.upload_bytes {
            0 => 0,
            most => most.max(4),
        };
        let free = room.saturating_sub(self.streamed.bytes());
        let models = state.models.values().filter_map(|model| {
            let g = model.geometry.upgrade()?;
            let bytes = g.pinned + model.page_bytes();
            Some((g, bytes))
        });
        let mut models: Vec<_> = models.collect();
        let used = state
            .mover
            .update(&mut state.stats, (most, free), &mut models, watch);
        let mut stats = state.stats;
        stats.triangle_buffer_bytes = used.peak;
        stats.temporary_bytes = self.moving.bytes();
        for model in state.models.values() {
            stats.pages_loaded += model.pinned_pages;
            stats.pages_wanted += model.pinned_pages;
            stats.triangle_bytes += model.triangle_bytes;
            stats.triangle_wanted_bytes += model.triangle_bytes;
            for p in model.parts.iter().flatten() {
                match &p.stored {
                    Stored::Texture(chain) => {
                        stats.texture_bytes += chain.image.gpu_bytes(p.pinned);
                        if p.loaded < p.pinned {
                            stats.texture_bytes += chain.image.gpu_bytes(p.loaded);
                        }
                    }
                    Stored::Voxels(_) => {
                        stats.voxel_bytes += (p.loaded..=p.pinned)
                            .map(|level| p.bytes(level))
                            .sum::<u64>();
                    }
                    Stored::Page(_) => {}
                }
                if let Stored::Page(page) = &p.stored {
                    stats.pages_wanted += usize::from(p.wanted);
                    stats.pages_loaded += usize::from(p.loaded == 0);
                    stats.pages_missing += usize::from(p.wanted && p.loaded != 0);
                    if p.wanted {
                        stats.triangle_wanted_bytes += page.gpu_bytes();
                    }
                    if p.loaded == 0 {
                        stats.triangle_bytes += page.gpu_bytes();
                    }
                }
                if (model.mode == Residency::Keep || settings.load_all) && p.loaded > 0 {
                    stats.pending += 1;
                }
            }
        }
        let parts = state.parts();
        for (_, _, part) in parts {
            let job = part.job.as_ref();
            stats.jobs += usize::from(job.is_some());
            let (staging, compressed) = part.in_flight();
            stats.staging_bytes += staging;
            stats.compressed_bytes += compressed;
        }
        let coarse = merged.iter().filter(|((model, part), want)| {
            let part = state
                .models
                .get(model)
                .and_then(|m| m.parts.get(*part)?.as_ref());
            part.is_some_and(|part| {
                if matches!(part.stored, Stored::Page(_)) {
                    part.loaded > 0
                } else {
                    **want < part.loaded
                }
            })
        });
        stats.coarse_parts = coarse.count();
        stats
    }

    /// Starts loading what is missing from the target, in this order, as far as limits allow.
    fn start(
        &self,
        state: &mut State,
        device: &w::Device,
        order: &[(u64, usize, usize)],
        room: u64,
        settings: &Settings,
        mut spare: Vec<Spare>,
    ) {
        let now = Instant::now();
        let most_jobs = settings.jobs.max(1);

        // Count waiting pages per model so other models can use the available slots.
        let (mut jobs, mut waiting) = (0, HashMap::<_, usize>::new());
        for (model, _, part) in state.parts() {
            match &part.job {
                Some(job) if job.waits => *waiting.entry(model).or_default() += 1,
                Some(_) => jobs += 1,
                None => {}
            }
        }
        let flying = state.parts().map(|(.., part)| part.in_flight());
        let (mut staging, mut compressed) =
            flying.fold((0, 0), |sum, own| (sum.0 + own.0, sum.1 + own.1));
        for &(model, p, level) in order {
            if !state.models[&model].can_start(p) {
                continue;
            }
            let part = state.part(model, p);
            let waits = part.retry.is_some_and(|retry| now < retry);
            if part.loaded <= level || part.job.is_some() || waits {
                continue;
            }
            // Pause triangle reads for this model once its waiting pages reach the job limit.
            let held = waiting.get(&model).copied().unwrap_or(0);
            if matches!(part.stored, Stored::Page(_)) && held >= most_jobs {
                continue;
            }

            // Keep the order, instead of filling the gap with something less urgent.
            let bytes = part.staging(level);
            let cost = part.cost(level);
            if bytes == 0 {
                continue;
            }
            let unread = part.unread(level);
            let stored = part.stored.clone();
            if jobs >= most_jobs
                || staging + bytes > settings.staging_bytes
                || compressed + unread > settings.compressed_bytes
            {
                break;
            }
            // Defer new loads while temporary buffers take up space so existing detail can stay
            // visible.
            let moving = self.moving.bytes();
            if moving > 0 && self.streamed.bytes() + moving + cost > room {
                return;
            }
            while self.streamed.bytes() + cost > room {
                // Frames can hold on to dropped voxels a little longer. Try again later.
                let Some(entry) = spare.pop() else { return };
                state.evict(entry);
            }

            let cancel = Arc::new(Cancel::default());
            let reply = Reply {
                to: state.reply.clone(),
                place: Some((model, p, state.next)),
            };
            state.part(model, p).job = Some(Running {
                id: state.next,
                level,
                memory: Some(self.streamed.reserve(cost)),
                cancel: cancel.clone(),
                ready: None,
                waits: false,
            });
            state.next += 1;
            jobs += 1;
            staging += bytes;
            compressed += unread;
            let device = device.clone();
            let load = async move {
                reply.send(match stored {
                    Stored::Voxels(stored) => load(&device, &stored.levels()[level]).await,
                    Stored::Texture(chain) => chain.read(&device, level).await,
                    Stored::Page(page) => pages::read(&device, &page).await,
                })
            };
            (self.spawn)(Box::pin(Stoppable {
                job: Some(Box::pin(load)),
                cancel,
            }));
        }
    }
}

impl State {
    fn parts(&self) -> impl Iterator<Item = (u64, usize, &Part)> {
        self.models.iter().flat_map(|(&id, model)| {
            let parts = model.parts.iter().enumerate();
            parts.filter_map(move |(p, part)| Some((id, p, part.as_ref()?)))
        })
    }

    /// Bytes of all voxels that can be dropped, including those being loaded. Leaves out dropped
    /// ones that unfinished frames still use.
    fn bytes(&self) -> u64 {
        let parts = self.parts().map(|(.., part)| {
            let loaded: u64 = (part.loaded..part.pinned).map(|k| part.cost(k)).sum();
            loaded + part.job.as_ref().map_or(0, |job| part.cost(job.level))
        });
        parts.sum()
    }

    /// Panics if the model or part is unknown.
    fn part(&mut self, model: u64, part: usize) -> &mut Part {
        let model = self.models.get_mut(&model).expect("the model exists");
        model.parts[part].as_mut().expect("the part is streamed")
    }

    /// Takes the results of finished jobs. Those of cancelled jobs are discarded.
    fn receive(&mut self) {
        while let Ok(done) = self.done.try_recv() {
            let model = self.models.get_mut(&done.model);
            let Some(Some(part)) = model.and_then(|m| m.parts.get_mut(done.part)) else {
                continue;
            };
            let Some(job) = part.job.as_mut().filter(|job| job.id == done.job) else {
                continue;
            };
            let level = job.level;
            match done.result {
                Ok(buffer) => {
                    job.ready = Some((buffer, self.next));
                    self.next += 1;
                    part.failures = 0;
                    part.retry = None;
                }
                Err(Error::Io(error)) => {
                    let wait = RETRY * (1 << part.failures.min(DOUBLINGS));
                    tracing::warn!("detail couldn't be read, trying again in {wait:?}: {error}");
                    part.failures += 1;
                    part.retry = Some(Instant::now() + wait);
                    part.job = None;
                    self.stats.failed += 1;
                }
                Err(error) => {
                    tracing::error!("some detail can't be used, drawing coarser levels: {error}");
                    part.intact = level + 1;
                    part.job = None;
                    self.stats.damaged += 1;
                }
            }
        }
    }

    /// Sets the target of every part from the levels that views want. Returns the levels in
    /// the order in which to load them, with their model and part.
    fn aim(
        &mut self,
        wants: &HashMap<(u64, usize), usize>,
        room: u64,
        (most, settings): (u64, &Settings),
    ) -> Vec<(u64, usize, usize)> {
        let most = most.min(settings.staging_bytes);
        let clock = self.clock;
        // A jittered view can request detail on alternate reports. Let an existing
        // read finish across one gap, after every current request, using spare room.
        const FINISH: u8 = 6;
        // Work from requests alone, so a full cache does not repeatedly change winners.
        // Larger projected errors win among camera pages. Shadow requests and speculative
        // detail for small models follow. Coarser replacements inherit the best priority.
        let mut candidates = Vec::new();
        let mut arenas = HashMap::new();
        for (&id, model) in &mut self.models {
            let keep = settings.load_all || model.mode == Residency::Keep;
            let auto = model.mode == Residency::Auto && model.small;
            let geometry = model.geometry.upgrade();
            let mut ranks = vec![];
            if let Some(g) = &geometry {
                arenas.insert(id, (g.feedback.first, g.capacity));
                ranks = vec![usize::MAX; g.pages.len()];
                for i in (0..g.pages.len()).rev() {
                    if let Some(&rank) = wants.get(&(id, g.feedback.first + i)) {
                        ranks[i] = ranks[i].min(rank);
                    }
                    for &parent in &g.pages[i].parents {
                        ranks[parent] = ranks[parent].min(ranks[i]);
                    }
                }
            }
            for (p, part) in model.parts.iter_mut().enumerate() {
                let Some(part) = part else { continue };
                part.target = part.pinned;
                part.wanted = false;
                let mut finest = part.intact;
                for k in (0..part.pinned).rev() {
                    if part.staging(k) > most || part.unread(k) > settings.compressed_bytes {
                        finest = finest.max(k + 1);
                        break;
                    }
                }
                let request = wants.get(&(id, p)).copied();
                let (want, rank) = if matches!(&part.stored, Stored::Page(_)) {
                    let Some(g) = geometry.as_ref() else { continue };
                    let rank = ranks[p - g.feedback.first];
                    (usize::from(rank == usize::MAX), Some(rank))
                } else {
                    (request.unwrap_or(part.pinned), None)
                };
                let target = if auto || keep { 0 } else { want };
                part.wanted = target < part.pinned;
                if target < finest && !part.warned && part.intact < finest {
                    tracing::warn!("detail exceeds device or streaming limits");
                    part.warned = true;
                }
                let requested = target.max(finest);
                let mut first = requested;
                if let Some(job) = &part.job
                    && clock - part.used[job.level] <= 1
                {
                    first = first.min(job.level.max(finest));
                }
                for level in (first..part.pinned).rev() {
                    let (class, priority) = if level < requested {
                        (FINISH, 0)
                    } else if keep {
                        (0, 0)
                    } else if level < want {
                        (5, usize::MAX - level)
                    } else if let Some(rank) = rank {
                        (if rank < 1 << 31 { 2 } else { 4 }, rank)
                    } else {
                        (
                            if level > want { 1 } else { 3 },
                            usize::MAX - (level - want),
                        )
                    };
                    candidates.push((class, priority, id, p, std::cmp::Reverse(level)));
                }
            }
        }
        candidates.sort_unstable();
        let mut order = Vec::new();
        let mut room = room;
        for (class, _, model, p, std::cmp::Reverse(level)) in candidates {
            let parts = &self.models[&model].parts;
            let part = parts[p].as_ref().unwrap();
            let cost = part.cost(level);
            if cost > room || part.target != level + 1 {
                continue;
            }
            if let Stored::Page(page) = &part.stored {
                let (first, left) = arenas.get_mut(&model).unwrap();
                if cost > *left
                    || page
                        .parents
                        .iter()
                        .any(|&i| parts[*first + i].as_ref().is_some_and(|p| p.target != 0))
                {
                    continue;
                }
                *left -= cost;
            }
            room -= cost;
            let part = self.part(model, p);
            part.target = level;
            if class != FINISH {
                part.used[level] = clock;
                order.push((model, p, level));
            }
        }
        order
    }

    /// Cancel jobs outside the target and blocked descendants, coarsest first.
    fn cancel(&mut self) {
        for model in self.models.values_mut() {
            for i in 0..model.parts.len() {
                let Some(part) = &model.parts[i] else {
                    continue;
                };
                if let Some(job) = &part.job
                    && (job.level < part.target || !model.can_start(i))
                {
                    model.parts[i].as_mut().unwrap().job = None;
                    self.stats.cancelled += 1;
                }
            }
        }
    }

    /// Hands loaded levels to the GPU in the order in which they arrived.
    fn publish(&mut self, pipelines: &Pipelines, most: u64) {
        let ready = self.parts().filter_map(|(model, p, part)| {
            let (_, arrived) = part.job.as_ref()?.ready.as_ref()?;
            Some((*arrived, model, p))
        });
        let mut ready: Vec<_> = ready.collect();
        ready.sort_unstable();

        let mut sent = 0;
        for (_, model, p) in ready {
            let Some(voxels) = self.models[&model].voxels.upgrade() else {
                continue;
            };
            let geometry = self.models[&model].geometry.upgrade();
            if let Stored::Page(page) = &self.models[&model].parts[p].as_ref().unwrap().stored {
                let Some(g) = geometry.as_ref() else { continue };
                if page.parents.iter().any(|&i| {
                    self.models[&model].parts[g.feedback.first + i]
                        .as_ref()
                        .is_some_and(|p| p.loaded != 0)
                }) {
                    // Free the read slot while the coarser page waits to load.
                    if let Some(job) = &mut self.part(model, p).job {
                        job.waits = true;
                    }
                    continue;
                }
            }
            let part = self.part(model, p);
            let job = part.job.as_ref();
            let bytes = job.map_or(0, |job| part.bytes(job.level));
            if most == 0 || (sent > 0 && sent + bytes > most) {
                break;
            }
            let Some(mut job) = part.job.take() else {
                continue;
            };
            // Keep the upload ready for another attempt. Draw coarser detail until the page
            // fits.
            if matches!(part.stored, Stored::Page(_))
                && let Some(g) = &geometry
                && !g.place(p - g.feedback.first)
            {
                job.waits = true;
                part.job = Some(job);
                continue;
            }
            let (Some((buffer, _)), Some(memory)) = (job.ready.take(), job.memory.take()) else {
                continue;
            };
            sent += bytes;
            buffer.unmap();
            part.loaded = match &part.stored {
                Stored::Voxels(stored) => {
                    let packed = stored.levels()[job.level].packed();
                    let field = Field::new(pipelines, (&buffer, packed), memory);
                    replace(&voxels, p, job.level, Some(field))
                }
                Stored::Page(_) => {
                    let g = geometry.unwrap();
                    g.load(p - g.feedback.first, buffer, memory);
                    0
                }
                Stored::Texture(chain) => {
                    chain.grow(job.level, &buffer, memory);
                    job.level
                }
            };
            self.stats.loaded += 1;
            self.stats.loaded_bytes += bytes;
        }
    }

    /// Free old levels and make sure a model's cached pages plus its entire target
    /// still fit one binding. Sort the spare list once, including across a camera jump.
    fn trim(&mut self, room: u64) -> Vec<Spare> {
        let mut spare = vec![];
        let mut pressure = HashMap::new();
        for (&id, model) in &self.models {
            let bytes = model.page_bytes();
            for (p, part) in model.parts.iter().enumerate() {
                let Some(part) = part else { continue };
                for level in part.loaded..part.target {
                    if part.bytes(level) > 0 {
                        spare.push((self.clock - part.used[level], id, p, Reverse(level)));
                    }
                }
            }
            if let Some(g) = model.geometry.upgrade()
                && bytes > g.capacity
            {
                pressure.insert(id, bytes - g.capacity);
            }
        }
        if spare.is_empty() {
            return spare;
        }
        spare.sort_unstable();
        let mut used = self.bytes();
        let mut kept = vec![];
        for entry @ (age, id, p, Reverse(level)) in spare.into_iter().rev() {
            let part = self.models[&id].parts[p].as_ref().unwrap();
            let page = matches!(part.stored, Stored::Page(_));
            let keep = if page { KEEP_PAGE } else { KEEP };
            let over = page && pressure.get(&id).is_some_and(|&n| n > 0);
            if age <= keep && used <= room && !over {
                kept.push(entry);
                continue;
            }
            let bytes = part.cost(level);
            if over {
                let left = pressure.get_mut(&id).unwrap();
                *left = left.saturating_sub(bytes);
            }
            used = used.saturating_sub(bytes);
            self.evict(entry);
        }
        kept.reverse();
        kept
    }

    fn evict(&mut self, (_, model, p, Reverse(level)): Spare) {
        let voxels = self.models[&model].voxels.upgrade();
        let geometry = self.models[&model].geometry.upgrade();
        let part = self.part(model, p);
        part.loaded = match (&part.stored, voxels) {
            (Stored::Voxels(_), Some(voxels)) => replace(&voxels, p, level, None),
            (Stored::Page(_), Some(_)) => {
                if let Some(g) = geometry {
                    g.evict(p - g.feedback.first);
                }
                1
            }
            (Stored::Texture(chain), Some(_)) => {
                chain.shrink(level);
                level + 1
            }
            (_, None) => part.pinned,
        };
        self.stats.dropped += 1;
    }
}

/// Changes one level of a model. Returns the part's new [`ModelVoxels::loaded_level`].
fn replace(voxels: &StreamedVoxels, part: usize, level: usize, field: Option<Arc<Field>>) -> usize {
    let mut current = lock(&voxels.0);
    // Frames that are already prepared keep the old list.
    let mut next = ModelVoxels::clone(&current);
    next.replace(part, level, field);
    let loaded = next.loaded_level(part);
    *current = next.into();
    loaded
}

impl Part {
    /// Bytes that a level needs on the GPU. Zero for an empty one.
    fn bytes(&self, level: usize) -> u64 {
        match &self.stored {
            Stored::Voxels(stored) => {
                let entry = &stored.levels()[level].entry;
                entry.bounds.map_or(0, |_| entry.field_bytes.into())
            }
            Stored::Texture(chain) => chain.image.info().bytes(level),
            Stored::Page(page) => page.gpu_bytes(),
        }
    }

    fn staging(&self, level: usize) -> u64 {
        match &self.stored {
            Stored::Texture(chain) => chain.staging(level),
            _ => self.bytes(level),
        }
    }

    fn unread(&self, level: usize) -> u64 {
        match &self.stored {
            Stored::Voxels(stored) => stored.levels()[level].unread(),
            Stored::Texture(chain) => chain.image.unread(level),
            Stored::Page(page) => page.unread(),
        }
    }

    /// A larger allocation includes its own copy of the pinned texture tail.
    fn cost(&self, level: usize) -> u64 {
        match &self.stored {
            Stored::Texture(chain) if level + 1 == self.pinned => chain.image.gpu_bytes(level),
            _ => self.bytes(level),
        }
    }

    /// The bytes of every level that can be dropped, finest first.
    fn sizes(&self) -> Vec<u64> {
        (0..self.pinned).map(|level| self.cost(level)).collect()
    }

    /// Bytes on their way to the GPU, and bytes being read or unpacked.
    fn in_flight(&self) -> (u64, u64) {
        self.job.as_ref().map_or((0, 0), |job| {
            let unread = if job.ready.is_some() {
                0
            } else {
                self.unread(job.level)
            };
            (self.staging(job.level), unread)
        })
    }
}

/// Reads and unpacks one size of voxels into a buffer that is still mapped.
async fn load(device: &w::Device, level: &StoredLevel) -> Result<w::Buffer, Error> {
    let stored = level.read().await?;

    // Mapping gives the buffer memory that this thread can write without holding up the app.
    let buffer = device.create_buffer(&w::BufferDescriptor {
        label: Some("Voxlets model voxels"),
        size: level.entry.field_bytes.into(),
        usage: w::BufferUsages::COPY_SRC,
        mapped_at_creation: true,
    });
    let mut view = buffer
        .get_mapped_range_mut(..)
        .map_err(std::io::Error::other)?;
    let mut at = 0;
    stored.decode(|bytes| {
        view.slice(at..at + bytes.len()).copy_from_slice(bytes);
        at += bytes.len();
    })?;
    drop(view);
    Ok(buffer)
}

/// Sends the result of a job. Reports a failure if the job never gets that far.
struct Reply {
    to: Sender<Done>,
    /// Model, part and number of the job, until the result is sent.
    place: Option<(u64, usize, u64)>,
}

impl Reply {
    fn send(mut self, result: Result<w::Buffer, Error>) {
        self.put(result);
    }

    fn put(&mut self, result: Result<w::Buffer, Error>) {
        if let Some((model, part, job)) = self.place.take() {
            // Nobody listens once the streamer is gone.
            let _ = self.to.send(Done {
                model,
                part,
                job,
                result,
            });
        }
    }
}

impl Drop for Reply {
    fn drop(&mut self) {
        let error = std::io::Error::other("loading stopped early");
        self.put(Err(error.into()));
    }
}

/// Tells a job to stop.
#[derive(Default)]
struct Cancel {
    stopped: AtomicBool,
    waker: Mutex<Option<Waker>>,
}

impl Cancel {
    fn stop(&self) {
        self.stopped.store(true, Ordering::SeqCst);
        if let Some(waker) = lock(&self.waker).take() {
            waker.wake();
        }
    }
}

/// A job that drops its work as soon as it's cancelled, even while it waits for a file.
struct Stoppable {
    job: Option<Job>,
    cancel: Arc<Cancel>,
}

impl Future for Stoppable {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, context: &mut Context) -> Poll<()> {
        // Leave the waker before checking, so that a cancellation in between isn't missed.
        *lock(&self.cancel.waker) = Some(context.waker().clone());
        if self.cancel.stopped.load(Ordering::SeqCst) {
            self.job = None;
        }
        match &mut self.job {
            Some(job) => job.as_mut().poll(context),
            None => Poll::Ready(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lodlets::selection::{Choice, choose};

    #[test]
    fn cached_page_requests_follow_lights_across_reordering() {
        let mut wants = Wants::default();
        let [camera, a, b] = [0, 1, 2].map(|i| ViewId([i, 0, 0]));
        let layers = wants.shadow_pages(camera, &[(a, Some(1)), (b, Some(2))]);
        layers.record(1, (8, 11), 100);
        layers.record(2, (8, 12), 150);
        wants.shadow_pages(camera, &[(b, None), (a, Some(1))]);
        assert_eq!(wants.merge(), HashMap::from([((8, 12), !150u32 as usize)]));
        wants.shadow_pages(camera, &[(b, Some(2))]);
        assert!(wants.merge().is_empty());

        let mut many: Vec<_> = (1..=65).map(|i| (ViewId([i, 0, 0]), Some(i))).collect();
        wants
            .shadow_pages(camera, &many)
            .record(1 << 63, (8, 13), 200);
        many[64].1 = None;
        wants.shadow_pages(camera, &many);
        assert_eq!(wants.merge(), HashMap::from([((8, 13), !200u32 as usize)]));
    }

    fn part(want: Option<usize>, sizes: &[u64]) -> Choice {
        Choice {
            want,
            finest: 0,
            sizes: sizes.into(),
        }
    }

    #[test]
    fn the_coarsest_shortfall_is_loaded_first() {
        // The first part wants its finest level, and the second one is happy with the next.
        let parts = [
            part(Some(0), &[64, 16, 4]),
            part(Some(1), &[64, 16, 4]),
            part(None, &[1, 1, 1]),
        ];
        let all = [(0, 2), (0, 1), (1, 2), (0, 0), (1, 1)];
        assert_eq!(choose(&parts, 1000), all);
        assert_eq!(choose(&parts, 104), all);
    }

    #[test]
    fn a_level_that_does_not_fit_ends_only_its_own_part() {
        let parts = [part(Some(0), &[64, 16, 4]), part(Some(1), &[64, 16, 4])];
        // One byte too few for the finest level of the first part.
        assert_eq!(choose(&parts, 87), [(0, 2), (0, 1), (1, 2), (1, 1)]);
        assert_eq!(choose(&parts, 23), [(0, 2), (0, 1)]);
        assert_eq!(choose(&parts, 19), [(0, 2), (1, 2)]);
        assert_eq!(choose(&parts, 3), []);

        // Nothing finer is loaded either, even if it's smaller.
        let odd = [part(Some(0), &[1, 50, 4])];
        assert_eq!(choose(&odd, 20), [(0, 2)]);
    }

    #[test]
    fn levels_out_of_reach_are_never_chosen() {
        let mut parts = [part(Some(0), &[8, 4, 2])];
        parts[0].finest = 1;
        assert_eq!(choose(&parts, 100), [(0, 2), (0, 1)]);
        parts[0].finest = 3;
        assert_eq!(choose(&parts, 100), []);
        // The coarsest voxels are always loaded, so there is nothing to do for them.
        for want in [3, 4, usize::MAX] {
            assert_eq!(choose(&[part(Some(want), &[8, 4, 2])], 100), []);
        }
        assert_eq!(choose(&[part(Some(0), &[])], 100), []);
    }

    #[test]
    fn views_share_the_finest_level_they_want() {
        let mut wants = Wants::default();
        let want = |model, part, level| Want { model, part, level };
        let [near, far] = [1, 2].map(|id| ViewId([id, 0, 0]));
        wants.replace(near, vec![want(5, 0, 1), want(5, 1, 3)]);
        wants.replace(far, vec![want(5, 0, 4), want(6, 0, 2)]);
        let expected = [((5, 0), 1), ((5, 1), 3), ((6, 0), 2)];
        assert_eq!(wants.merge(), expected.into());

        // A new report replaces the old one.
        wants.replace(near, vec![want(5, 1, 0)]);
        let both = [((5, 0), 4), ((5, 1), 0), ((6, 0), 2)].into();
        assert_eq!(wants.merge(), both);

        // A view that is drawn only now and then keeps what it wants.
        for frame in 0..100 {
            wants.retain(|view| view == near || frame % 30 == 0);
            assert_eq!(wants.merge(), both, "frame {frame}");
        }

        // It wasn't drawn in the last 9 frames. After 21 more, it wants nothing.
        for _ in 0..21 {
            assert_eq!(wants.merge(), both);
            wants.retain(|view| view == near);
        }
        assert_eq!(wants.merge(), [((5, 1), 0)].into());
    }

    #[test]
    fn a_cancelled_job_stops_waiting() {
        // This never finishes on its own.
        let held = Arc::new(());
        let cancel = Arc::new(Cancel::default());
        let inside = held.clone();
        let job = Stoppable {
            job: Some(Box::pin(async move {
                std::future::pending::<()>().await;
                drop(inside);
            })),
            cancel: cancel.clone(),
        };
        let thread = std::thread::spawn(move || pollster::block_on(job));
        while lock(&cancel.waker).is_none() {
            std::thread::yield_now();
        }
        assert_eq!(Arc::strong_count(&held), 2);
        cancel.stop();
        thread.join().unwrap();
        assert_eq!(Arc::strong_count(&held), 1);
    }
}
