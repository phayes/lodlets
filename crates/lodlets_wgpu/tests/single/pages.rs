//! Checks that triangle data stays intact as pages leave gaps, move and change buffers. Run
//! these GPU tests with `--ignored`.
use super::{file::File, formats, program, programs};
use crate::{
    bake::GpuBaker,
    draw::{
        DrawModel, Loader, Residency, Source, StreamStats, Streaming, ViewId, Wants,
        pages::{self, Geometry, Mover, Used},
    },
    voxels::draw::{Memory, Want},
};
use glam::{Mat4, Vec3};
use lodlets::{
    Material, Mesh, ModelConfig, ModelFile, ModelPlan, Placement, SourceModel, Surface, Vertex,
    cpu::CpuBaker,
};
use std::sync::{Arc, OnceLock};
use wgpu as w;

/// Budget for page moves per update, in bytes. Each test page is about 8 KiB.
const MOST: u64 = 32 << 10;
/// Number of updates allowed for the buffer to finish shrinking after demand drops.
const LONG: usize = 400;

/// Builds a rippled square with enough triangles to span many pages.
fn baked() -> Vec<u8> {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    let bake = || {
        const SIDE: u32 = 96;
        let vertices = (0..=SIDE).flat_map(|z| {
            (0..=SIDE).map(move |x| {
                let [x, z] = [x, z].map(|n| n as f32 / SIDE as f32);
                let y = 0.05 * (31. * x).sin() * (23. * z).cos() + 0.02 * (97. * x * z).sin();
                Vertex {
                    normal: Vec3::Y,
                    ..Vertex::at(Vec3::new(x, y, z))
                }
            })
        });
        let faces = (0..SIDE * SIDE).flat_map(|i| {
            let a = i / SIDE * (SIDE + 1) + i % SIDE;
            let b = a + SIDE + 1;
            [[a, b, a + 1], [a + 1, b, b + 1]]
        });
        let mesh = Mesh {
            vertices: vertices.collect(),
            colors: vec![],
            faces: faces.collect(),
            material: 0,
        };
        let mut model = SourceModel::default();
        model.scene.materials = vec![Material {
            part_name: Some("Wood".into()),
            ..Default::default()
        }];
        model.scene.placements = vec![Placement {
            surface: 0,
            transform: Mat4::IDENTITY,
            color: None,
            node: 0,
            node_name: None,
            node_part: None,
        }];
        model.scene.surfaces = vec![Surface {
            name: None,
            part_name: None,
            mesh_part: None,
            material: 0,
            vertex_colors: false,
            triangles: mesh.faces.len() as u32,
            bounds: (Vec3::new(0., -0.1, 0.), Vec3::new(1., 0.1, 1.)),
        }];
        model.meshes = vec![mesh];
        let mut config = ModelConfig::from_yaml("parts: { Wood: { lod: [meshlets] } }").unwrap();
        config.meshlets.group_size = 4;
        config.meshlets.max_triangles = 32;
        config.meshlets.max_vertices = 32;
        let plan = ModelPlan::new(&model.scene, &config).unwrap();
        let baker = CpuBaker::default();
        let file = baker.bake(&model, &plan, &config, [3; 16]).unwrap();
        let mut bytes = vec![];
        file.write_with_page_bytes(&mut bytes, 8192).unwrap();
        bytes
    };
    BYTES.get_or_init(bake).clone()
}

/// Test models that share one budget for moving triangle pages.
struct Bed {
    device: w::Device,
    models: Vec<Arc<DrawModel>>,
    loader: Loader,
    contents: Vec<Vec<u32>>,
    stats: StreamStats,
    mover: Mover,
    moving: Memory,
    held: Memory,
    /// Bytes each model needs for its directory and all loaded or requested pages, including pinned
    /// pages.
    expected: Vec<u64>,
    /// Index of the model selected for single-model operations.
    at: usize,
    /// Free bytes in the memory budget.
    room: u64,
}

impl Bed {
    /// Loads one test model. Set `most` to request a storage buffer binding limit in bytes, or pass
    /// `None` for the default.
    fn new(most: Option<u64>) -> Self {
        Self::with(most, 1)
    }

    fn with(most: Option<u64>, count: usize) -> Self {
        Self::open(baked(), most, count)
    }

    /// Loads `count` independent models from the same file.
    fn open(bytes: Vec<u8>, most: Option<u64>, count: usize) -> Self {
        let options = w::InstanceDescriptor::new_without_display_handle_from_env();
        let instance = w::Instance::new(options);
        let adapter = w::util::initialize_adapter_from_env_or_default(&instance, None);
        let adapter = pollster::block_on(adapter).unwrap();
        let mut options = GpuBaker::device_options(&adapter, false);
        if let Some(most) = most {
            options.required_limits.max_storage_buffer_binding_size = most;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&options)).unwrap();

        let file = pollster::block_on(ModelFile::open(File::new(bytes))).unwrap();
        let contents = file.pages().iter();
        let contents = contents.map(|page| pollster::block_on(page.read()).unwrap().words);
        let contents = contents.collect();
        let loader = Loader::new(formats(), programs(program().unwrap()).unwrap(), None);
        let source = Source::File(file);
        let load = || {
            let mut loading = loader
                .start_with(&source, (&device, &queue), Residency::Stream)
                .unwrap();
            loop {
                if let Some(model) = loading.advance().unwrap() {
                    break model;
                }
                device.poll(w::PollType::wait_indefinitely()).unwrap();
            }
        };
        let models: Vec<_> = (0..count).map(|_| load()).collect();
        let pinned = models[0].geometry.as_ref().unwrap().pinned;
        let moving = Memory::default();
        let mover = Mover::new(loader.streamer.page_buffers().clone(), moving.clone());
        let mut own = Self {
            device,
            loader,
            contents,
            stats: StreamStats::default(),
            mover,
            moving,
            held: Memory::default(),
            expected: vec![pinned; count],
            models,
            at: 0,
            room: u64::MAX,
        };
        for at in 0..count {
            own.at = at;
            own.check();
        }
        own.at = 0;
        own
    }

    fn geometry(&self) -> &Arc<Geometry> {
        self.geometry_of(self.at)
    }

    fn geometry_of(&self, model: usize) -> &Arc<Geometry> {
        self.models[model].geometry.as_ref().unwrap()
    }

    fn expected(&self) -> u64 {
        self.expected[self.at]
    }

    /// Number of models currently growing or shrinking their buffers.
    fn resizing(&self) -> usize {
        let models = (0..self.models.len()).map(|i| self.geometry_of(i).growing());
        models.flatten().count()
    }

    /// Combined size of all pages and the directory in bytes.
    fn full(&self) -> u64 {
        let pages = self.pages().into_iter().map(|page| self.bytes(page));
        self.geometry().pinned + pages.sum::<u64>()
    }

    fn check(&self) {
        self.geometry().check(&self.contents);
    }

    /// Returns the indices of pages the streamer can evict.
    fn pages(&self) -> Vec<usize> {
        let pages = self.geometry().pages.iter().enumerate();
        pages.filter(|(_, p)| !p.pinned).map(|(i, _)| i).collect()
    }

    fn bytes(&self, page: usize) -> u64 {
        self.geometry().pages[page].gpu_bytes()
    }

    fn try_load(&self, page: usize) -> bool {
        let geometry = self.geometry();
        if !geometry.place(page) {
            return false;
        }
        let buffer = pages::read(&self.device, &geometry.pages[page]);
        let buffer = pollster::block_on(buffer).unwrap();
        buffer.unmap();
        geometry.load(page, buffer, self.held.reserve(self.bytes(page)));
        true
    }

    /// Queues a page that has yet to be counted in `expected`. Returns the number of updates
    /// spent waiting for space. Panics if the wait reaches 100 updates.
    fn load(&mut self, page: usize) -> usize {
        self.expected[self.at] += self.bytes(page);
        let mut waited = 0;
        while !self.try_load(page) {
            self.flush();
            self.check();
            waited += 1;
            assert!(waited < 100, "page {page} never gets a place");
        }
        waited
    }

    /// Counts all missing pages in `expected` before loading any of them. Returns their
    /// indices.
    fn expect_all(&mut self) -> Vec<usize> {
        let loaded = self.geometry().loaded();
        let missing: Vec<_> = self.pages().into_iter().filter(|&p| !loaded[p]).collect();
        self.expected[self.at] += missing.iter().map(|&page| self.bytes(page)).sum::<u64>();
        missing
    }

    fn evict(&mut self, page: usize) {
        self.expected[self.at] -= self.bytes(page);
        self.geometry().evict(page);
    }

    /// Runs one update and returns the bytes moved. Panics if the work exceeds `MOST`.
    fn flush(&mut self) -> u64 {
        self.flush_with(MOST)
    }

    fn flush_with(&mut self, most: u64) -> u64 {
        let before = self.stats.moved_bytes;
        let used = self.update(most);
        assert!(used.done <= most, "too much work in one update");
        let moved = self.stats.moved_bytes - before;
        assert!(moved <= most);

        // After the GPU finishes, only current and temporary buffers should remain.
        self.wait();
        let sizes = (0..self.models.len()).map(|i| self.geometry_of(i).size());
        let allocated = self.loader.streamer.page_buffers().bytes();
        assert_eq!(allocated, sizes.sum::<u64>() + self.moving.bytes());
        moved
    }

    /// Runs one update without waiting for the GPU. Memory that the GPU may still use stays counted
    /// until the next call to [`Self::wait`].
    fn update(&mut self, most: u64) -> Used {
        let allocated = self.loader.streamer.page_buffers();
        let start = allocated.bytes();
        let models = self.models.iter().zip(&self.expected);
        let models = models.map(|(m, &bytes)| (m.geometry.clone().unwrap(), bytes));
        let mut models: Vec<_> = models.collect();
        let limits = (most, self.room);
        let used = self
            .mover
            .update(&mut self.stats, limits, &mut models, None);
        assert!(used.peak >= start.max(allocated.bytes()));
        used
    }

    /// Waits until the GPU has finished everything so far.
    fn wait(&self) {
        self.device.poll(w::PollType::wait_indefinitely()).unwrap();
    }

    /// Removes a model that nothing else uses.
    fn remove(&mut self, model: usize) {
        self.expected.remove(model);
        let model = Arc::into_inner(self.models.remove(model)).expect("the last reference");
        let geometry = model.geometry.as_ref().map(Arc::downgrade).unwrap();
        drop(model);
        assert_eq!(geometry.strong_count(), 0);
    }

    /// Waits for any resize to finish, then checks the page data and temporary memory count.
    fn finish(&mut self) {
        for _ in 0..LONG {
            self.flush();
            if self.resizing() == 0 {
                self.flush();
                assert_eq!(
                    self.moving.bytes(),
                    0,
                    "a temporary buffer is still counted"
                );
                return self.check();
            }
        }
        panic!("the buffer never changed");
    }

    fn load_all(&mut self) {
        for page in self.pages() {
            self.load(page);
        }
        self.finish();
    }
}

/// At the device size limit, moving a few pages should create a gap large enough for a new
/// page.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn a_page_that_fits_no_gap_moves_only_a_few_others() {
    let total: u64 = {
        let bed = Bed::new(None);
        bed.pages().iter().map(|&page| bed.bytes(page)).sum()
    };
    let limit = (total / 2).next_multiple_of(256);
    let mut bed = Bed::new(Some(limit));
    let pages = bed.pages();
    let capacity = bed.geometry().capacity + bed.geometry().pinned;

    // Fill the streaming allowance, then remove every third page to create scattered gaps.
    let mut loaded = vec![];
    for &page in &pages {
        if bed.expected() + bed.bytes(page) <= capacity {
            bed.load(page);
            loaded.push(page);
        }
    }
    bed.finish();
    let (dropped, _): (Vec<_>, Vec<_>) = loaded.iter().enumerate().partition(|(i, _)| i % 3 == 0);
    for (_, &page) in dropped {
        bed.evict(page);
    }
    bed.flush();
    bed.check();

    // Try pages in reverse order and measure how much data moves the first time a page needs a
    // larger gap.
    let mut moved = None;
    for &page in pages.iter().rev() {
        if bed.geometry().loaded()[page] || bed.expected() + bed.bytes(page) > capacity {
            continue;
        }
        let before = bed.stats;
        bed.load(page);
        if bed.stats.buffers_packed > before.buffers_packed {
            moved.get_or_insert(bed.stats.moved_bytes - before.moved_bytes);
        }
        bed.flush();
        bed.check();
    }
    let moved = moved.expect("every page found a gap");
    eprintln!("moved {moved} of {} bytes", bed.expected());
    assert!(0 < moved && moved < bed.expected() / 4);

    // Randomly evict and reload pages to check that each request finds space within the wait
    // limit.
    let mut state = 5u64;
    let mut random = |most: usize| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as usize % most
    };
    let mut longest = 0;
    for _ in 0..300 {
        let page = pages[random(pages.len())];
        if bed.geometry().loaded()[page] {
            bed.evict(page);
        } else if bed.expected() + bed.bytes(page) <= capacity {
            longest = longest.max(bed.load(page));
        }
        bed.flush();
        bed.check();
    }
    eprintln!("waited for up to {longest} updates, {:?}", bed.stats);
    assert!(longest > 0);
}

/// Reloading pages that fit the gaps they left should require no moves or resizes.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn pages_that_fit_move_nothing() {
    let mut bed = Bed::new(None);
    bed.load_all();
    let before = bed.stats;
    assert!(before.buffers_grown > 0);
    let pages = bed.pages();
    for round in 0..3 {
        for &page in pages.iter().skip(round).step_by(3) {
            bed.evict(page);
        }
        assert_eq!(bed.flush(), 0);
        bed.check();
        for &page in pages.iter().skip(round).step_by(3) {
            assert_eq!(bed.load(page), 0);
        }
        assert_eq!(bed.flush(), 0);
        bed.check();
    }
    assert_eq!(bed.stats, before);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn a_buffer_shrinks_only_after_a_long_pause() {
    let mut bed = Bed::new(None);
    bed.load_all();
    let grown = bed.stats.buffers_grown;
    let pages = bed.pages();

    // Repeatedly drop below half capacity and restore the pages before shrinking should start.
    let drop = |bed: &mut Bed| {
        for (i, &page) in pages.iter().enumerate() {
            if i % 4 != 3 {
                bed.evict(page);
            }
        }
    };
    let restore = |bed: &mut Bed| {
        for page in &pages {
            if !bed.geometry().loaded()[*page] {
                bed.load(*page);
            }
        }
    };
    let moved = bed.stats.moved_bytes;
    for _ in 0..5 {
        drop(&mut bed);
        for _ in 0..60 {
            bed.flush();
        }
        restore(&mut bed);
        bed.flush();
        bed.check();
    }
    assert_eq!(bed.stats.moved_bytes, moved);
    assert_eq!(
        (bed.stats.buffers_grown, bed.stats.buffers_shrunk),
        (grown, 0)
    );

    // Keep demand low until the first copy into a smaller buffer begins.
    drop(&mut bed);
    let mut updates = 0;
    while bed.geometry().growing() != Some(false) {
        bed.flush();
        bed.check();
        updates += 1;
        assert!(updates < LONG, "the buffer never shrinks");
    }
    assert!(updates > 100);
    // Simulate turning back toward the model. Requesting every page should cancel the shrink.
    let missing = bed.expect_all();
    bed.flush();
    bed.check();
    assert_eq!(bed.geometry().growing(), None);
    let moved = bed.stats.moved_bytes;
    for page in missing {
        assert!(
            bed.try_load(page),
            "the buffer still has room for page {page}"
        );
        bed.flush();
        bed.check();
    }
    assert_eq!(bed.stats.moved_bytes, moved);
    assert_eq!(
        (bed.stats.buffers_grown, bed.stats.buffers_shrunk),
        (grown, 0)
    );

    // Leave demand low long enough for one resize to finish and release temporary memory.
    drop(&mut bed);
    for _ in 0..LONG {
        bed.flush();
        bed.check();
    }
    assert_eq!(
        (bed.stats.buffers_grown, bed.stats.buffers_shrunk),
        (grown, 1)
    );
    assert_eq!(bed.moving.bytes(), 0);
    // A single resize should make room for all requested pages.
    let missing = bed.expect_all();
    bed.finish();
    for page in missing {
        assert!(bed.try_load(page), "page {page} has no room");
    }
    bed.flush();
    bed.check();
    assert_eq!(bed.stats.buffers_grown, grown + 1);
}

/// Loading and evicting pages during a resize must preserve their contents and offsets.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn pages_can_change_while_the_buffer_grows() {
    let mut bed = Bed::new(None);
    let pages = bed.pages();
    let (early, late) = pages.split_at(pages.len() / 3);
    for &page in early {
        bed.load(page);
    }
    bed.finish();

    // Request the remaining pages so growth starts before the first new upload.
    let grown = bed.stats.buffers_grown;
    let ahead: u64 = late.iter().map(|&page| bed.bytes(page)).sum();
    bed.expected[0] += ahead;
    bed.flush();
    bed.check();
    assert_eq!(bed.geometry().growing(), Some(true));
    // The replacement should hold exactly the full model, with no extra space.
    assert_eq!(bed.expected(), bed.full());
    assert_eq!(bed.moving.bytes(), bed.full());

    // A zero budget should pause copying and preserve the data already in both buffers.
    assert_eq!(bed.flush_with(0), 0);
    bed.check();

    let (mut changes, mut round) = (0, 0);
    while bed.geometry().growing().is_some() {
        // Evict an early page, try to load a later one, then request the evicted page again.
        let (old, new) = (early[round % early.len()], late[round % late.len()]);
        if bed.geometry().loaded()[old] {
            bed.geometry().evict(old);
        }
        changes += usize::from(!bed.geometry().loaded()[new] && bed.try_load(new));
        bed.flush();
        bed.check();
        if !bed.geometry().loaded()[old] {
            changes += usize::from(bed.try_load(old));
        }
        bed.flush();
        bed.check();
        round += 1;
        assert!(round < LONG);
    }
    assert!(changes > 2, "{changes} changes in {round} rounds");
    assert_eq!(bed.stats.buffers_grown, grown + 1);
    for &page in &pages {
        while !bed.geometry().loaded()[page] && !bed.try_load(page) {
            bed.flush();
        }
    }
    bed.finish();
    assert!(bed.geometry().loaded().iter().all(|&loaded| loaded));
    assert_eq!(bed.stats.buffers_grown, grown + 1);
}

/// Generates a repeatable sequence of random integers below the supplied limit.
fn random() -> impl FnMut(usize) -> usize {
    let mut state = 11u64;
    move |most| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as usize % most
    }
}

/// While one model grows its buffer, the others must still get turns to move pages.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn a_busy_model_does_not_hold_up_the_others() {
    let limit = (Bed::new(None).full() / 2).next_multiple_of(256);
    let mut bed = Bed::with(Some(limit), 3);
    let pages = bed.pages();
    let capacity = bed.geometry().capacity + bed.geometry().pinned;

    // Fill two buffers close to the device limit so new pages often need a larger gap.
    let most = limit - 1024;
    for at in 1..3 {
        bed.at = at;
        for &page in &pages {
            if bed.expected() + bed.bytes(page) <= most {
                bed.load(page);
            }
        }
        bed.finish();
    }

    // Grow the first buffer while the other models swap random pages in and out.
    bed.at = 0;
    bed.expected[0] = capacity;
    let before = bed.stats;
    let mut random = random();
    let mut waiting = [None; 3];
    let (mut longest, mut arrived, mut updates) = (0, [0; 3], 0);
    while bed.stats.buffers_grown == before.buffers_grown {
        for at in 1..3 {
            bed.at = at;
            let (page, since) = *waiting[at].get_or_insert_with(|| {
                let loaded = bed.geometry().loaded();
                let missing: Vec<_> = pages.iter().filter(|&&p| !loaded[p]).collect();
                (*missing[random(missing.len())], updates)
            });
            if since == updates {
                while bed.expected() + bed.bytes(page) > most {
                    let old = pages[random(pages.len())];
                    if bed.geometry().loaded()[old] {
                        bed.evict(old);
                    }
                }
                bed.expected[at] += bed.bytes(page);
            }
            if bed.try_load(page) {
                longest = longest.max(updates - since);
                arrived[at] += 1;
                waiting[at] = None;
            }
        }
        bed.flush_with(MOST / 2);
        updates += 1;
        let oldest = waiting.iter().flatten().map(|own| updates - own.1).max();
        assert!(oldest.is_none_or(|n| n < 20), "a page waits for too long");
        assert!(updates < LONG);
    }
    let packed = bed.stats.buffers_packed - before.buffers_packed;
    eprintln!("{updates} updates, {packed} packed, up to {longest} waiting, {arrived:?} arrived");
    assert!(updates > 20 && packed > 2);
    assert!(
        arrived[1] > 0 && arrived[2] > 0,
        "a model never gets its turn"
    );
    for at in 0..3 {
        bed.at = at;
        bed.check();
    }
}

/// With no spare memory, models must take turns growing their buffers and all must finish.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn replacement_buffers_wait_for_each_other() {
    let mut bed = Bed::with(None, 3);
    let full = bed.full();
    bed.room = 0;
    let mut missing = vec![];
    for at in 0..3 {
        bed.at = at;
        missing.push(bed.expect_all());
    }
    let mut updates = 0;
    while bed.stats.buffers_grown < 3 {
        bed.flush();
        updates += 1;
        assert!(bed.resizing() <= 1);
        assert!(bed.moving.bytes() <= full);
        assert!(updates as u64 <= 3 * (full / MOST + 3), "{updates} updates");
    }
    for (at, missing) in missing.into_iter().enumerate() {
        bed.at = at;
        assert_eq!(bed.geometry().size(), full);
        for page in missing {
            assert!(bed.try_load(page));
        }
        bed.flush();
        bed.check();
    }
    assert_eq!(bed.stats.buffers_grown, 3);
}

/// Small buffers can grow together, as long as all replacements fit 8 MiB and the free memory.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn small_replacement_buffers_can_overlap() {
    const TOGETHER: u64 = 8 << 20;
    let full = Bed::new(None).full();
    let most = (TOGETHER / full) as usize;
    assert!(most > 2);
    let mut bed = Bed::with(None, most + 2);
    for (room, allowed) in [(0, 1), (2 * full, 2), (u64::MAX, most)] {
        // Ask for everything at once, and copy slowly enough to let all of them start.
        bed.room = room;
        let low = bed.expected[0];
        bed.expected.fill(full);
        let mut together = 0;
        for _ in 0..2 * bed.models.len() {
            bed.flush_with(1024);
            together = together.max(bed.resizing());
            assert!(bed.moving.bytes() <= (allowed as u64 * full).max(full));
        }
        assert_eq!(together, allowed, "with {room} free bytes");

        // Without demand, all of them stop.
        bed.expected.fill(low);
        for _ in 0..20 {
            bed.flush();
        }
        assert_eq!((bed.resizing(), bed.moving.bytes()), (0, 0));
    }
    assert_eq!(bed.stats.buffers_grown, 0);
}

/// Pages that are larger than the limit for one update still move, one at a time.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn a_page_larger_than_the_limit_moves_alone() {
    const SMALL: u64 = 64;
    let limit = (Bed::new(None).full() / 2).next_multiple_of(256);
    let mut bed = Bed::new(Some(limit));
    let pages = bed.pages();
    assert!(pages.iter().all(|&page| bed.bytes(page) > SMALL));

    // Fill the buffer, then remove every third page to scatter the free space.
    let mut loaded = vec![];
    for &page in &pages {
        if bed.expected() + bed.bytes(page) <= limit {
            bed.load(page);
            loaded.push(page);
        }
    }
    bed.finish();
    for &page in loaded.iter().step_by(3) {
        bed.evict(page);
    }

    // Load others until one has to wait for a larger gap.
    let other = pages.iter().filter(|page| !loaded.contains(page));
    let waiting = other.copied().find(|&page| {
        bed.expected[0] += bed.bytes(page);
        assert!(bed.expected() <= limit, "every page found a gap");
        !bed.try_load(page)
    });
    let waiting = waiting.expect("a page has to wait");

    // Nothing moves without a budget.
    assert_eq!(bed.flush_with(0), 0);
    assert!(!bed.try_load(waiting));

    let mut moves = 0;
    while !bed.try_load(waiting) {
        let before = bed.stats.moved_bytes;
        let done = bed.update(SMALL).done;
        bed.wait();
        bed.check();
        assert_eq!(bed.stats.moved_bytes - before, done);
        assert!(
            pages.iter().any(|&page| bed.bytes(page) == done),
            "{done} bytes aren't a single page"
        );
        moves += 1;
        assert!(moves <= pages.len());
    }
    bed.flush();
    bed.check();
    assert!(moves > 0);
}

/// Removing a model during a resize must not hide its buffers while the GPU may still use them.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn a_removed_model_counts_until_the_gpu_is_done() {
    let mut bed = Bed::with(None, 2);
    let full = bed.full();
    bed.room = 0;
    bed.expected[0] = full;
    bed.update(MOST);
    assert_eq!(bed.geometry().growing(), Some(true));
    bed.remove(0);
    assert_eq!(bed.moving.bytes(), full);

    // The other model has to wait for its own replacement until then.
    bed.expected[0] = full;
    bed.update(MOST);
    assert_eq!(bed.geometry().growing(), None);
    bed.wait();
    assert_eq!(bed.moving.bytes(), 0);
    bed.flush();
    assert_eq!(bed.geometry().growing(), Some(true));
}

/// The workspace for packing must stay counted too, even if no model is left.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn packing_space_counts_until_the_gpu_is_done() {
    let mut bed = Bed::new(None);
    bed.load_all();
    for (i, page) in bed.pages().into_iter().enumerate() {
        if i % 8 != 7 {
            bed.evict(page);
        }
    }

    // After a long pause, the remaining pages move together before the buffer shrinks.
    let mut updates = 0;
    while bed.moving.bytes() == 0 {
        bed.wait();
        bed.update(MOST / 4);
        updates += 1;
        assert!(updates < LONG, "no page ever moves");
    }
    assert_eq!(bed.geometry().growing(), None);
    let scratch = bed.moving.bytes();
    bed.remove(0);
    bed.update(MOST);
    assert_eq!(bed.moving.bytes(), scratch);
    bed.wait();
    assert_eq!(bed.moving.bytes(), 0);
    assert_eq!(bed.loader.streamer.page_buffers().bytes(), 0);
}

/// Rapid changes in demand should cancel unnecessary growth and keep at most one replacement active
/// when there is no spare memory.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn quick_changes_of_demand_keep_temporary_memory_small() {
    let mut bed = Bed::with(None, 3);
    let (full, low) = (bed.full(), bed.expected());
    bed.room = 0;

    // Dropping demand should pause copying immediately and eventually cancel growth.
    bed.expected[0] = full;
    bed.flush();
    assert_eq!(bed.geometry().growing(), Some(true));
    bed.expected[0] = low;
    let moved = bed.stats.moved_bytes;
    for _ in 0..10 {
        bed.flush();
    }
    assert_eq!(bed.geometry().growing(), None);
    assert_eq!(bed.stats.moved_bytes, moved);
    assert_eq!((bed.stats.buffers_grown, bed.moving.bytes()), (0, 0));

    // Vary demand and the copy budget to exercise repeated resize requests.
    let mut random = random();
    for _ in 0..600 {
        let at = random(4);
        if at < 3 {
            bed.expected[at] = [low, full / 2, full][random(3)];
        }
        bed.flush_with([MOST, MOST / 4][random(2)]);
        assert!(bed.resizing() <= 1);
        assert!(bed.moving.bytes() <= full);
    }

    // Once demand settles, every model should be able to load all its pages.
    for at in 0..3 {
        bed.at = at;
        bed.expected[at] = low;
        let missing = bed.expect_all();
        for page in missing {
            let mut waited = 0;
            while !bed.try_load(page) {
                bed.flush();
                waited += 1;
                assert!(waited < 100, "page {page} never gets a place");
            }
        }
        bed.flush();
        bed.check();
    }
}

/// Copying updated pages again must count against the move budget without preventing the resize
/// from finishing.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn arrivals_do_not_hold_up_a_replacement_buffer() {
    let mut bed = Bed::new(None);
    let pages = bed.pages();
    let (early, _) = pages.split_at(pages.len() / 2);
    for &page in early {
        bed.load(page);
    }
    bed.finish();
    let before = bed.stats;
    bed.expected[0] = bed.full();

    // Try to reload more data per update than the move budget can cover.
    let most = MOST / 2;
    let mut refused = 0;
    for updates in 0.. {
        let first = updates * 3 % early.len();
        let reloaded = early.iter().cycle().skip(first).take(6);
        for &page in reloaded {
            if bed.geometry().loaded()[page] {
                bed.geometry().evict(page);
            }
            refused += usize::from(!bed.try_load(page));
        }
        bed.flush_with(most);
        bed.check();
        if bed.stats.buffers_grown > before.buffers_grown {
            break;
        }
        assert!(updates < LONG, "the buffer never grows");
    }
    let moved = bed.stats.moved_bytes - before.moved_bytes;
    eprintln!("moved {moved} bytes, {refused} pages had to wait");
    assert!(refused > 0);
    for page in pages {
        while !bed.geometry().loaded()[page] && !bed.try_load(page) {
            bed.flush();
        }
    }
    bed.finish();
}

/// If demand outgrows the planned replacement, cancel the shrink and restart the waiting period.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn a_shrink_stops_when_the_smaller_buffer_would_be_too_small() {
    let mut bed = Bed::new(None);
    bed.load_all();
    let full = bed.full();
    let grown = bed.stats.buffers_grown;
    for (i, page) in bed.pages().into_iter().enumerate() {
        if i % 8 != 7 {
            bed.evict(page);
        }
    }
    let low = bed.expected();
    let wait = |bed: &mut Bed| {
        let mut updates = 0;
        while bed.geometry().growing() != Some(false) {
            bed.flush_with(MOST / 4);
            updates += 1;
            assert!(updates < LONG, "the buffer never shrinks");
        }
        updates
    };
    wait(&mut bed);

    let more = full * 2 / 5;
    assert!(more > low * 3 / 2);
    bed.expected[0] = more;
    bed.flush_with(MOST / 4);
    bed.check();
    assert_eq!(bed.geometry().growing(), None);
    assert_eq!(bed.stats.buffers_shrunk, 0);

    // The new demand still allows a smaller buffer after another waiting period.
    assert!(wait(&mut bed) > 100);
    bed.finish();
    assert_eq!(bed.stats.buffers_shrunk, 1);
    assert!(bed.geometry().size() > more);
    for _ in 0..LONG {
        bed.flush();
    }
    assert_eq!(
        (bed.stats.buffers_grown, bed.stats.buffers_shrunk),
        (grown, 1)
    );
}

/// Measures CPU time for a single page arrival, an eviction and an idle update. Run in release mode
/// on a quiet machine. Set `LODLETS_PAGE_MODEL` to benchmark an additional `.lodlets` file.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn report_the_cost_of_one_small_arrival() {
    const MUCH: u64 = 1 << 30;
    let large = std::env::var_os("LODLETS_PAGE_MODEL").map(|path| std::fs::read(path).unwrap());
    for bytes in [Some(baked()), large].into_iter().flatten() {
        let mut bed = Bed::open(bytes, None, 1);
        let missing = bed.expect_all();
        bed.flush_with(MUCH);
        bed.flush_with(MUCH);
        for page in missing {
            assert!(bed.try_load(page));
        }
        bed.flush_with(MUCH);
        bed.check();

        // Choose a page with no dependants so only one page changes.
        let all = &bed.geometry().pages;
        let needed = |i| all.iter().any(|page| page.parents.contains(&i));
        let pages = bed.pages().into_iter().filter(|&i| !needed(i));
        let page = pages.min_by_key(|&i| bed.bytes(i)).unwrap();
        let mut times = [(); 3].map(|_| vec![]);
        for _ in 0..200 {
            for (kind, times) in times.iter_mut().enumerate() {
                match kind {
                    0 => bed.evict(page),
                    1 => {
                        bed.expected[0] += bed.bytes(page);
                        assert!(bed.try_load(page));
                    }
                    _ => {}
                }
                let mut models = [(bed.geometry().clone(), bed.expected())];
                let start = std::time::Instant::now();
                bed.mover
                    .update(&mut bed.stats, (MUCH, bed.room), &mut models, None);
                times.push(start.elapsed().as_secs_f64() * 1e6);
                bed.device.poll(w::PollType::wait_indefinitely()).unwrap();
            }
        }
        let [evicted, arrived, idle] = times.map(|mut times| {
            times.sort_by(f64::total_cmp);
            (times[100], times[189])
        });
        let own = bed.geometry();
        let meshlets: usize = own.pages.iter().map(|page| page.meshlets.len()).sum();
        eprintln!(
            "{} pages, {meshlets} meshlets, one page of {} bytes\n\
             microseconds (median, p95): arrival {arrived:.1?}, eviction {evicted:.1?}, \
             nothing {idle:.1?}",
            own.pages.len(),
            bed.bytes(page),
        );
        bed.check();
    }
}

/// A model waiting for a larger buffer must leave read slots available to other models.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn waiting_pages_do_not_stop_other_models_from_reading() {
    let bed = Bed::with(None, 2);
    let settings = Streaming {
        jobs: 2,
        // Keep the resize in progress long enough to test reads for another model.
        upload_bytes: 2 << 10,
        ..Default::default()
    };
    let want = |model: usize, page: usize, rank: usize| Want {
        model: bed.models[model].coarse.id(),
        part: bed.geometry_of(model).feedback.first + page,
        level: rank,
    };
    let mut wants = Wants::default();
    let mut update = |list: Vec<Want>| {
        wants.replace(ViewId([1, 0, 0]), list);
        bed.loader.update(&bed.device, &mut wants, &settings);
        bed.device.poll(w::PollType::wait_indefinitely()).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(1));
    };

    // Request every page of the first model until loading stalls during growth.
    let all = || bed.pages().into_iter().map(|page| want(0, page, 1));
    let loaded = |model: usize| {
        let flags = bed.geometry_of(model).loaded();
        flags.into_iter().filter(|&own| own).count()
    };
    let (mut last, mut still, mut updates) = (0, 0, 0);
    while still < 10 {
        update(all().collect());
        still = if loaded(0) == last { still + 1 } else { 0 };
        last = loaded(0);
        updates += 1;
        assert!(updates < LONG, "no page ever has to wait");
    }
    assert_eq!(bed.geometry_of(0).growing(), Some(true));

    // The second model's lower-priority page should arrive before the first buffer finishes
    // growing.
    let pages = &bed.geometry_of(1).pages;
    let alone = |&page: &usize| pages[page].parents.iter().all(|&i| pages[i].pinned);
    let page = bed.pages().into_iter().filter(alone);
    let page = page.min_by_key(|&page| bed.bytes(page)).unwrap();
    while !bed.geometry_of(1).loaded()[page] {
        update(all().chain([want(1, page, 2)]).collect());
        updates += 1;
        let growing = bed.geometry_of(0).growing();
        assert_eq!(growing, Some(true), "the page had to wait for all others");
    }
    eprintln!("arrived after {updates} updates");

    // Keep requesting both models until the first finishes loading.
    while loaded(0) < bed.geometry_of(0).pages.len() {
        update(all().chain([want(1, page, 2)]).collect());
        updates += 1;
        assert!(updates < 20 * LONG, "the first model never finishes");
    }
}

/// Pages that are ready before a coarser page has room must leave read slots available to other
/// models too.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn pages_that_wait_for_a_coarser_page_leave_read_slots_to_others() {
    let bed = Bed::with(None, 2);
    let pages = &bed.geometry().pages;

    // Find a page that at least two others need, with no other page missing for them.
    let children = |page: usize| -> Vec<usize> {
        let all = bed.pages().into_iter();
        all.filter(|&i| pages[i].parents.iter().all(|&own| own <= page))
            .filter(|&i| pages[i].parents.contains(&page))
            .collect()
    };
    let coarse = bed.pages().into_iter().find(|&i| children(i).len() > 1);
    let coarse = coarse.expect("a page that two others need");
    let finer = children(coarse);
    let before: Vec<_> = bed.pages().into_iter().filter(|&i| i < coarse).collect();

    let settings = Streaming {
        jobs: finer.len(),
        // Fill the larger buffer very slowly, so that the coarser page has to wait for long.
        upload_bytes: 256,
        ..Default::default()
    };
    let want = |model: usize, page: usize, rank: usize| Want {
        model: bed.models[model].coarse.id(),
        part: bed.geometry_of(model).feedback.first + page,
        level: rank,
    };
    let mut wants = Wants::default();
    let mut update = |list: Vec<Want>| {
        wants.replace(ViewId([1, 0, 0]), list);
        let stats = bed.loader.update(&bed.device, &mut wants, &settings);
        bed.wait();
        std::thread::sleep(std::time::Duration::from_millis(2));
        stats
    };
    let loaded = |model: usize, page: usize| bed.geometry_of(model).loaded()[page];

    // Load everything that the coarser page needs itself.
    let mut updates = 0;
    while !before.iter().all(|&page| loaded(0, page)) || bed.geometry().growing().is_some() {
        update(before.iter().map(|&page| want(0, page, 1)).collect());
        updates += 1;
        assert!(updates < LONG, "the first pages never arrive");
    }

    // Read the finer pages while the coarser one waits for a larger buffer.
    let all = || {
        let pages = before.iter().chain([&coarse]).chain(&finer);
        pages.map(|&page| want(0, page, 1))
    };
    let mut updates = 0;
    loop {
        let stats = update(all().collect());
        if stats.jobs >= settings.jobs && stats.compressed_bytes == 0 {
            break;
        }
        updates += 1;
        assert!(updates < LONG, "the finer pages are never read");
    }
    update(all().collect());
    assert!(!loaded(0, coarse));
    assert_eq!(bed.geometry().growing(), Some(true));

    // Another model's page has to arrive before that buffer is ready.
    let page = bed.pages()[0];
    while !loaded(1, page) {
        update(all().chain([want(1, page, 2)]).collect());
        assert_eq!(
            bed.geometry().growing(),
            Some(true),
            "waiting pages took all read slots"
        );
    }
    assert!(!loaded(0, coarse));

    // The waiting pages arrive in the end.
    let mut updates = 0;
    while !finer.iter().all(|&page| loaded(0, page)) {
        update(all().chain([want(1, page, 2)]).collect());
        updates += 1;
        assert!(updates < 10 * LONG, "the finer pages never arrive");
    }
}
