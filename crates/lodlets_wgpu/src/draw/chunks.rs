//! Runtime cache of world-aligned fields. Unavailable patches keep their source objects.
use super::{Combine, DrawModel, JoinedCopy, Loader, Look, Object, Scene, groups::Combined};
use anyhow::{Context, Result, ensure};
use glam::{Mat4, Vec3};
use lodlets::{HandoffMode, voxels::Grid};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    hash::{DefaultHasher, Hash, Hasher},
    sync::Arc,
};
use wgpu as w;
mod build;
type Gpu<'a> = (&'a w::Device, &'a w::Queue);

/// Merge static whole voxel models into fields on the GPU. Distances use world units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChunkSettings {
    /// Smallest world-space voxel width. Each subsequent size doubles it.
    pub edge: f32,
    /// Width of a patch in cells, excluding overhanging crowns.
    pub span: u32,
    /// Largest projected cell size to allow on any camera.
    pub pixels: f32,
    /// Reject sparse groups with fewer members.
    pub minimum: usize,
    /// Include patches with large gaps for comparison. These can be much slower.
    pub include_sparse: bool,
    /// Maximum number of world grid sizes, from 1 to 8.
    pub levels: u8,
    /// Upper bound on the cache, further reduced by the shared budget.
    pub bytes: u64,
    /// How many patches to start per frame. A scratch limit applies too.
    pub builds: usize,
    /// Colour merged cells orange.
    pub debug: bool,
}
impl Default for ChunkSettings {
    fn default() -> Self {
        Self {
            edge: 0.5,
            span: 32,
            pixels: 2.,
            minimum: 24,
            include_sparse: false,
            levels: 4,
            bytes: 64 << 20,
            builds: 4,
            debug: false,
        }
    }
}

/// Describe a perspective camera. Pass all cameras that share the scene.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChunkView {
    pub clip_from_world: Mat4,
    /// Half the viewport height times the projection matrix's vertical scale.
    pub focal: f32,
}

/// Occupied cells, completed work and outstanding scratch for the current cache.
#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub struct ChunkStats {
    pub ready: usize,
    pub members: usize,
    pub pending: usize,
    pub candidates: usize,
    pub bytes: u64,
    pub scratch: u64,
    pub cells: u64,
    pub builds: u64,
    pub failed: u64,
    /// Total GPU milliseconds to combine and pack completed patches, if supported.
    pub build_ms: f32,
    /// GPU milliseconds reported since the previous update.
    pub recent_ms: f32,
}
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
struct Tile {
    at: [i32; 3],
    level: u8,
    shadows: bool,
}
struct Group {
    lo: Vec3,
    hi: Vec3,
    slots: Vec<u32>,
    cells: u32,
    digest: DefaultHasher,
    area: f32,
}
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key(Tile, u64);
struct Patch {
    key: Key,
    grid: Grid,
    slots: Vec<u32>,
    cells: u32,
}
struct World<'a> {
    scene: &'a Scene,
    looks: &'a [Option<Arc<DrawModel>>],
    /// Whether the app can combine custom values so objects with nonzero values can join chunks.
    combines: bool,
}
fn grid(lo: Vec3, hi: Vec3, edge: f32) -> Option<Grid> {
    let lower = (lo / edge).floor() * edge;
    let dims =
        (((hi - lower) / (4. * edge)).ceil().as_uvec3()).checked_mul(glam::UVec3::splat(4))?;
    let grid = Grid { lower, edge, dims };
    grid.validate().ok()?;
    (grid.cells() <= 1 << 20).then_some(grid)
}
fn level(
    settings: ChunkSettings,
    views: &[ChunkView],
    point: Vec3,
    radius: f32,
    edge: f32,
) -> Option<u8> {
    let mut visible = false;
    let mut max_width = f32::INFINITY;
    for view in views {
        let clip = view.clip_from_world * point.extend(1.);
        let near = clip.w - radius;
        if clip.w + radius <= 0. {
            continue;
        }
        let border = radius * 4.;
        if clip.x.abs() > clip.w + border || clip.y.abs() > clip.w + border {
            continue;
        }
        if near <= 0. || !view.focal.is_finite() || view.focal <= 0. {
            return None;
        }
        visible = true;
        max_width = max_width.min(settings.pixels * near / view.focal);
    }
    if !visible {
        return None;
    }
    (0..settings.levels.min(8)).rev().find(|l| {
        let w = settings.edge * (1u32 << l) as f32;
        w >= edge && w <= edge * 16. && w <= max_width
    })
}

fn groups(
    world: &World<'_>,
    s: ChunkSettings,
    views: &[ChunkView],
    slots: impl Iterator<Item = u32>,
) -> BTreeMap<Tile, Group> {
    if !s.edge.is_finite() || s.edge <= 0. || s.span == 0 || !s.pixels.is_finite() {
        return BTreeMap::new();
    }
    let mut groups = BTreeMap::<Tile, Group>::new();
    for slot in slots {
        let Some(e) = world.scene.get(slot) else {
            continue;
        };
        let o = e.object;
        if o.world != e.previous
            || !world.combines && o.custom != [0; 4]
            || o.reach != 0.
            || o.mode == HandoffMode::Mesh
        {
            continue;
        }
        let Some(m) = o
            .look
            .and_then(|i| world.looks.get(i))
            .and_then(Option::as_ref)
        else {
            continue;
        };
        if m.coarse.parts() != 1 || !m.materials.is_empty() && o.mode != HandoffMode::Voxels {
            continue;
        }
        let Some(src) = m.coarse.coarsest(0) else {
            continue;
        };
        if src.grid.cells() / 64 > 65535 {
            continue;
        }
        let a = o.world;
        let axes = [
            a.x_axis.truncate(),
            a.y_axis.truncate(),
            a.z_axis.truncate(),
        ];
        let scale = axes[0].length();
        if !(scale > 0. && scale.is_finite())
            || axes
                .iter()
                .any(|v| (v.length() - scale).abs() > scale * 0.001)
            || (0..3).any(|i| axes[i].dot(axes[(i + 1) % 3]).abs() > 0.001 * scale * scale)
        {
            continue;
        }
        let (lo, hi) = src.bounds;
        let center = a.transform_point3((lo + hi) * 0.5);
        let radius = (hi - lo).length() * 0.5 * scale;
        let Some(level) = level(s, views, center, radius, src.grid.edge * scale) else {
            continue;
        };
        let edge = s.edge * (1u32 << level) as f32;
        let at = (center / (s.span as f32 * edge))
            .floor()
            .as_ivec3()
            .to_array();
        let key = Tile {
            at,
            level,
            shadows: o.shadows,
        };
        let g = groups.entry(key).or_insert_with(|| Group {
            lo: Vec3::INFINITY,
            hi: Vec3::NEG_INFINITY,
            slots: vec![],
            cells: 0,
            digest: DefaultHasher::new(),
            area: 0.,
        });
        let h = (hi - lo) * 0.5;
        let ext = axes[0].abs() * h.x + axes[1].abs() * h.y + axes[2].abs() * h.z;
        g.lo = g.lo.min(center - ext);
        g.hi = g.hi.max(center + ext);
        g.slots.push(slot);
        g.area += ext.max_element().powi(2) * 4.;
        g.cells = g.cells.saturating_add(
            (src.words - 3 * (src.grid.cells() / 64)) / src.density.stride() as u32,
        );
        (m.id, o.id, slot, a.to_cols_array().map(f32::to_bits)).hash(&mut g.digest);
    }
    groups
}

#[derive(Default)]
struct Membership {
    tiles: HashMap<Tile, Vec<u32>>,
    slots: HashMap<u32, Tile>,
}
impl Membership {
    fn refresh(
        &mut self,
        patches: &mut Vec<Patch>,
        world: &World<'_>,
        s: ChunkSettings,
        views: &[ChunkView],
        full: bool,
    ) {
        let scene = world.scene;
        let groups = if full {
            patches.clear();
            self.tiles.clear();
            self.slots.clear();
            groups(world, s, views, scene.iter().map(|(slot, _)| slot))
        } else {
            let changed = scene.changed();
            let new = groups(world, s, views, changed.iter().copied());
            let mut dirty: HashSet<_> = new.keys().copied().collect();
            dirty.extend(changed.iter().filter_map(|k| self.slots.get(k).copied()));
            if dirty.is_empty() {
                return;
            }
            let mut slots = changed.to_vec();
            for tile in &dirty {
                if let Some(old) = self.tiles.remove(tile) {
                    for slot in old {
                        self.slots.remove(&slot);
                        slots.push(slot);
                    }
                }
            }
            slots.sort_unstable();
            slots.dedup();
            patches.retain(|p| !dirty.contains(&p.key.0));
            groups(world, s, views, slots.into_iter())
        };
        for (tile, g) in groups {
            for &slot in &g.slots {
                self.slots.insert(slot, tile);
            }
            self.tiles.insert(tile, g.slots.clone());
            if !(s.minimum.max(2)..=4096).contains(&g.slots.len()) {
                continue;
            }
            let d = g.hi - g.lo;
            // Thin rows with large spaces between members rarely save camera rays.
            if g.area < d.x * d.y && g.area < d.y * d.z && g.area < d.x * d.z {
                continue;
            }
            let Some(grid) = grid(g.lo, g.hi, s.edge * (1u32 << tile.level) as f32) else {
                continue;
            };
            if !s.include_sparse && g.cells.saturating_mul(48) < grid.cells() {
                continue;
            }
            patches.push(Patch {
                key: Key(tile, g.digest.finish()),
                grid,
                slots: g.slots,
                cells: g.cells,
            });
        }
        patches.sort_by_key(|p| {
            std::cmp::Reverse(p.slots.len() as u64 * 65536 / u64::from(p.grid.cells()))
        });
    }
}

#[derive(Default)]
pub struct Chunks {
    kernels: Option<build::Kernels>,
    pending: HashMap<Key, build::Build>,
    ready: HashMap<Key, build::Built>,
    rejected: HashSet<Key>,
    patches: Vec<Patch>,
    source: Option<(u64, u64)>,
    ids: Vec<Option<u64>>,
    views: Vec<ChunkView>,
    setting: Option<ChunkSettings>,
    /// Version of the [`Combine`] function used in the last update, if any.
    combine: Option<u64>,
    result: Scene,
    active: HashMap<Key, Active>,
    base: usize,
    membership: Membership,
    remaining: u8,
    original: HashMap<u32, lodlets::ObjectId>,
    overrides: HashMap<u32, Option<Object>>,
    last: ChunkStats,
}
struct Active {
    look: usize,
    slots: Vec<u32>,
    /// Sorted list of unique look indices used by the objects in this patch.
    sources: Vec<usize>,
    /// Shared shader values for all objects in this patch.
    combined: Combined,
}
impl Chunks {
    /// Update after advancing the input scene, before preparing any camera. Pass
    /// looks in renderer order and the capacity remaining for merged voxels.
    /// With no room, every model continues to draw on its own.
    ///
    /// `combine` selects four shared values for each chunk. Without it, objects with any nonzero
    /// value in [`Object::custom`] draw separately from chunks.
    pub fn update(
        &mut self,
        gpu: Gpu<'_>,
        loader: &Loader,
        (scene, looks): (&Scene, &[Option<Arc<DrawModel>>]),
        views: &[ChunkView],
        settings: ChunkSettings,
        combine: Option<Combine>,
    ) -> ChunkStats {
        if scene.is_empty() {
            *self = Self {
                kernels: self.kernels.take(),
                ..Default::default()
            };
            return ChunkStats::default();
        }
        let world = World {
            scene,
            looks,
            combines: combine.is_some(),
        };
        let held;
        let views = if views.is_empty() {
            held = self.views.clone();
            &held[..]
        } else {
            views
        };
        let mut s = settings;
        let limit = s.bytes;
        s.bytes = 0;
        if limit == 0 {
            self.remaining = 8;
        }
        let builds = if self.remaining > 0 {
            self.remaining -= 1;
            0
        } else {
            s.builds
        };
        s.builds = 0;
        let reset = self.setting != Some(s)
            || self.combine.is_some() != combine.is_some()
            || self
                .source
                .is_none_or(|(id, frame)| id != scene.id() || frame + 1 != scene.frame());
        if reset {
            *self = Self {
                kernels: self.kernels.take(),
                ..Default::default()
            };
        }
        let ids: Vec<_> = looks.iter().map(|m| m.as_ref().map(|m| m.id)).collect();
        let changed = reset || !scene.changed().is_empty() || ids != self.ids;
        let moved = views.len() != self.views.len()
            || views.iter().zip(&self.views).any(|(a, b)| {
                let (a, b) = (a.clip_from_world, b.clip_from_world);
                !a.x_axis.abs_diff_eq(b.x_axis, 0.01)
                    || !a.y_axis.abs_diff_eq(b.y_axis, 0.01)
                    || !a.z_axis.abs_diff_eq(b.z_axis, 0.01)
                    || (a.w_axis - b.w_axis).abs().max_element() > s.edge * s.span as f32 * 0.125
            })
            || views
                .iter()
                .zip(&self.views)
                .any(|(a, b)| a.focal != b.focal);
        if changed || moved {
            let full = moved || reset || ids != self.ids;
            if full {
                self.views = views.to_vec();
            }
            self.ids = ids;
            self.membership
                .refresh(&mut self.patches, &world, s, &self.views, full);
            let live: HashSet<_> = self.patches.iter().map(|p| p.key).collect();
            self.ready.retain(|k, _| live.contains(k));
            self.pending.retain(|k, _| live.contains(k));
            self.rejected.retain(|k| live.contains(k));
        }
        self.source = Some((scene.id(), scene.frame()));
        self.setting = Some(s);
        let mut stats = ChunkStats {
            builds: self.last.builds,
            failed: self.last.failed,
            build_ms: self.last.build_ms,
            candidates: self.patches.len(),
            ..Default::default()
        };
        self.pending.retain(|&key, build| {
            match build.finish(gpu, loader) {
                Ok(None) => return true,
                Ok(Some(field)) => {
                    stats.build_ms += field.ms;
                    stats.recent_ms += field.ms;
                    stats.builds += 1;
                    self.ready.insert(key, field);
                }
                Err(e) => {
                    tracing::warn!("Cannot finish chunk: {e:#}");
                    self.rejected.insert(key);
                    stats.failed += 1;
                }
            }
            false
        });
        // Keep existing allocations ahead of speculative builds. A new
        // upper bound must not evict a completed patch from the same view.
        let resident: u64 = self.ready.values().map(|b| b.bytes).sum();
        let mut left = limit;
        let mut count = 0;
        // Reserve the upper bound until the compacted cell count arrives.
        let mut started = 0;
        let mut scratch: u64 = self.pending.values().map(|p| p.scratch + p.bound).sum();
        for p in &self.patches {
            let k = p.key;
            if let Some(b) = self.ready.get(&k) {
                if b.bytes <= left {
                    left -= b.bytes;
                    stats.bytes += b.bytes;
                    stats.cells += u64::from(b.cells);
                    stats.members += p.slots.len();
                    count += 1;
                } else {
                    self.ready.remove(&k);
                }
                continue;
            }
            if let Some(b) = self.pending.get(&k) {
                if b.bound <= left {
                    left -= b.bound;
                } else {
                    self.pending.remove(&k);
                }
                continue;
            }
            if self.rejected.contains(&k) || started >= builds {
                continue;
            }
            let bound = build::bytes(p.grid, p.cells);
            let room = bound + 32 * u64::from(p.grid.cells());
            if left < bound || scratch + room > 48 << 20 || scratch + room + resident > limit {
                continue;
            }
            let kernels = self
                .kernels
                .get_or_insert_with(|| build::Kernels::new(gpu.0));
            match kernels.start(gpu, &world, p, s.debug) {
                Ok(build) => {
                    scratch += room;
                    left -= bound;
                    self.pending.insert(k, build);
                    started += 1;
                }
                Err(e) => {
                    self.rejected.insert(k);
                    stats.failed += 1;
                    tracing::warn!("Cannot build chunk: {e:#}");
                }
            }
        }
        stats.ready = count;
        stats.pending = self.pending.len();
        stats.scratch = scratch;
        if count == 0 {
            if !self.active.is_empty() {
                self.result = Scene::default();
                self.active.clear();
                self.overrides.clear();
                self.original.clear();
            }
        } else if changed
            || self.active.len() != count
            || self.active.keys().any(|k| !self.ready.contains_key(k))
            || self.combine != combine.map(|own| own.version)
        {
            self.sync(&world, looks.len(), combine);
        }
        self.combine = combine.map(|own| own.version);
        self.result.advance();
        self.last = stats;
        stats
    }

    fn sync(&mut self, world: &World, first: usize, combine: Option<Combine>) {
        let scene = world.scene;
        let mut dirty = scene.changed().to_vec();
        let mut occupied = HashSet::new();
        if self.active.is_empty() {
            dirty.extend(scene.iter().map(|(k, _)| k));
            self.base = first.next_power_of_two();
        }
        self.active.retain(|key, p| {
            if first <= self.base && self.ready.contains_key(key) {
                occupied.insert(p.look);
                return true;
            }
            for &slot in &p.slots {
                self.overrides.remove(&slot);
                dirty.push(slot);
            }
            false
        });
        self.base = self.base.max(first.next_power_of_two());
        let mut next = self.base;
        for p in &self.patches {
            if !self.ready.contains_key(&p.key) || self.active.contains_key(&p.key) {
                continue;
            }
            while occupied.contains(&next) {
                next += 1;
            }
            let mut o = scene.get(p.slots[0]).unwrap().object;
            o.world = Mat4::IDENTITY;
            o.look = Some(next);
            o.mode = HandoffMode::Voxels;
            o.voxel_scale = 1.;
            for &slot in &p.slots {
                dirty.push(slot);
                self.overrides
                    .insert(slot, (slot == p.slots[0]).then_some(o));
            }
            self.active.insert(
                p.key,
                Active {
                    look: next,
                    slots: p.slots.clone(),
                    sources: vec![],
                    combined: Combined::default(),
                },
            );
            next += 1;
        }

        // Collect look indices for new patches and refresh the list when a member changes.
        let changed = scene.changed().iter();
        let changed = changed.filter_map(|slot| self.membership.slots.get(slot));
        let changed: HashSet<_> = changed.collect();
        for (key, patch) in &mut self.active {
            if !patch.sources.is_empty() && !changed.contains(&key.0) {
                continue;
            }
            let looks = patch.slots.iter().filter_map(|&slot| scene.get(slot));
            patch.sources.clear();
            patch
                .sources
                .extend(looks.filter_map(|own| own.object.look));
            patch.sources.sort_unstable();
            patch.sources.dedup();
        }

        // Compute each patch's shared values from its current members.
        let mut list = vec![];
        for patch in self.active.values_mut() {
            let Some(combine) = combine else { break };
            let members = patch.slots.iter().map(|&slot| {
                let own = &scene
                    .get(slot)
                    .expect("patches drop removed objects")
                    .object;
                let model = own.look.and_then(|look| world.looks[look].as_ref());
                JoinedCopy {
                    object: own.id,
                    model: model.expect("patches drop removed models").id,
                    world: own.world,
                    custom: own.custom,
                }
            });
            patch.combined.update(combine, members, &mut list);
            let first = patch.slots[0];
            if let Some(Some(own)) = self.overrides.get_mut(&first)
                && own.custom != patch.combined.custom
            {
                own.custom = patch.combined.custom;
                dirty.push(first);
            }
        }
        dirty.sort_unstable();
        dirty.dedup();
        // Remove stale identities before a freed input slot can be reused.
        for &slot in &dirty {
            if let Some(&id) = self.original.get(&slot)
                && scene.get(slot).is_none_or(|e| e.object.id != id)
            {
                self.result.remove(id);
                self.original.remove(&slot);
            }
        }
        for slot in dirty {
            let Some(own) = scene.get(slot) else { continue };
            let id = own.object.id;
            self.original.insert(slot, id);
            let Some(o) = self
                .overrides
                .get(&slot)
                .copied()
                .unwrap_or(Some(own.object))
            else {
                self.result.remove(id);
                continue;
            };
            if self
                .result
                .slot(id)
                .and_then(|k| self.result.get(k))
                .is_some_and(|e| e.object.look != o.look)
            {
                self.result.remove(id);
            }
            self.result.insert(o);
        }
    }
    /// Append the chunk models to the same looks passed to update and return the scene to draw.
    pub fn prepare<'a>(&'a self, original: &'a Scene, looks: &mut Vec<Option<Look>>) -> &'a Scene {
        if self.active.is_empty() {
            return original;
        }
        if looks.len() != self.ids.len() {
            return original;
        }
        let end = self.active.values().map(|v| v.look + 1).max().unwrap();
        looks.resize_with(end, || None);
        for (key, p) in &self.active {
            let model = &self.ready[key].model;
            // Include each source look's version so a change can trigger a shadow redraw
            // for the entire chunk.
            let mut version = DefaultHasher::new();
            for &source in &p.sources {
                let look = looks[source].as_ref();
                look.map(|look| look.version).hash(&mut version);
            }
            looks[p.look] = Some(Look {
                model: model.clone(),
                materials: vec![],
                version: version.finish(),
            });
        }
        &self.result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn aligned_even_across_negative_patch_boundaries() {
        for h in [0.125, 0.25, 1.] {
            let lo = Vec3::new(-1.3, -0.02, 4.);
            let hi = lo + Vec3::splat(3.);
            let g = grid(lo, hi, h).unwrap();
            assert_eq!((g.lower / h).fract(), Vec3::ZERO);
            assert!(g.lower.cmple(lo).all() && g.upper().cmpge(hi).all());
        }
        assert!(grid(Vec3::ZERO, Vec3::splat(1e8), 0.001).is_none());
    }
    #[test]
    fn most_detailed_camera_wins() {
        let mut eye = ChunkView {
            clip_from_world: glam::camera::rh::proj::directx::perspective_infinite_reverse(
                1., 1., 0.05,
            ),
            focal: 100.,
        };
        let point = Vec3::new(0., 0., -170.);
        let s = ChunkSettings::default();
        assert_eq!(level(s, &[eye], point, 1., 0.5), Some(2));
        let far = eye;
        eye.focal = 500.;
        assert_eq!(level(s, &[far, eye], point, 1., 0.5), Some(0));
        assert_eq!(level(s, &[far, eye], point, 1., 0.7), None);
        assert_eq!(level(s, &[far], -point, 1., 0.5), None);
        assert_eq!(level(s, &[far], point, 1., 0.01), None);
    }
}
