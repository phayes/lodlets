//! Track the original area represented by every cluster through all levels.
use super::{builder::Group, *};
use crate::file::GrownVertex;
use glam::DVec3;

pub(super) struct Stats {
    pub replaced: bool,
    pub moved: f32,
    pub inherited: f32,
    pub kept: f32,
    pub area_left: f32,
}

fn area(positions: &[[f32; 3]], indices: &[u32]) -> f64 {
    let p = |i: u32| Vec3::from(positions[i as usize]).as_dvec3();
    indices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|t| (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0])).length() * 0.5)
        .sum()
}

pub(super) fn measure(
    input: &Indexed,
    groups: &mut [Group],
    grow: f32,
    positions: &mut Vec<[f32; 3]>,
    grown: &mut Vec<GrownVertex>,
) -> Result<Vec<Stats>> {
    // Cache each area for its own group, its source and the file bounds.
    let mut replacements = vec![Vec::new(); groups.len()];
    for (id, g) in groups.iter().enumerate() {
        ensure!(!g.clusters.is_empty(), "empty meshlet group");
        for (i, c) in g.clusters.iter().enumerate() {
            ensure!(
                !c.indices.is_empty()
                    && c.indices.len() <= 256 * 3
                    && c.indices.len() % 3 == 0
                    && c.indices.iter().all(|&v| (v as usize) < positions.len()),
                "invalid cluster indices"
            );
            if c.source != u32::MAX {
                ensure!(
                    (c.source as usize) < id && groups[c.source as usize].level < g.level,
                    "unordered replacement"
                );
                replacements[c.source as usize].push((id, i));
            }
        }
    }
    let measure_group = |g: &mut Group| {
        for c in &mut g.clusters {
            c.area = area(positions, &c.indices);
        }
    };
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        groups
            .par_iter_mut()
            .with_min_len(32)
            .for_each(measure_group);
    }
    #[cfg(not(feature = "parallel"))]
    groups.iter_mut().for_each(measure_group);
    let pieces = (grow > 0.).then(|| Pieces::new(input, groups));
    let mut stats: Vec<Stats> = Vec::new();
    let mut scale = vec![1.; groups.len()];
    for (id, next) in replacements.iter().enumerate() {
        let mut original = 0.;
        let mut current = 0.;
        let mut corners = 0;
        for c in &groups[id].clusters {
            let a = c.area;
            original += a * scale.get(c.source as usize).copied().unwrap_or(1.);
            current += a;
            corners += c.indices.len();
        }
        let mut remaining = 0.;
        let mut new_corners = 0;
        for &(g, i) in next {
            let c = &groups[g].clusters[i];
            remaining += c.area;
            new_corners += c.indices.len();
        }
        if next.is_empty() {
            new_corners = corners;
            remaining = current;
        }
        // Each replacement starts at its ungrown positions. Carry over
        // the displacement already allowed at the previous level.
        let inherited = groups[id]
            .clusters
            .iter()
            .filter_map(|c| stats.get(c.source as usize))
            .map(|s| s.moved)
            .fold(0f32, f32::max);
        let mut moved = 0.;
        let target = original * f64::from(grow);
        if !next.is_empty()
            && remaining < target
            && let Some(pieces) = &pieces
        {
            let budget = f64::from(inherited) + f64::from(groups[id].error);
            moved = pieces.expand(
                (groups[id].level, id),
                groups,
                next,
                (target, budget),
                positions,
                grown,
            )?;
            if moved > 0. {
                remaining = 0.;
                for &(g, i) in next {
                    let c = &mut groups[g].clusters[i];
                    c.area = area(positions, &c.indices);
                    remaining += c.area;
                }
            }
        }
        if remaining > 0. {
            scale[id] = original / remaining;
        }
        stats.push(Stats {
            replaced: !next.is_empty(),
            moved,
            inherited,
            kept: (new_corners as f32 / corners as f32).min(1.),
            area_left: if original > 0. {
                (remaining / original) as f32
            } else {
                1.
            },
        });
    }
    Ok(stats)
}

/// A connected piece may expand only when the entire piece can switch at
/// once. Join coincident corners across UV and normal seams, including on
/// closed needles. Never move pieces touching a neighbouring surface.
struct Pieces {
    root: Vec<usize>,
    owner: HashMap<(u32, usize), usize>,
}

fn find(parent: &mut [usize], mut v: usize) -> usize {
    while parent[v] != v {
        parent[v] = parent[parent[v]];
        v = parent[v];
    }
    v
}

impl Pieces {
    fn new(input: &Indexed, groups: &[Group]) -> Self {
        let mut places = HashMap::new();
        let mut root: Vec<_> = input
            .vertices
            .iter()
            .enumerate()
            .map(|(i, v)| *places.entry(v.position.to_array().map(bits)).or_insert(i))
            .collect();
        for t in input.indices.as_chunks::<3>().0 {
            let a = find(&mut root, t[0] as usize);
            for &v in &t[1..] {
                let b = find(&mut root, v as usize);
                root[b] = a;
            }
        }
        for v in 0..root.len() {
            root[v] = find(&mut root, v);
        }
        let mut fixed = vec![false; root.len()];
        for (&piece, &lock) in root.iter().zip(&input.locks) {
            fixed[piece] |= lock;
        }
        let mut owner = HashMap::new();
        for (id, g) in groups.iter().enumerate() {
            for &v in g.clusters.iter().flat_map(|c| &c.indices) {
                let entry = owner.entry((g.level, root[v as usize])).or_insert(id);
                if *entry != id || fixed[root[v as usize]] {
                    *entry = usize::MAX;
                }
            }
        }
        Self { root, owner }
    }

    fn expand(
        &self,
        (level, id): (u32, usize),
        groups: &mut [Group],
        next: &[(usize, usize)],
        (target, budget): (f64, f64),
        positions: &mut Vec<[f32; 3]>,
        grown: &mut Vec<GrownVertex>,
    ) -> Result<f32> {
        let point = |v: u32| Vec3::from(positions[v as usize]).as_dvec3();
        let mut pieces = BTreeMap::<usize, Vec<[u32; 3]>>::new();
        let mut fixed = 0.;
        for &(g, i) in next {
            for t in groups[g].clusters[i].indices.as_chunks::<3>().0 {
                let piece = self.root[t[0] as usize];
                if self.owner.get(&(level, piece)) == Some(&id) {
                    pieces.entry(piece).or_default().push(*t);
                } else {
                    fixed += area(positions, t);
                }
            }
        }
        let frames: Vec<_> = pieces
            .values()
            .map(|faces| Frame::new(faces, point))
            .collect();
        let area = |d| frames.iter().map(|f| f.area(d)).sum::<f64>() + fixed;
        if frames.is_empty() || area(0.) >= target {
            return Ok(0.);
        }
        let (mut low, mut high) = (0., budget);
        if area(high) > target {
            for _ in 0..16 {
                let mid = (low + high) * 0.5;
                if area(mid) < target {
                    low = mid;
                } else {
                    high = mid;
                }
            }
        }
        let mut remap = HashMap::new();
        let mut moved = 0f32;
        for (faces, frame) in pieces.values().zip(frames) {
            for &v in faces.as_flattened() {
                if remap.contains_key(&v) {
                    continue;
                }
                let p = Vec3::from(positions[v as usize]);
                let q = frame.grow(p.as_dvec3(), high).as_vec3();
                if p == q {
                    remap.insert(v, v);
                    continue;
                }
                let to = u32::try_from(positions.len())?;
                moved = moved.max(p.distance(q).next_up());
                positions.push(q.to_array());
                grown.push(GrownVertex {
                    position: q.to_array(),
                    vertex: v,
                });
                remap.insert(v, to);
            }
        }
        for &(g, i) in next {
            for v in &mut groups[g].clusters[i].indices {
                if let Some(&to) = remap.get(v) {
                    *v = to;
                }
            }
        }
        Ok(moved)
    }
}

/// Enlarge long, thin leaves mostly across their width. Uniform scaling
/// would use up the displacement budget moving the tips of the needles.
struct Frame {
    center: DVec3,
    axis: DVec3,
    radius: [f64; 2],
    // Squared components of the area vector along and across the long axis.
    areas: Vec<[f64; 2]>,
}

impl Frame {
    fn new(faces: &[[u32; 3]], point: impl Fn(u32) -> DVec3) -> Self {
        let farthest = |from: DVec3| {
            faces
                .as_flattened()
                .iter()
                .copied()
                .map(&point)
                .max_by(|a, b| {
                    a.distance_squared(from)
                        .total_cmp(&b.distance_squared(from))
                })
                .unwrap()
        };
        let a = farthest(point(faces[0][0]));
        let b = farthest(a);
        let center = (a + b) * 0.5;
        let axis = (b - a).normalize_or_zero();
        let mut radius = [0f64; 2];
        let mut areas = Vec::with_capacity(faces.len());
        for face in faces {
            let corners = face.map(&point);
            for p in corners {
                let d = p - center;
                radius[0] = radius[0].max(d.dot(axis).abs());
                radius[1] = radius[1].max(d.cross(axis).length());
            }
            let [x, y, z] = corners;
            let n = (y - x).cross(z - x) * 0.5;
            areas.push([n.dot(axis).powi(2), n.cross(axis).length_squared()]);
        }
        Self {
            center,
            axis,
            radius,
            areas,
        }
    }

    fn scale(&self, limit: f64) -> [f64; 2] {
        // Split the distance budget between two orthogonal directions.
        self.radius.map(|r| {
            if r > 0. {
                1. + (limit * std::f64::consts::FRAC_1_SQRT_2 / r).min(63.)
            } else {
                1.
            }
        })
    }

    fn area(&self, limit: f64) -> f64 {
        let [length, width] = self.scale(limit);
        let across = (length * width).powi(2);
        let along = width.powi(4);
        self.areas
            .iter()
            .map(|[u, v]| (u * along + v * across).sqrt())
            .sum()
    }

    fn grow(&self, p: DVec3, limit: f64) -> DVec3 {
        let [length, width] = self.scale(limit);
        let d = p - self.center;
        let axis = self.axis * d.dot(self.axis);
        p + (length - 1.) * axis + (width - 1.) * (d - axis)
    }
}

#[test]
fn a_thin_leaf_gains_width_within_the_displacement_limit() {
    let points = [
        DVec3::ZERO,
        DVec3::new(1., 2., 3.),
        DVec3::new(0.502, 0.999, 1.5),
    ];
    let frame = Frame::new(&[[0, 1, 2]], |i| points[i as usize]);
    let grown = points.map(|p| frame.grow(p, 0.01));
    for (p, q) in points.into_iter().zip(grown) {
        assert!(q.distance(p) <= 0.01 + 1e-12);
    }
    let [a, b, c] = grown;
    let area = (b - a).cross(c - a).length() * 0.5;
    assert!(area > 3. * frame.area(0.));
    assert!((area - frame.area(0.01)).abs() < 1e-12);
}
