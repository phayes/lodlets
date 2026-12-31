mod geometry;
use super::*;
use accel::{Instance, Surface};
use glam::{IVec2, UVec3};
use half::f16;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

fn jitter(mut x: u32) -> f32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^= x >> 16;
    ((x & 0xffff) as f32 + 0.5) / 65536.
}

fn sample(seed: u32, i: u32, x: u32, y: u32, size: u32) -> Vec2 {
    let key = seed ^ i.wrapping_mul(0x85ebca6b);
    Vec2::new(x as f32 + jitter(key), y as f32 + jitter(key ^ 0x71ad81d1)) / size as f32
}

/// Stores a voxel before the baker decides whether to keep it in solid mode.
#[derive(Clone, Copy, Default)]
pub(super) struct Cell {
    pub record: [u32; 6],
    /// True if the voxel meets the coverage required by [`Settings::keep_filled`].
    filled: bool,
}

/// Makes kept cells opaque and clears the density of dropped cells.
/// Filled cells always stay. Other cells are dropped at random, more often
/// where surfaces are thin. Must match `stays` and `finished` in `field.wesl`.
pub(super) fn solid(grid: Grid, fit: Density, seed: u32, id: u32, cell: Cell) -> [u32; 6] {
    /// Scales the density that decides how many cells to keep.
    const SHARE: f32 = 0.55;

    let mut record = cell.record;
    let half = |word: u32| f16::from_bits(word as u16).to_f32();
    let density = match fit {
        Density::Uniform => f32::from_bits(record[4]),
        Density::Directional => {
            let k = Vec3::new(half(record[4]), half(record[4] >> 16), half(record[5]));
            (k.length_squared() / 3.).sqrt()
        }
    };

    let chance = 1. - (-SHARE * density * grid.edge).exp();
    let opaque = crate::voxels::opaque_rate(grid.edge);
    let stays = cell.filled || jitter(seed ^ id.wrapping_mul(0x9e3779b9)) < chance;
    let [first, second] = match (stays, fit) {
        (false, _) => [0; 2],
        (true, Density::Uniform) => [opaque.to_bits(), 0],
        (true, Density::Directional) => {
            let one = u32::from(f16::from_f32(opaque).to_bits());
            [one | one << 16, one]
        }
    };
    record[4] = first;
    record[5] = second;
    record
}

#[derive(Clone, Copy)]
struct Ray {
    o: Vec3,
    d: Vec3,
    end: f32,
}
impl Ray {
    fn intersects(self, lo: Vec3, hi: Vec3) -> bool {
        let (mut a, mut b) = (0f32, self.end);
        for k in 0..3 {
            if self.d[k] == 0. {
                if self.o[k] < lo[k] || self.o[k] > hi[k] {
                    return false;
                }
            } else {
                let t = (lo[k] - self.o[k]) / self.d[k];
                let u = (hi[k] - self.o[k]) / self.d[k];
                a = a.max(t.min(u));
                b = b.min(t.max(u));
            }
        }
        a <= b
    }
}
#[derive(Clone, Copy, Default)]
struct Hit {
    depth: f32,
    winner: (u32, u32),
    normal: Vec3,
    color: Vec3,
    weight: f32,
    directional: bool,
}

impl Prepared {
    fn query(
        &self,
        base: u32,
        count: u32,
        intersects: impl Fn(Vec3, Vec3) -> bool,
        mut leaf: impl FnMut(u32),
    ) {
        let nodes = &self.trees().nodes;
        // The builder reserves enough balanced splits to bound both trees.
        let mut stack = [0u32; accel::MAX_DEPTH as usize + 1];
        let mut n = 1;
        while n > 0 {
            n -= 1;
            let node = nodes[(base + stack[n]) as usize];
            for (flag, index, lo, hi) in [
                (1, node.left, node.lo, node.hi),
                (2, node.right, node.rlo, node.rhi),
            ] {
                if flag == 2 && count == 1 {
                    continue;
                }
                if !intersects(lo, hi) {
                    continue;
                }
                if node.flags & flag != 0 {
                    leaf(index);
                } else {
                    stack[n] = index;
                    n += 1;
                }
            }
        }
    }
    fn texel(&self, m: Surface, uv: Vec2) -> Texel {
        let size = IVec2::new(m.width as i32, m.height as i32);
        let wrap = [m.flags >> 2, m.flags >> 4].map(|flags| match flags & 3 {
            1 => Wrap::Repeat,
            2 => Wrap::Mirror,
            _ => Wrap::Clamp,
        });
        let load = |p: IVec2| {
            let x = wrap[0].index(p.x, size.x) as u32;
            let y = wrap[1].index(p.y, size.y) as u32;
            self.texels[(m.base + y * m.width + x) as usize]
        };
        let st = Vec2::new(wrap[0].place(uv.x), wrap[1].place(uv.y)) * size.as_vec2();
        if m.flags & 2 == 0 {
            return load(st.as_ivec2());
        }
        let p = st - 0.5;
        let base = p.floor().as_ivec2();
        let f = p - p.floor();
        let mix = |a: Texel, b: Texel, t: f32| {
            Texel::new(a.rgba.lerp(b.rgba, t), a.normal.lerp(b.normal, t))
        };
        let row = |p| mix(load(p), load(p + IVec2::X), f.x);
        mix(row(base), row(base + IVec2::Y), f.y)
    }
    fn hit(&self, ray: Ray, reversed: bool) -> Hit {
        let mut best = Hit {
            depth: ray.end,
            winner: (u32::MAX, u32::MAX),
            ..Default::default()
        };
        let placed = &self.placed.instances;
        self.query(
            self.root(),
            placed.len() as u32,
            |a, b| ray.intersects(a, b),
            |inst_id| {
                let Instance {
                    inv, base, count, ..
                } = placed[inst_id as usize];
                let local = Ray {
                    o: inv.transform_point3(ray.o),
                    d: inv.transform_vector3(ray.d),
                    end: ray.end,
                };
                self.query(
                    base,
                    count,
                    |a, b| local.intersects(a, b),
                    |id| {
                        let [i, j, k, mat] = self.faces[id as usize];
                        let [a, b, c] = [i, j, k].map(|x| self.vertices[x as usize]);
                        let u = b.position - a.position;
                        let v = c.position - a.position;
                        let cross = local.d.cross(v);
                        let det = u.dot(cross);
                        let m = self.surfaces[mat as usize];
                        // Check the front face in mesh coordinates so mirrored copies show the same side.
                        if det == 0. || (m.flags & 1 == 0 && det < 0.) {
                            return;
                        }
                        let delta = local.o - a.position;
                        let wb = delta.dot(cross) / det;
                        let wc = local.d.dot(delta.cross(u)) / det;
                        if wb < 0. || wc < 0. || wb + wc > 1. {
                            return;
                        }
                        let t = v.dot(delta.cross(u)) / det;
                        if t < 0.
                            || t > best.depth
                            || (t == best.depth && (inst_id, id) >= best.winner)
                            || if reversed { t == 0. } else { t == ray.end }
                        {
                            return;
                        }
                        if let Some(hit) = self.fragment(inst_id, id, wb, wc, t) {
                            best = hit;
                        }
                    },
                );
            },
        );
        best
    }
    fn fragment(&self, inst_id: u32, id: u32, wb: f32, wc: f32, t: f32) -> Option<Hit> {
        let Instance {
            inv,
            color: tint,
            force_scalar,
            ..
        } = self.placed.instances[inst_id as usize];
        let [i, j, k, mat] = self.faces[id as usize];
        let [a, b, c] = [i, j, k].map(|x| self.vertices[x as usize]);
        let m = self.surfaces[mat as usize];
        let u = b.position - a.position;
        let v = c.position - a.position;
        let wa = 1. - wb - wc;
        let tex = self.texel(m, a.uv * wa + b.uv * wb + c.uv * wc);
        if tex.rgba.w < m.cutoff {
            return None;
        }
        let geometric = u.cross(v).normalize();
        let mut n = (a.normal * wa + b.normal * wb + c.normal * wc)
            .try_normalize()
            .unwrap_or(geometric);
        let t4 = a.tangent * wa + b.tangent * wb + c.tangent * wc;
        let tangent = t4.truncate() - n * t4.truncate().dot(n);
        if tex.normal.length_squared() > 0.
            && let Some(x) = tangent.try_normalize()
        {
            let map = tex.normal;
            n = (x * map.x + n.cross(x) * t4.w.signum() * map.y + n * map.z)
                .try_normalize()
                .unwrap_or(n);
        }
        // Cap the product so a multiplier above 1 can brighten a dark channel.
        let mut color = tex.rgba.truncate();
        if !self.colors.is_empty() {
            let [a, b, c] = [i, j, k].map(|x| self.colors[x as usize]);
            color *= a * wa + b * wb + c * wc;
        }
        if self.placed.tinted {
            color *= accel::unpack_color(tint);
        }
        if self.placed.tinted || !self.colors.is_empty() {
            color = color.min(Vec3::ONE);
        }
        let normal = |n| inv.transpose().transform_vector3(n).normalize();
        let weight = 1. / normal(geometric).abs().element_sum();
        Some(Hit {
            depth: t,
            winner: (inst_id, id),
            color,
            normal: normal(n),
            directional: force_scalar == 0,
            weight,
        })
    }
    /// Reference implementation for comparisons with the original ray baker.
    pub fn ray_level(&self, grid: Grid, s: Settings) -> Result<Level> {
        s.validate(grid)?;
        let ids = self.active(grid);
        #[cfg(feature = "parallel")]
        let indices = ids.par_iter();
        #[cfg(not(feature = "parallel"))]
        let indices = ids.iter();
        let cells: Vec<_> = indices.map(|&id| self.ray_cell(grid, s, id)).collect();
        Self::pack(grid, s, &ids, &cells)
    }
    fn ray_cell(&self, grid: Grid, s: Settings, id: u32) -> Cell {
        let count = s.samples * s.samples;
        let lower = grid.lower + grid.coords(id).as_vec3() * grid.edge;
        self.reduce(
            grid,
            s,
            (0..3 * count).map(|i| {
                let seed = s.seed ^ id.wrapping_mul(0x9e3779b9);
                let axis = (i / count) as usize;
                let reversed = !(i % count).is_multiple_of(2);
                let mut p = Vec3::ZERO;
                p[axis] = u32::from(reversed) as f32;
                let point = sample(seed, i, i % s.samples, i % count / s.samples, s.samples);
                p[(axis + 1) % 3] = point.x;
                p[(axis + 2) % 3] = point.y;
                let mut d = Vec3::ZERO;
                d[axis] = if reversed { -1. } else { 1. };
                self.hit(
                    Ray {
                        o: lower + p * grid.edge,
                        d,
                        end: grid.edge,
                    },
                    reversed,
                )
            }),
        )
    }

    // Each covered sample contributes one vote. A tie goes to the first material.
    fn finish_index(&self, coverage: &[u32; 256], total: u32) -> u32 {
        let (mut best, mut score) = (0, 0.);
        for (i, (m, &n)) in self.surfaces.iter().zip(coverage).enumerate() {
            let own = n as f32 * m.vote.priority;
            if own > score {
                best = i;
                score = own;
            }
        }
        let dim = self.surfaces[best].vote.dim;
        let scale = coverage[best] * 4 / total;
        if dim > 0 && scale < 3 {
            dim + scale
        } else {
            best as u32
        }
    }

    fn reduce(&self, grid: Grid, s: Settings, samples: impl Iterator<Item = Hit>) -> Cell {
        // For each axis, `hits` counts covered samples in both directions.
        // `back` counts just the covered samples in the reverse view.
        let mut coverage = [0u32; 256];
        let mut hits = [0u32; 3];
        let mut back = [0u32; 3];
        let mut directional = false;
        let mut color = Vec3::ZERO;
        let mut diag = Vec3::ZERO;
        let mut off = Vec3::ZERO;
        let mut weight = 0.;
        let count = s.samples * s.samples;
        for (i, hit) in samples.enumerate() {
            let axis = i / count as usize;
            let reversed = !(i as u32 % count).is_multiple_of(2);
            if hit.weight == 0. {
                continue;
            }
            let material = self.faces[hit.winner.1 as usize][3] as usize;
            if material < coverage.len() {
                coverage[material] += 1;
            }
            hits[axis] += 1;
            back[axis] += u32::from(reversed);
            directional |= hit.directional;
            let n = hit.normal;
            weight += hit.weight;
            color += hit.color * hit.weight;
            diag += n * n * hit.weight;
            off += Vec3::new(n.x * n.y, n.x * n.z, n.y * n.z) * hit.weight;
        }
        if weight == 0. {
            return Cell::default();
        }
        let d = diag / weight + Vec3::splat(0.005);
        let [xy, xz, yz] = (off / weight).to_array();
        let a = d.x.sqrt();
        let b = xy / a;
        let c = xz / a;
        let e = (d.y - b * b).max(0.00001).sqrt();
        let f = (yz - b * c) / e;
        let g = (d.z - c * c - f * f).max(0.00001).sqrt();
        let pair = |x, y| {
            u32::from(f16::from_f32(x).to_bits()) | (u32::from(f16::from_f32(y).to_bits()) << 16)
        };
        let rgb = (color / weight * 255.).round().as_uvec3();
        let finish = self.finish_index(&coverage, hits.iter().sum());
        let mut out = [
            rgb.x | (rgb.y << 8) | (rgb.z << 16) | (finish << 24),
            pair(a, b),
            pair(c, e),
            pair(f, g),
            0,
            0,
        ];
        let rate = |n: u32, total: u32| {
            if n == 0 {
                0.
            } else {
                -((total - n) as f32 / total as f32)
                    .max(0.5 / total as f32)
                    .ln()
                    / grid.edge
            }
        };
        match s.density {
            Density::Uniform => out[4] = rate(hits.iter().sum(), count * 3).to_bits(),
            Density::Directional => {
                // Density the union of accepted first hits. A directional contributor
                // requests the three-axis fit for this cell.
                let [x, y, z] = if directional {
                    hits.map(|n| rate(n, count))
                } else {
                    [rate(hits.iter().sum(), count * 3); 3]
                };
                out[4] = pair(x, y);
                out[5] = pair(z, 0.);
            }
        }
        let [all, back] = [hits, back].map(UVec3::from);
        Cell {
            record: out,
            filled: s.keep_filled.keeps(all - back, back, count),
        }
    }
}
