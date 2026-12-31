//! Rasterise clipped surfaces into three small depth buffers per worker.
use super::*;
use accel::Bounds;

/// A triangle intersected with six half spaces has at most nine corners.
fn clip(triangle: [Vec3; 3]) -> Option<Bounds> {
    let mut points = [Vec3::ZERO; 9];
    points[..3].copy_from_slice(&triangle);
    let mut n = 3;
    for axis in 0..3 {
        for plane in [0., 1.] {
            // Faces on a grid boundary belong to the cell on its positive side.
            let inside = |p: Vec3| {
                if plane == 0. {
                    p[axis] >= 0.
                } else {
                    p[axis] < 1.
                }
            };
            let input = points;
            let len = n;
            let mut a = input[n - 1];
            let mut keep = inside(a);
            n = 0;
            for &b in &input[..len] {
                if inside(b) != keep {
                    let t = (plane - a[axis]) / (b[axis] - a[axis]);
                    points[n] = a.lerp(b, t);
                    points[n][axis] = plane;
                    n += 1;
                }
                keep = inside(b);
                if keep {
                    points[n] = b;
                    n += 1;
                }
                a = b;
            }
            if n < 3 {
                return None;
            }
        }
    }
    let mut bounds = Bounds(points[0], points[0]);
    for &p in &points[1..n] {
        bounds.0 = bounds.0.min(p);
        bounds.1 = bounds.1.max(p);
    }
    Some(bounds)
}

fn overlaps(Bounds(low, high): Bounds) -> impl Fn(Vec3, Vec3) -> bool {
    move |a, b| a.cmple(high).all() && b.cmpge(low).all()
}

impl Prepared {
    /// Bake one level from instanced triangles without tracing rays.
    pub fn cpu_level(&self, grid: Grid, settings: Settings) -> Result<Level> {
        settings.validate(grid)?;
        let ids = self.active(grid);
        let seed = settings.solid_seed(grid);
        let scratch = || vec![Hit::default(); (3 * settings.samples * settings.samples) as usize];
        // Limit temporary records even if a placement spans tens of millions
        // of mostly empty cells. Each indexed batch is packed in grid order.
        let cells = ids.chunks(65536).flat_map(|chunk| {
            let raster = |buffer: &mut Vec<Hit>, &id: &u32| {
                let cell = self.raster_cell(grid, settings, id, buffer);
                if settings.opaque {
                    solid(grid, settings.density, seed, id, cell)
                } else {
                    cell.record
                }
            };
            #[cfg(feature = "parallel")]
            let records: Vec<_> = chunk.par_iter().map_init(scratch, raster).collect();
            #[cfg(not(feature = "parallel"))]
            let records: Vec<_> = {
                let mut buffer = scratch();
                chunk.iter().map(|id| raster(&mut buffer, id)).collect()
            };
            chunk
                .iter()
                .copied()
                .zip(records)
                .filter(|(_, w)| w[4] != 0 || w[5] != 0)
        });
        Ok(Level::pack(grid, settings.density, cells)?)
    }

    fn raster_cell(&self, grid: Grid, s: Settings, id: u32, buffer: &mut [Hit]) -> Cell {
        buffer.fill(Hit::default());
        let cell = grid.coords(id).as_vec3();
        let lower = grid.lower + grid.edge * cell;
        let upper = lower + grid.edge;
        // Pad the broad phase only. Clipping determines boundary ownership.
        let pad = (grid.lower.abs() + upper.abs() + Vec3::splat(grid.edge)) * (8. * f32::EPSILON);
        let bounds = Bounds(lower - pad, upper + pad);
        let seed = s.seed ^ id.wrapping_mul(0x9e3779b9);
        let mut raster = Raster {
            scene: self,
            grid,
            cell,
            lower,
            buffer,
            seed,
            size: s.samples,
        };
        self.query(
            self.root(),
            self.placed.instances.len() as u32,
            overlaps(bounds),
            |inst| {
                let Instance {
                    inv, base, count, ..
                } = self.placed.instances[inst as usize];
                let transform = self.placed.copies[inst as usize].1;
                let mirrored = transform.determinant() < 0.;
                self.query(base, count, overlaps(bounds.transform(inv)), |face| {
                    let [a, b, c, material] = self.faces[face as usize];
                    let triangle = [a, b, c]
                        .map(|i| transform.transform_point3(self.vertices[i as usize].position));
                    let two_sided = self.surfaces[material as usize].flags & 1 != 0;
                    raster.draw(triangle, inst, face, mirrored, two_sided);
                })
            },
        );
        Self::reduce(grid, s, buffer.iter().copied())
    }
}

/// Each covered stratum stores one visible fragment regardless of depth complexity.
struct Raster<'a> {
    scene: &'a Prepared,
    grid: Grid,
    cell: Vec3,
    lower: Vec3,
    buffer: &'a mut [Hit],
    size: u32,
    seed: u32,
}

impl Raster<'_> {
    fn draw(&mut self, triangle: [Vec3; 3], inst: u32, face: u32, mirrored: bool, two_sided: bool) {
        let local = triangle.map(|p| (p - self.grid.lower) / self.grid.edge - self.cell);
        let [x, y, z] = local;
        let lo = x.min(y).min(z);
        let hi = x.max(y).max(z);
        if hi.cmplt(Vec3::ZERO).any() || lo.cmpge(Vec3::ONE).any() {
            return;
        }
        // Small triangles already have a tight footprint. For larger faces
        // clip first to avoid testing the whole cell for a narrow sliver.
        // The edge and depth tests below give both cases the same coverage.
        let bounds = if (hi - lo).max_element() <= 1. {
            Bounds(lo, hi)
        } else if let Some(b) = clip(local) {
            b
        } else {
            return;
        };
        // Include strata that can round onto an edge in model coordinates.
        let pad =
            ((self.grid.lower.abs() + self.lower.abs()) / self.grid.edge + self.cell + Vec3::ONE)
                * (4. * f32::EPSILON);
        let start = ((bounds.0 - pad) * self.size as f32).as_uvec3();
        let end = ((bounds.1 + pad) * self.size as f32)
            .ceil()
            .as_uvec3()
            .min(UVec3::splat(self.size));

        let [a, b, c] = triangle;
        let size = self.size;
        let count = size * size;
        for axis in 0..3 {
            let u = (axis + 1) % 3;
            let v = (axis + 2) % 3;
            let project = |p: Vec3| Vec2::new(p[u], p[v]);
            let ab = project(b - a);
            let ac = project(c - a);
            let area = ab.perp_dot(ac);
            if area == 0. {
                continue;
            }
            let back = (area > 0.) ^ mirrored;
            for y in start[v]..end[v] {
                for x in start[u]..end[u] {
                    let offset = y * size + x;
                    let reversed = !offset.is_multiple_of(2);
                    if !two_sided && back != reversed {
                        continue;
                    }
                    let i = axis as u32 * count + offset;
                    // Keep the sample and the projected edges in model space.
                    // Dividing large positions by a fine cell width first can
                    // move an on-edge sample just outside the triangle.
                    let p = project(self.lower) + sample(self.seed, i, x, y, size) * self.grid.edge;
                    // Use the original edge functions over the clipped footprint.
                    // This also gives barycentrics for all material attributes.
                    let delta = p - project(a);
                    let wb = delta.perp_dot(ac) / area;
                    let wc = ab.perp_dot(delta) / area;
                    if wb < 0. || wc < 0. || wb + wc > 1. {
                        continue;
                    }
                    let [a, b, c] = local;
                    let z = a[axis] + (b[axis] - a[axis]) * wb + (c[axis] - a[axis]) * wc;
                    if !(0.0..1.0).contains(&z) {
                        continue;
                    }
                    let depth = if reversed { 1. - z } else { z };
                    let hit = &mut self.buffer[i as usize];
                    if hit.weight != 0. && (depth, (inst, face)) >= (hit.depth, hit.winner) {
                        continue;
                    }
                    if let Some(fragment) = self.scene.fragment(inst, face, wb, wc, depth) {
                        *hit = fragment;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_queries_match_exhaustive_rasterisation() {
        let vertices = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z]
            .map(Vertex::at)
            .to_vec();
        let mut source = Source::single(
            vertices,
            vec![[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]],
            Material::opaque(Vec3::X),
        );
        source.materials[0].double_sided = true;
        let transforms = [
            Mat4::IDENTITY,
            Mat4::from_translation(Vec3::splat(0.25)) * Mat4::from_rotation_z(0.8),
            Mat4::from_translation(Vec3::new(0.5, 0.2, 0.3))
                * Mat4::from_scale(Vec3::new(-0.75, 0.4, 0.001)),
        ];
        source.placements = transforms
            .map(|transform| Placement {
                mesh: 0,
                transform,
                color: None,
            })
            .to_vec();
        let scene = source.prepare().unwrap();
        let grid = scene.grid(0.25).unwrap();
        let s = Settings {
            samples: 5,
            density: Density::Directional,
            ..Default::default()
        };
        let ids: Vec<_> = (0..grid.cells()).collect();
        let cells: Vec<_> = ids
            .iter()
            .map(|&id| {
                let cell = grid.coords(id).as_vec3();
                let mut buffer = vec![Hit::default(); (3 * s.samples * s.samples) as usize];
                let mut raster = Raster {
                    scene: &scene,
                    grid,
                    cell,
                    lower: grid.lower + cell * grid.edge,
                    buffer: &mut buffer,
                    size: s.samples,
                    seed: s.seed ^ id.wrapping_mul(0x9e3779b9),
                };
                for (inst, transform) in transforms.iter().enumerate() {
                    for (face, &[a, b, c, _]) in scene.faces.iter().enumerate() {
                        let triangle = [a, b, c].map(|v| {
                            transform.transform_point3(scene.vertices[v as usize].position)
                        });
                        raster.draw(
                            triangle,
                            inst as u32,
                            face as u32,
                            transform.determinant() < 0.,
                            true,
                        );
                    }
                }
                Prepared::reduce(grid, s, buffer.into_iter())
            })
            .collect();
        let expected = Prepared::pack(grid, s, &ids, &cells).unwrap();
        assert_eq!(scene.cpu_level(grid, s).unwrap().words(), expected.words());
    }
}
