use super::*;
use crate::{
    GpuModel,
    bake::{GpuLevel, GpuVoxels},
    readback::Readback,
    voxels::draw::Finish,
};
use bytemuck::{Pod, Zeroable};
use lodlets::{
    ModelConfig, ModelLayout, ModelScene, Part, Use,
    voxels::{Density, encoding::Profile},
};
use wgpu::{BufferUsages as U, util::DeviceExt};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Geometry {
    lower: [f32; 3],
    edge: f32,
    dims: [u32; 3],
    mode: u32,
}
impl Geometry {
    fn new(g: Grid, mode: u32) -> Self {
        Self {
            lower: g.lower.to_array(),
            edge: g.edge,
            dims: g.dims.to_array(),
            mode,
        }
    }
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Pose {
    world: [f32; 16],
    rotation: [[f32; 4]; 3],
    size: [f32; 4],
}

pub(super) struct Kernels {
    splat: w::ComputePipeline,
    pack: w::ComputePipeline,
    timer: Option<w::QuerySet>,
}
pub(super) struct Build {
    grid: Grid,
    output: w::Buffer,
    palette: Vec<Finish>,
    done: Readback,
    pub scratch: u64,
    pub bound: u64,
}
fn storage(d: &w::Device, size: u64, usage: U) -> w::Buffer {
    d.create_buffer(&w::BufferDescriptor {
        label: Some("LODlets world chunk"),
        size,
        usage,
        mapped_at_creation: false,
    })
}
fn group(d: &w::Device, p: &w::ComputePipeline, bindings: &[(u32, &w::Buffer)]) -> w::BindGroup {
    let entries: Vec<_> = bindings
        .iter()
        .map(|&(binding, b)| w::BindGroupEntry {
            binding,
            resource: b.as_entire_binding(),
        })
        .collect();
    d.create_bind_group(&w::BindGroupDescriptor {
        label: Some("LODlets chunk inputs"),
        layout: &p.get_bind_group_layout(0),
        entries: &entries,
    })
}
fn prefix(g: Grid) -> u32 {
    4 + 3 * (g.cells() / 64)
}
pub(super) fn bytes(g: Grid, max: u32) -> u64 {
    u64::from(prefix(g) + 2 * g.cells().min(max)) * 4
}

impl Kernels {
    pub fn new(d: &w::Device) -> Self {
        let label = Some("LODlets world chunks");
        let module = d.create_shader_module(w::ShaderModuleDescriptor {
            label,
            source: w::ShaderSource::Wgsl(include_str!("fill.wgsl").into()),
        });
        let kernel = |name| {
            d.create_compute_pipeline(&w::ComputePipelineDescriptor {
                label,
                layout: None,
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let timer = d
            .features()
            .contains(w::Features::TIMESTAMP_QUERY)
            .then(|| {
                d.create_query_set(&w::QuerySetDescriptor {
                    label: None,
                    ty: w::QueryType::Timestamp,
                    count: 2,
                })
            });
        Self {
            timer,
            splat: kernel("splat"),
            pack: kernel("pack"),
        }
    }
    pub fn start(
        &self,
        gpu: Gpu<'_>,
        world: &World<'_>,
        patch: &Patch,
        debug: bool,
    ) -> Result<Build> {
        let (d, q) = gpu;
        let grid = patch.grid;
        let input = |contents: &[u8], usage| {
            d.create_buffer_init(&w::util::BufferInitDescriptor {
                label: Some("LODlets chunk parameters"),
                contents,
                usage,
            })
        };
        let dst = input(
            bytemuck::bytes_of(&Geometry::new(grid, u32::from(debug))),
            U::UNIFORM,
        );
        let mut copies = BTreeMap::<usize, Vec<Pose>>::new();
        for &slot in &patch.slots {
            let o = world
                .scene
                .get(slot)
                .context("missing chunk member")?
                .object;
            let world = o.world;
            let cols = [world.x_axis, world.y_axis, world.z_axis];
            let size = cols[0].length();
            copies
                .entry(o.look.context("missing look")?)
                .or_default()
                .push(Pose {
                    world: world.to_cols_array(),
                    rotation: cols.map(|v| (v / size).to_array()),
                    size: [size; 4],
                });
        }
        let bound = bytes(grid, patch.cells);
        let scratch = u64::from(grid.cells()) * 32;
        let bins = storage(d, scratch, U::STORAGE);
        let output = storage(d, bound, U::STORAGE | U::COPY_SRC);
        let count = storage(d, 4, U::STORAGE | U::COPY_SRC);
        let mut encoder = d.create_command_encoder(&Default::default());
        let timer = &self.timer;
        let mut palette = Vec::new();
        {
            let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                label: Some("Merge world voxels"),
                timestamp_writes: timer
                    .as_ref()
                    .map(|query_set| w::ComputePassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(0),
                        end_of_pass_write_index: Some(1),
                    }),
            });
            pass.set_pipeline(&self.splat);
            for (look, poses) in copies {
                let src = world.looks[look]
                    .as_ref()
                    .and_then(|m| m.coarse.coarsest(0))
                    .context("no source")?;
                let mut desc = vec![0u32; 264];
                let geo = Geometry::new(src.grid, src.density as u32);
                desc[..8].copy_from_slice(bytemuck::cast_slice(std::slice::from_ref(&geo)));
                for (k, value) in src.palette.iter().enumerate() {
                    let i = palette.iter().position(|v| v == value).unwrap_or_else(|| {
                        palette.push(*value);
                        palette.len() - 1
                    });
                    ensure!(i < 256, "more than 256 chunk finishes");
                    desc[8 + k] = i as u32;
                }
                let rows = input(bytemuck::cast_slice(&poses), U::STORAGE);
                let mat = input(bytemuck::cast_slice(&desc), U::STORAGE);
                let bind = group(
                    d,
                    &self.splat,
                    &[
                        (0, &dst),
                        (1, &bins),
                        (2, &src.buffer),
                        (3, &rows),
                        (4, &mat),
                    ],
                );
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(src.grid.cells() / 64, poses.len() as u32, 1);
            }
            let bind = group(
                d,
                &self.pack,
                &[(0, &dst), (1, &bins), (5, &output), (6, &count)],
            );
            pass.set_pipeline(&self.pack);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(grid.cells() / 64, 1, 1);
        }
        let done = Readback::record_with(d, &mut encoder, 24, |e, target| {
            e.copy_buffer_to_buffer(&count, 0, target, 0, 4);
            if let Some(query) = timer {
                let times = storage(d, 16, U::QUERY_RESOLVE | U::COPY_SRC);
                e.resolve_query_set(query, 0..2, &times, 0);
                e.copy_buffer_to_buffer(&times, 0, target, 8, 16);
            }
        });
        q.submit([encoder.finish()]);
        if palette.is_empty() {
            palette.push(Default::default());
        }
        Ok(Build {
            grid,
            output,
            palette,
            done,
            scratch,
            bound,
        })
    }
}
pub(super) struct Built {
    pub model: Arc<DrawModel>,
    pub bytes: u64,
    pub cells: u32,
    pub ms: f32,
}
impl Build {
    pub fn finish(&mut self, (d, q): Gpu<'_>, loader: &Loader) -> Result<Option<Built>> {
        let Some(r) = self.done.take::<u64>()? else {
            return Ok(None);
        };
        let grid = self.grid;
        let cells = r[0] as u32;
        ensure!(cells > 0 && cells <= grid.cells(), "empty or invalid chunk");
        let ms = r[2].saturating_sub(r[1]) as f32 * q.get_timestamp_period() * 1e-6;
        let size = bytes(grid, cells);
        ensure!(size <= self.bound, "chunk overflow");
        let buffer = storage(d, size, U::STORAGE | U::COPY_SRC | U::COPY_DST);
        let mut encoder = d.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.output, 0, &buffer, 0, size);
        q.submit([encoder.finish()]);
        let data = GpuVoxels {
            density: Density::Uniform,
            profile: Profile::from_parts(None, false, false, [Some((grid.lower, grid.upper()))]),
            levels: vec![GpuLevel {
                grid,
                buffer,
                words: (size / 4) as u32,
                cells,
            }],
        };
        let mut recipe = ModelConfig::default();
        recipe.voxlets.finest = Some(grid.edge);
        recipe.voxlets.levels = Some(1);
        recipe.defaults.lod = Some(Use::Voxlets.into());
        recipe.defaults.far_mesh = Some(false);
        recipe.defaults.opaque = Some(true);
        let part = Part {
            palette: self.palette.iter().map(|own| own.look).collect(),
            part_name: None,
            policy: recipe.policy(None),
            placements: vec![],
            merges: 0,
            set: None,
        };
        let layout = ModelLayout::new(ModelScene::default(), vec![part], recipe)?;
        let gpu = GpuModel {
            layout,
            from_file: false,
            lods: vec![],
            tables: vec![],
            textures: vec![],
            voxels: vec![None],
        };
        let pipeline = loader.pipelines().context("no pipeline for chunks")?;
        let m = DrawModel::new(
            (d, q),
            pipeline,
            &loader.streamer,
            None,
            (&gpu, &[Some(super::super::voxels::Voxels::Chunk(&data))]),
            std::slice::from_ref(&self.palette),
        )?;
        Ok(Some(Built {
            model: Arc::new(m),
            bytes: size,
            cells,
            ms,
        }))
    }
}
