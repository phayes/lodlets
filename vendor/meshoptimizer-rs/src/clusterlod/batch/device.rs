use super::*;
use nibe_gpu::plan::{self, SortKey, SortOptions, SortPlan};
use std::sync::{
    mpsc::{channel, Receiver},
    Mutex, MutexGuard, OnceLock,
};
use std::time::Duration;
use wgpu::{self as w, util::DeviceExt, BufferUsages as U};

/// Three kernels, one submission and one mapped result per surface.
#[derive(Debug)]
pub(super) struct Device {
    device: w::Device,
    queue: w::Queue,
    pipelines: OnceLock<Pipelines>,
    available: Mutex<bool>,
}

#[derive(Debug)]
struct Pipelines {
    keys: w::ComputePipeline,
    sort: w::ComputePipeline,
    cluster: w::ComputePipeline,
}

const CONSTANTS: &[(&str, f64)] = include!(concat!(env!("OUT_DIR"), "/constants.rs"));
const LABEL: Option<&str> = Some("meshoptimizer initial clusters");

impl Pipelines {
    fn new(device: &w::Device) -> Self {
        let pipeline = |source: &'static str, constants: &[(&str, f64)]| {
            let module = device.create_shader_module(w::ShaderModuleDescriptor {
                label: LABEL,
                source: w::ShaderSource::Wgsl(source.into()),
            });
            device.create_compute_pipeline(&w::ComputePipelineDescriptor {
                label: LABEL,
                module: &module,
                layout: None,
                entry_point: Some("main"),
                compilation_options: w::PipelineCompilationOptions {
                    constants,
                    ..Default::default()
                },
                cache: None,
            })
        };
        Self {
            keys: pipeline(include_str!("../../../shaders/morton.wgsl"), &[]),
            sort: pipeline(
                include_str!(concat!(env!("OUT_DIR"), "/sort.wgsl")),
                CONSTANTS,
            ),
            cluster: pipeline(include_str!("../../../shaders/cluster.wgsl"), &[]),
        }
    }
}

impl Device {
    #[cfg(test)]
    pub(super) fn initialized(&self) -> bool {
        self.pipelines.get().is_some()
    }
    pub(super) fn available(&self) -> bool {
        self.available.lock().is_ok_and(|guard| *guard)
    }

    pub(super) fn new(device: &w::Device, queue: &w::Queue) -> Self {
        Self {
            device: device.clone(),
            queue: queue.clone(),
            available: Mutex::new(true),
            pipelines: OnceLock::new(),
        }
    }

    pub(super) fn submit(
        &self,
        indices: &[u32],
        positions: &[[f32; 3]],
        config: Config,
        by_vertex: bool,
        ctx: &mut Context<'_>,
    ) -> Result<Option<Readback<'_>>, Error> {
        let triangles = indices.len() / 3;
        if !(524288..1 << 24).contains(&triangles) || config.max_vertices > 128 {
            return Ok(None);
        }
        let count = triangles as u32;
        // Index keys need no position upload. Keep the shared binding layout.
        let positions = if by_vertex { &[[0.; 3]][..] } else { positions };
        let d = &self.device;
        let l = d.limits();
        let capacity = l.max_storage_buffer_binding_size.min(l.max_buffer_size);
        if l.max_compute_workgroup_storage_size < 16384
            || l.max_compute_workgroup_size_x < 256
            || l.max_compute_invocations_per_workgroup < 256
            || l.max_storage_buffers_per_shader_stage < 3
            || l.min_uniform_buffer_offset_alignment > 256
            || count.div_ceil(256) > l.max_compute_workgroups_per_dimension
            || core::mem::size_of_val(positions) as u64 > capacity
            || core::mem::size_of_val(indices) as u64 > capacity
        {
            return Ok(None);
        }
        let options = SortOptions {
            keys: &[SortKey {
                offset: 0,
                bits: if by_vertex {
                    (32 - (indices.len() as u32).leading_zeros()).min(30)
                } else {
                    30
                },
            }],
            limits: plan::Limits {
                max_groups_per_dimension: l.max_compute_workgroups_per_dimension,
                max_storage_binding_bytes: capacity,
                ..Default::default()
            },
            ..Default::default()
        };
        let Ok(sort) = SortPlan::new(count, 256, options) else {
            return Ok(None);
        };
        if sort.parameters().len() as u64 > l.max_buffer_size
            || l.max_uniform_buffer_binding_size < 48
        {
            return Ok(None);
        }
        let size = count as u64 * 4;
        let gpu_bytes = core::mem::size_of_val(positions) as u64
            + size * 6
            + sort.workspace_bytes()
            + sort.index_binding_bytes()
            + sort.parameters().len() as u64
            + 32;
        // One in-flight set of buffers per builder, even for multi-surface assets.
        if gpu_bytes > 384 << 20 {
            return Ok(None);
        }
        let mut low = [f32::INFINITY; 3];
        let mut high = [f32::NEG_INFINITY; 3];
        ctx.tick(positions.len())?;
        for v in positions {
            for i in 0..3 {
                low[i] = low[i].min(v[i]);
                high[i] = high[i].max(v[i]);
            }
        }
        let extent = (0..3).map(|i| high[i] - low[i]).fold(0f32, f32::max);
        let scale = if by_vertex { 1. } else { 1023. / extent };
        if !scale.is_normal() {
            return Ok(None);
        }
        let params = [
            low[0].to_bits(),
            low[1].to_bits(),
            low[2].to_bits(),
            scale.to_bits(),
            count,
            config.max_vertices as u32,
            config.max_triangles as u32,
            u32::from(by_vertex),
        ];
        ctx.tick(triangles)?;
        let mut available = self.available.lock().map_err(|_| Error::Device)?;
        if !*available {
            return Ok(None);
        }
        let pipelines = self.pipelines.get_or_init(|| Pipelines::new(d));
        let empty = |size, usage| {
            d.create_buffer(&w::BufferDescriptor {
                label: LABEL,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let upload = |contents: &[u8], usage| {
            d.create_buffer_init(&w::util::BufferInitDescriptor {
                label: LABEL,
                contents,
                usage,
            })
        };
        let params = upload(bytemuck::cast_slice(&params), U::UNIFORM);
        let vertices = upload(bytemuck::cast_slice(positions), U::STORAGE);
        let topology = upload(bytemuck::cast_slice(indices), U::STORAGE);
        let keys = empty(size, U::STORAGE);
        let ids = empty(sort.index_binding_bytes(), U::STORAGE);
        let scratch = empty(sort.workspace_bytes(), U::STORAGE);
        let steps = upload(sort.parameters(), U::UNIFORM);
        let runs = empty(size, U::STORAGE | U::COPY_SRC);
        let staging = empty(size, U::COPY_DST | U::MAP_READ);
        let mut encoder = d.create_command_encoder(&w::CommandEncoderDescriptor { label: LABEL });
        {
            let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                label: LABEL,
                timestamp_writes: None,
            });
            let mut dispatch = |pipeline: &w::ComputePipeline,
                                uniform: w::BindingResource<'_>,
                                buffers: [&w::Buffer; 3],
                                groups: [u32; 3]| {
                let bind = d.create_bind_group(&w::BindGroupDescriptor {
                    label: LABEL,
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[
                        w::BindGroupEntry {
                            binding: 0,
                            resource: uniform,
                        },
                        w::BindGroupEntry {
                            binding: 1,
                            resource: buffers[0].as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 2,
                            resource: buffers[1].as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 3,
                            resource: buffers[2].as_entire_binding(),
                        },
                    ],
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
            };
            dispatch(
                &pipelines.keys,
                params.as_entire_binding(),
                [&topology, &vertices, &keys],
                [count.div_ceil(256), 1, 1],
            );
            for step in sort.dispatches() {
                let uniform = w::BindingResource::Buffer(w::BufferBinding {
                    buffer: &steps,
                    offset: step.parameter_offset.into(),
                    size: w::BufferSize::new(48),
                });
                dispatch(
                    &pipelines.sort,
                    uniform,
                    [&keys, &ids, &scratch],
                    step.workgroups,
                );
            }
            dispatch(
                &pipelines.cluster,
                params.as_entire_binding(),
                [&topology, &ids, &runs],
                [count.div_ceil(512 * 16), 1, 1],
            );
        }
        encoder.copy_buffer_to_buffer(&runs, 0, &staging, 0, size);
        let (tx, rx) = channel();
        encoder.map_buffer_on_submit(&staging, w::MapMode::Read, .., move |status| {
            let _ = tx.send(status);
        });
        // Never submit another surface after an interrupted readback. The
        // previous submission may still own its device buffers.
        *available = false;
        let Some(submission) = self.queue.submit([encoder.finish()]) else {
            return Ok(None);
        };
        Ok(Some(Readback {
            device: d,
            submission: Some(submission),
            staging,
            rx,
            triangles,
            available,
        }))
    }
}

pub(super) struct Readback<'a> {
    device: &'a w::Device,
    submission: Option<w::SubmissionIndex>,
    staging: w::Buffer,
    rx: Receiver<Result<(), w::BufferAsyncError>>,
    triangles: usize,
    available: MutexGuard<'a, bool>,
}

impl Readback<'_> {
    #[cfg(test)]
    pub(super) fn disconnect(&mut self) {
        self.rx = channel().1;
    }

    fn wait(&mut self) -> bool {
        let Some(submission) = self.submission.take() else {
            return *self.available;
        };
        *self.available = self
            .device
            .poll(w::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(Duration::from_secs(30)),
            })
            .is_ok()
            && matches!(self.rx.recv_timeout(Duration::from_secs(5)), Ok(Ok(())));
        *self.available
    }

    pub(super) fn finish(mut self, ctx: &mut Context<'_>) -> Result<Option<Vec<u32>>, Error> {
        if !self.wait() {
            return Ok(None);
        }
        let triangles = self.triangles;
        let Ok(mapped) = self.staging.slice(..).get_mapped_range() else {
            *self.available = false;
            return Ok(None);
        };
        let mut result = ctx.alloc::<u32>(triangles)?;
        bytemuck::cast_slice_mut(&mut result).copy_from_slice(&mapped);
        drop(mapped);
        self.staging.unmap();
        // Verify an exact permutation before using face IDs as array indices.
        let mut seen = ctx.alloc::<u64>(triangles.div_ceil(64))?;
        for &tag in &result {
            let face = (tag & 0x00ff_ffff) as usize;
            if face >= triangles {
                return Err(Error::Device);
            }
            let mask = 1 << (face % 64);
            if seen[face / 64] & mask != 0 {
                return Err(Error::Device);
            }
            seen[face / 64] |= mask;
        }
        ctx.free(seen)?;
        Ok(Some(result))
    }
}

impl Drop for Readback<'_> {
    fn drop(&mut self) {
        // CPU setup can fail after the sort was submitted. Retire that
        // submission before releasing this builder's buffer reservation.
        if self.submission.is_some() {
            self.wait();
        }
    }
}

/// Rebuild full-width index lists from one device-ordered slice.
pub(super) fn decode(
    tags: &[u32],
    source: &[u32],
    c: Config,
    ctx: &mut Context<'_>,
) -> Result<(Vec<Pending>, Vec<u32>), Error> {
    let count = tags.iter().filter(|tag| **tag >> 24 != 0).count();
    let mut clusters = ctx.alloc::<Pending>(count)?;
    let mut idx = ctx.alloc::<u32>(tags.len() * 3)?;
    let mut first = 0;
    let mut pending = clusters.iter_mut();
    ctx.tick(tags.len())?;
    for (i, &tag) in tags.iter().enumerate() {
        let offset = (tag & 0x00ff_ffff) as usize * 3;
        idx[3 * i..3 * i + 3].copy_from_slice(&source[offset..offset + 3]);
        let vertices = (tag >> 24) as usize;
        if vertices != 0 {
            let count = i + 1 - first;
            if count > c.max_triangles || vertices > c.max_vertices {
                return Err(Error::Device);
            }
            *pending.next().ok_or(Error::Device)? = Pending {
                vertices,
                offset: first * 3,
                count: count * 3,
                refined: -1,
                bounds: LodBounds::default(),
            };
            first = i + 1;
        }
    }
    if first != tags.len() {
        return Err(Error::Device);
    }
    Ok((clusters, idx))
}
