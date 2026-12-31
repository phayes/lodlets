//! Asynchronous GPU time measurements for all passes sharing a frame budget.
use crate::readback::Readback;
use lodlets::budget::{Controller, Sample, Timing};
use std::collections::VecDeque;
use wgpu as w;

/// Call [begin_frame](Self::begin_frame) once, then bracket each camera's draw commands
/// with [begin](Self::begin) and [end](Self::end). Only complete frames adjust quality.
/// Use the returned timing to set the quality on every camera before preparing it.
#[derive(Default)]
pub struct FrameBudget {
    control: Controller,
    timer: Option<Timer>,
    pending: VecDeque<Frame>,
    target: Option<f32>,
}
struct Timer {
    queries: w::QuerySet,
    resolve: w::Buffer,
    boundary: w::ComputePipeline,
    fence: w::Buffer,
}
#[derive(Default)]
struct Frame {
    sample: Sample,
    pending: VecDeque<Readback>,
    invalid: bool,
}

impl FrameBudget {
    /// Pass the total estimated work of the upcoming frame. Reuse one device.
    /// Does not wait for the GPU. Poll the device between frames.
    pub fn begin_frame(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        target: Option<f32>,
        work: f32,
    ) -> Timing {
        let target = target.filter(|t| t.is_finite() && *t > 0.);
        if self.target != target {
            self.pending.clear();
            self.target = target;
            if target.is_none() {
                *self = Self::default();
            }
        }
        if target.is_none() {
            return Timing::default();
        }
        if !device.features().contains(w::Features::TIMESTAMP_QUERY) {
            return Timing {
                target_ms: target,
                unsupported: true,
                ..Default::default()
            };
        }
        self.timer.get_or_insert_with(|| Timer::new(device));
        let mut sample = None;
        while let Some(frame) = self.pending.front_mut() {
            if !frame.complete(queue.get_timestamp_period()) {
                break;
            }
            if !frame.invalid && frame.sample.milliseconds > 0. {
                sample = Some(frame.sample)
            }
            self.pending.pop_front();
        }
        let timing = self.control.advance(target, work, sample);
        // Bound the readback queue even if a caller never submits a camera.
        if self.pending.len() == 8 {
            self.pending.pop_front();
        }
        self.pending.push_back(Frame {
            sample: Sample {
                work,
                step: timing.step,
                ..Default::default()
            },
            ..Default::default()
        });
        timing
    }

    /// Ignore this frame's sample, for example when one camera is waiting for materials.
    pub fn skip_frame(&mut self) {
        if let Some(frame) = self.pending.back_mut() {
            frame.invalid = true;
        }
    }

    /// Start one interval. Intervals must be disjoint and recorded on the same encoder
    /// as their end. This is a no-op when time control is off or unsupported.
    pub fn begin(
        &self,
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        depth: &w::TextureView,
    ) {
        if let Some(timer) = &self.timer {
            timer.stamp(device, encoder, depth, 0);
        }
    }

    /// End the interval and queue a 32-byte asynchronous readback.
    pub fn end(
        &mut self,
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        depth: &w::TextureView,
    ) {
        let (Some(timer), Some(frame)) = (&self.timer, self.pending.back_mut()) else {
            return;
        };
        timer.stamp(device, encoder, depth, 2);
        encoder.resolve_query_set(&timer.queries, 0..4, &timer.resolve, 0);
        frame
            .pending
            .push_back(Readback::record(device, encoder, &timer.resolve));
    }
}
impl Frame {
    fn complete(&mut self, period: f32) -> bool {
        while let Some(read) = self.pending.front_mut() {
            match read.take::<u64>() {
                Ok(None) => return false,
                Ok(Some(ts)) if ts[3] > ts[0] && ts[0] != 0 => {
                    self.sample.milliseconds += (ts[3] - ts[0]) as f32 * period * 1e-6;
                }
                _ => self.invalid = true,
            }
            self.pending.pop_front();
        }
        true
    }
}
impl Timer {
    fn new(d: &w::Device) -> Self {
        let label = Some("LODlets GPU time");
        let queries = d.create_query_set(&w::QuerySetDescriptor {
            label,
            ty: w::QueryType::Timestamp,
            count: 4,
        });
        let resolve = d.create_buffer(&w::BufferDescriptor {
            label,
            size: 32,
            usage: w::BufferUsages::QUERY_RESOLVE | w::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let fence = d.create_buffer(&w::BufferDescriptor {
            label,
            size: 4,
            usage: w::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let module = d.create_shader_module(w::ShaderModuleDescriptor {
            label,
            source: w::ShaderSource::Wgsl(
                r#"
            @group(0) @binding(0) var depth:texture_depth_2d;
            @group(0) @binding(1) var<storage,read_write> marker:u32;
            @compute @workgroup_size(1)
            fn mark(){marker+=bitcast<u32>(textureLoad(depth,vec2i(0),0));}
        "#
                .into(),
            ),
        });
        let boundary = d.create_compute_pipeline(&w::ComputePipelineDescriptor {
            label,
            layout: None,
            module: &module,
            entry_point: Some("mark"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            queries,
            resolve,
            boundary,
            fence,
        }
    }
    fn stamp(
        &self,
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        depth: &w::TextureView,
        index: u32,
    ) {
        let group = device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("LODlets timestamp inputs"),
            layout: &self.boundary.get_bind_group_layout(0),
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: w::BindingResource::TextureView(depth),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: self.fence.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
            label: Some("LODlets timing boundary"),
            timestamp_writes: Some(w::ComputePassTimestampWrites {
                query_set: &self.queries,
                beginning_of_pass_write_index: Some(index),
                end_of_pass_write_index: Some(index + 1),
            }),
        });
        pass.set_pipeline(&self.boundary);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
}
