//! Asynchronous GPU time measurements for all passes sharing a frame budget.
mod sharpen;
use super::{Budget, FrameView, Scene};
use crate::readback::Readback;
use lodlets::budget::{Controller, Sample, SharpenFrame, Timing};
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
    recording: Option<Frame>,
    target: Option<f32>,
    motion: sharpen::Cameras,
    pressure: f32,
    late_seconds: f32,
}
struct Timer {
    queries: w::QuerySet,
    resolve: w::Buffer,
    boundary: w::ComputePipeline,
    deferred: std::sync::OnceLock<w::ComputePipeline>,
    hdr: std::sync::OnceLock<w::ComputePipeline>,
    fence: w::Buffer,
}
#[derive(Default)]
struct Frame {
    sample: Sample,
    pressure: f32,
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
        self.begin_frame_with_views(
            device,
            queue,
            Budget {
                target_ms: target,
                ..Default::default()
            },
            work,
            [],
            None,
        )
    }

    /// Like [begin_frame](Self::begin_frame), with optional [Sharpen](super::Sharpen).
    /// Supply all participating views before drawing any of them. Use stable view IDs
    /// and unjittered `clip_from_world` matrices. Shadow maps do not count as cameras.
    /// Pass the scene to estimate motion at visible object distances. Without one,
    /// use a representative reverse depth of 0.01.
    pub fn begin_frame_with_views(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        budget: Budget,
        work: f32,
        views: impl IntoIterator<Item = FrameView>,
        scene: Option<&Scene>,
    ) -> Timing {
        let target = budget.target();
        if self.target != target {
            self.pending.clear();
            self.recording = None;
            self.motion = Default::default();
            self.late_seconds = 0.;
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
        if let Some(frame) = self.recording.take() {
            self.pending.push_back(frame);
        }
        let mut sample = None;
        while let Some(frame) = self.pending.front_mut() {
            if !frame.complete(queue.get_timestamp_period()) {
                break;
            }
            if !frame.invalid && frame.sample.milliseconds > 0. {
                sample = Some((frame.sample, frame.pressure))
            }
            self.pending.pop_front();
        }
        let bonus = if budget.sharpen.enabled && budget.sharpen.extra_percent > 0 {
            self.motion.update(
                budget.sharpen,
                views,
                scene,
                sample.is_some(),
                std::time::Instant::now(),
            )
        } else {
            self.motion = Default::default();
            None
        };
        let timing = self.advance(budget, work, sample, bonus);
        self.start_frame(work, timing.step);
        timing
    }

    fn advance(
        &mut self,
        budget: Budget,
        work: f32,
        sample: Option<(Sample, f32)>,
        mut bonus: Option<SharpenFrame>,
    ) -> Timing {
        let stale = sample.is_some_and(|(_, pressure)| pressure != self.pressure);
        // Count up to 100 ms of readback latency. No credit for missing or over-budget frames.
        let lag = std::mem::take(&mut self.late_seconds);
        let seconds = budget.sharpen.ramp.as_secs_f32();
        if let Some(b) = &mut bonus
            && sample.is_some()
            && b.ramp > 0.
            && seconds > 0.
        {
            if stale {
                self.late_seconds = (lag + b.ramp * seconds).min(0.1);
            } else {
                b.ramp += lag / seconds;
            }
        }
        let sample = sample.filter(|_| !stale).map(|(s, _)| s);
        let timing = self
            .control
            .advance_with_sharpen(budget.target(), work, sample, bonus);
        self.pressure = timing.pressure();
        timing
    }

    fn start_frame(&mut self, work: f32, step: u8) {
        // Skip new measurements while eight frames are in flight.
        self.recording = (self.pending.len() < 8).then(|| Frame {
            pressure: self.pressure,
            sample: Sample {
                work,
                step,
                ..Default::default()
            },
            ..Default::default()
        });
    }

    /// Ignore this frame's sample, for example when one camera is waiting for materials.
    pub fn skip_frame(&mut self) {
        if let Some(frame) = &mut self.recording {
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
        if let (Some(timer), Some(_)) = (&self.timer, &self.recording) {
            timer.stamp(device, encoder, depth, 0, &timer.boundary);
        }
    }

    /// Start an interval at an unsigned integer G-buffer, for passes that only read depth.
    pub fn begin_deferred(
        &self,
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        gbuffer: &w::TextureView,
    ) {
        if let (Some(timer), Some(_)) = (&self.timer, &self.recording) {
            timer.stamp(device, encoder, gbuffer, 0, timer.deferred(device));
        }
    }

    /// Wait on the G-buffer write before stamping the end of the interval on the GPU.
    pub fn end_deferred(
        &mut self,
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        gbuffer: &w::TextureView,
    ) {
        self.finish(device, encoder, gbuffer, |timer| timer.deferred(device));
    }

    /// Start an interval at the current filterable HDR colour attachment.
    pub fn begin_hdr(
        &self,
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        color: &w::TextureView,
    ) {
        if let (Some(timer), Some(_)) = (&self.timer, &self.recording) {
            timer.stamp(device, encoder, color, 0, timer.hdr(device));
        }
    }

    /// Stamp the interval after the HDR attachment is written.
    pub fn end_hdr(
        &mut self,
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        color: &w::TextureView,
    ) {
        self.finish(device, encoder, color, |timer| timer.hdr(device));
    }

    /// End the interval and queue a 32-byte asynchronous readback.
    pub fn end(
        &mut self,
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        depth: &w::TextureView,
    ) {
        self.finish(device, encoder, depth, |timer| &timer.boundary);
    }

    fn finish(
        &mut self,
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        view: &w::TextureView,
        boundary: impl FnOnce(&Timer) -> &w::ComputePipeline,
    ) {
        let (Some(timer), Some(frame)) = (&self.timer, &mut self.recording) else {
            return;
        };
        timer.stamp(device, encoder, view, 2, boundary(timer));
        encoder.resolve_query_set(&timer.queries, 0..4, &timer.resolve, 0);
        frame
            .pending
            .push_back(Readback::record(device, encoder, &timer.resolve));
    }
}

#[test]
fn delayed_feedback_tracks_the_ramp_across_fractional_shadow_changes() {
    let mut b = FrameBudget::default();
    let budget = Budget {
        target_ms: Some(10.),
        ..Default::default()
    };
    let mut timing = b.advance(budget, 1., None, None);
    let frame = |t: Timing, milliseconds| {
        (
            Sample {
                work: 1.,
                step: t.step,
                milliseconds,
            },
            t.pressure(),
        )
    };
    for _ in 0..4 {
        timing = b.advance(budget, 1., Some(frame(timing, 25.)), None);
    }
    assert_eq!(timing.step, 24);
    let bonus = Some(SharpenFrame {
        extra: 1.,
        ramp: 1. / 64.,
    });
    timing = b.advance(budget, 1., Some(frame(timing, 12.)), bonus);
    let mut history = vec![timing; 4];
    for i in 0..68 {
        timing = b.advance(budget, 1., Some(frame(history[i], 12.)), bonus);
        history.push(timing);
        if i < 4 {
            assert_eq!(timing.step, 24);
            assert_eq!(timing.sharpen_step, Some(23.625));
        }
        if i == 32 {
            assert_eq!(timing.sharpen_step, Some(11.625));
        }
    }
    assert_eq!(timing.sharpen_step, Some(0.));
}

#[test]
fn intermittent_sharpen_does_not_cancel_ordinary_recovery_with_delayed_samples() {
    let budget = Budget {
        target_ms: Some(16.),
        ..Default::default()
    };
    for delay in 1..=8 {
        for period in 2..=8 {
            let mut b = FrameBudget::default();
            let mut history = vec![b.advance(budget, 1., None, None); delay];
            for i in 0..1536 {
                let t = history[i];
                let sample = Sample {
                    step: t.step,
                    work: 1.,
                    milliseconds: if i < 128 { 48. } else { 14. },
                };
                let bonus = (i % period != 0).then_some(SharpenFrame {
                    extra: 0.05,
                    ramp: 1. / 60.,
                });
                let timing = b.advance(budget, 1., Some((sample, t.pressure())), bonus);
                if i == 127 {
                    assert_eq!(timing.step, Timing::STEPS);
                }
                history.push(timing);
            }
            assert_eq!(
                history.last().unwrap().step,
                0,
                "delay {delay} period {period}"
            );
        }
    }
}

#[test]
fn a_full_queue_preserves_the_measurements_in_flight() {
    let mut budget = FrameBudget::default();
    for step in 0..8 {
        budget.start_frame(1., step);
        budget.pending.push_back(budget.recording.take().unwrap());
    }
    for _ in 0..20 {
        budget.start_frame(1., 9);
        budget.skip_frame();
        assert!(budget.recording.is_none());
    }
    assert_eq!(budget.pending.len(), 8);
    assert_eq!(budget.pending.pop_front().unwrap().sample.step, 0);
    assert!(budget.pending.iter().all(|frame| !frame.invalid));
    budget.start_frame(1., 10);
    assert_eq!(budget.recording.unwrap().sample.step, 10);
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
        Self {
            queries,
            resolve,
            boundary: Self::boundary(d, "texture_depth_2d", ""),
            deferred: Default::default(),
            hdr: Default::default(),
            fence,
        }
    }
    fn deferred(&self, d: &w::Device) -> &w::ComputePipeline {
        self.deferred
            .get_or_init(|| Self::boundary(d, "texture_2d<u32>", ".x"))
    }
    fn hdr(&self, d: &w::Device) -> &w::ComputePipeline {
        self.hdr
            .get_or_init(|| Self::boundary(d, "texture_2d<f32>", ".x"))
    }
    fn boundary(d: &w::Device, kind: &str, channel: &str) -> w::ComputePipeline {
        let label = Some("LODlets timing boundary");
        let module = d.create_shader_module(w::ShaderModuleDescriptor {
            label,
            source: w::ShaderSource::Wgsl(
                format!(
                    r#"
            @group(0) @binding(0) var attachment_tex:{kind};
            @group(0) @binding(1) var<storage,read_write> marker:u32;
            @compute @workgroup_size(1)
            fn mark(){{marker+=bitcast<u32>(textureLoad(attachment_tex,vec2i(0),0){channel});}}
            "#
                )
                .into(),
            ),
        });
        d.create_compute_pipeline(&w::ComputePipelineDescriptor {
            label,
            layout: None,
            module: &module,
            entry_point: Some("mark"),
            compilation_options: Default::default(),
            cache: None,
        })
    }
    fn stamp(
        &self,
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        depth: &w::TextureView,
        index: u32,
        pipeline: &w::ComputePipeline,
    ) {
        let group = device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("LODlets timestamp inputs"),
            layout: &pipeline.get_bind_group_layout(0),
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
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
}
