//! Time GPU work in a frame and read the result later without pausing drawing.
use crate::readback::Readback;
use anyhow::{Result, ensure};
use std::sync::OnceLock;
use wgpu as w;

/// Choose a texture written by the work you want the GPU to finish before marking the time.
/// Pass a single-sample 2D view of a texture created with `TEXTURE_BINDING`.
#[derive(Clone, Copy, Debug)]
pub enum After<'a> {
    /// Use a depth-only view of a depth texture.
    Depth(&'a w::TextureView),
    /// Use a colour texture whose channels store unsigned integers.
    Integers(&'a w::TextureView),
    /// Use a colour texture read as floating-point values, such as an HDR image.
    Color(&'a w::TextureView),
}

/// Marks time between drawing passes, even on GPUs that can only record times inside a pass.
pub struct Stamp {
    depth: w::ComputePipeline,
    integers: OnceLock<w::ComputePipeline>,
    color: OnceLock<w::ComputePipeline>,
    fence: w::Buffer,
}

impl Stamp {
    /// Use a device with `TIMESTAMP_QUERY` enabled. Pass the same device to each write.
    pub fn new(device: &w::Device) -> Self {
        Self {
            depth: pipeline(device, "texture_depth_2d", ""),
            integers: OnceLock::new(),
            color: OnceLock::new(),
            fence: device.create_buffer(&w::BufferDescriptor {
                label: Some("LODlets GPU time"),
                size: 4,
                usage: w::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
        }
    }

    /// Record a short pass that reads `after`. The two `rows` select where to write its start
    /// and end times in the timestamp query set. Supply at least one index. If you supply both,
    /// use distinct indices within the set.
    pub fn write(
        &self,
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        queries: &w::QuerySet,
        after: After,
        rows: [Option<u32>; 2],
    ) {
        let (view, pipeline) = match after {
            After::Depth(view) => (view, &self.depth),
            After::Integers(view) => {
                let make = || pipeline(device, "texture_2d<u32>", ".x");
                (view, self.integers.get_or_init(make))
            }
            After::Color(view) => {
                let make = || pipeline(device, "texture_2d<f32>", ".x");
                (view, self.color.get_or_init(make))
            }
        };
        let group = device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("LODlets timestamp inputs"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: w::BindingResource::TextureView(view),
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
                query_set: queries,
                beginning_of_pass_write_index: rows[0],
                end_of_pass_write_index: rows[1],
            }),
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
}

fn pipeline(d: &w::Device, kind: &str, channel: &str) -> w::ComputePipeline {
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

/// Measures GPU work between [`begin`](Self::begin) and [`end`](Self::end). Use one command
/// encoder or submit the two in that order. You can reuse the timer for several intervals
/// per frame as long as they don't overlap.
pub struct GpuTimer {
    queries: w::QuerySet,
    resolve: w::Buffer,
    stamp: Stamp,
}

impl GpuTimer {
    /// Create a timer, or return `None` if `TIMESTAMP_QUERY` isn't enabled on this device.
    pub fn new(device: &w::Device) -> Option<Self> {
        if !device.features().contains(w::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let label = Some("LODlets GPU time");
        Some(Self {
            queries: device.create_query_set(&w::QuerySetDescriptor {
                label,
                ty: w::QueryType::Timestamp,
                count: 4,
            }),
            resolve: device.create_buffer(&w::BufferDescriptor {
                label,
                size: 32,
                usage: w::BufferUsages::QUERY_RESOLVE | w::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            stamp: Stamp::new(device),
        })
    }

    /// Start timing with a pass that reads `after`. Record the work to measure next.
    pub fn begin(&self, device: &w::Device, encoder: &mut w::CommandEncoder, after: After) {
        let rows = [Some(0), Some(1)];
        self.stamp
            .write(device, encoder, &self.queries, after, rows);
    }

    /// Stop timing after the GPU reads `after`. Submit the encoder, then check
    /// [`Elapsed::take`] on later frames.
    pub fn end(
        &self,
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        after: After,
    ) -> Elapsed {
        let rows = [Some(2), Some(3)];
        self.stamp
            .write(device, encoder, &self.queries, after, rows);
        encoder.resolve_query_set(&self.queries, 0..4, &self.resolve, 0);
        Elapsed(Readback::record(device, encoder, &self.resolve))
    }
}

/// A pending GPU measurement. Both timing passes count towards the elapsed time.
pub struct Elapsed(Readback);

impl Elapsed {
    /// Pass the nanoseconds per tick from [`wgpu::Queue::get_timestamp_period`]. Returns
    /// milliseconds, or `Ok(None)` while the result is pending. Poll the device between calls.
    ///
    /// Returns an error if the readback fails, the result was already taken, the first
    /// timestamp is zero or the last timestamp is no later than the first.
    pub fn take(&mut self, period: f32) -> Result<Option<f32>> {
        let Some(ts) = self.0.take::<u64>()? else {
            return Ok(None);
        };
        ensure!(ts[3] > ts[0] && ts[0] != 0, "invalid timestamps {ts:?}");
        Ok(Some((ts[3] - ts[0]) as f32 * period * 1e-6))
    }
}
