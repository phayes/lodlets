//! Brings a frame's draw counts back to the CPU, and which levels it wanted.
use super::{
    draw,
    ids::ViewId,
    streamer::Wants,
    voxels::{self, Tally, Want},
};
use crate::voxels::bake::Readback;
use wgpu as w;

pub(super) struct Requests {
    pub camera: ViewId,
    pub soon: Vec<Want>,
    pub feedback: Vec<super::pages::Feedback>,
    /// Shadow views in shader order. None for reuse, zero for uncached, otherwise the layer generation.
    pub shadows: Vec<(ViewId, Option<u64>)>,
}

/// What a frame drew, on its way back to the CPU.
pub struct Report {
    pub(super) camera: ViewId,
    read: Readback,
    /// One flag per meshlet batch, true for shadow maps.
    meshlets: Vec<bool>,
    voxels: Tally,
    /// Levels requested by the camera.
    soon: Vec<Want>,
    feedback: Vec<super::pages::Feedback>,
    feedback_start: usize,
    shadows: Vec<(ViewId, Option<u64>)>,
}

/// Totals over a frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Totals {
    pub meshlets: draw::Totals,
    /// Boxes of voxels drawn for the camera and for shadows. A box holds all voxels of one part of
    /// an object. See [`Self::cells`] for the number of voxels.
    pub voxels: [u64; 2],
    /// Voxels in the boxes drawn for the camera, at the size they are drawn in. This includes
    /// voxels that others hide, and all those of parts that are still changing to or from voxels.
    pub cells: u64,
    /// Number of distance ranges (slices) that contain voxels in the camera's view. Only scenes
    /// with many overlapping models use more than one slice. A single pass can draw several slices
    /// from near to far. See [`FrameSettings::voxel_passes`].
    ///
    /// [`FrameSettings::voxel_passes`]: super::FrameSettings::voxel_passes
    pub slices: usize,
}

impl Report {
    /// Records a copy of meshlet and voxel counts for CPU readback. Returns `None`
    /// if the combined counts exceed the device's buffer size limit.
    ///
    /// `soon` includes texture levels and voxels the camera will need soon.
    pub fn record(
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        Requests {
            camera,
            soon,
            feedback,
            shadows,
        }: Requests,
        meshlets: Option<&draw::Frame>,
        voxels: &voxels::Frame,
    ) -> Option<Self> {
        let meshlet_counts = meshlets.map(draw::Frame::counts);
        let first = meshlet_counts.map_or(0, |(_, bytes)| bytes);
        let (voxel_counts, rest) = voxels.counts();
        // A buffer can't be empty.
        let feedback_start = first + rest;
        let bytes = (feedback_start + feedback.iter().map(|f| f.buffer.size()).sum::<u64>()).max(4);
        if bytes > device.limits().max_buffer_size {
            return None;
        }
        let read = Readback::record_with(device, encoder, bytes, |encoder, staging| {
            if let Some((counts, _)) = meshlet_counts {
                encoder.copy_buffer_to_buffer(counts, 0, staging, 0, first);
            }
            if rest > 0 {
                encoder.copy_buffer_to_buffer(voxel_counts, 0, staging, first, rest);
            }
            let mut offset = feedback_start;
            for f in &feedback {
                encoder.copy_buffer_to_buffer(&f.buffer, 0, staging, offset, f.buffer.size());
                encoder.clear_buffer(&f.buffer, 0, None);
                offset += f.buffer.size();
            }
        });
        Some(Self {
            camera,
            read,
            meshlets: meshlets.map_or_else(Vec::new, draw::Frame::shadows),
            voxels: voxels.tally(),
            soon,
            feedback,
            feedback_start: (feedback_start / 4) as usize,
            shadows,
        })
    }

    /// Returns `None` while the copy is pending or an error if readback fails. Replaces what
    /// the camera wanted before.
    pub fn take(
        &mut self,
        wants: &mut Wants,
        cache: Option<&mut super::shadow::Shadows>,
    ) -> anyhow::Result<Option<Totals>> {
        let Some(words) = self.read.take::<u32>()? else {
            return Ok(None);
        };
        let (counts, mut pages) = words.split_at(self.feedback_start);
        let shadows = wants.shadow_pages(self.camera, &self.shadows);
        let mut touched = std::collections::HashMap::new();
        for f in &self.feedback {
            let (own, tail) = pages.split_at((f.buffer.size() / 4) as usize);
            let mask = f.collect(own, &mut self.soon, shadows);
            if mask != 0 {
                touched.insert(f.id, mask);
            }
            pages = tail;
        }
        if let Some(cache) = cache {
            for (i, &(id, drawn)) in self.shadows.iter().enumerate() {
                if let Some(generation) = drawn
                    && generation != 0
                {
                    let bit = 1u64 << i.min(63);
                    cache.settle(id, generation, |model| {
                        touched.get(&model).is_some_and(|&mask| mask & bit != 0)
                    });
                }
            }
        }
        let (meshlets, rest) = draw::Totals::read(counts, &self.meshlets);
        let own = self.voxels.wants(rest).chain(self.soon.drain(..));
        wants.replace(self.camera, own.collect());
        Ok(Some(Totals {
            meshlets,
            voxels: self.voxels.drawn(rest),
            cells: self.voxels.cells(rest),
            slices: self.voxels.slices(rest),
        }))
    }
}
