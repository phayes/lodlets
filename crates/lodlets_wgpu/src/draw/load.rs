//! Prepares baked models for drawing, and loads finer levels as needed.
use super::{
    gpu::{Formats, guarded},
    model::{DrawModel, Pipelines, Programs},
    streamer::{Residency, Settings, Spawn, Stats, Streamer, Wants, Watch},
    voxels::Voxels,
};
use crate::{GpuModel, Importer, ModelLayout, ModelUpload};
use anyhow::{Context, Result, anyhow};
use lodlets::ModelFile;
use std::sync::{Arc, OnceLock};
use wgpu as w;

/// A baked model, loaded from a file or already on the GPU.
pub enum Source {
    File(ModelFile),
    Gpu(GpuModel),
}

impl Source {
    pub fn layout(&self) -> &ModelLayout {
        match self {
            Self::File(file) => file.layout(),
            Self::Gpu(model) => &model.layout,
        }
    }
}

/// Prepares models that share one memory budget for triangles, voxels and textures. Threads can share it.
pub struct Loader {
    formats: Formats,
    programs: Programs,
    /// Stores the shader compilation error for subsequent load attempts.
    pipelines: OnceLock<Result<Arc<Pipelines>, String>>,
    importer: OnceLock<Result<Importer, String>>,
    pub(super) streamer: Streamer,
}

/// A model on its way to the GPU.
pub struct Loading {
    model: Arc<DrawModel>,
    /// Meshlets from files must be unpacked before drawing. Other models skip this step.
    upload: Option<Box<ModelUpload>>,
}

impl Loader {
    /// Nothing is compiled until the first model starts loading.
    ///
    /// `spawn` runs background work, such as reading voxels from files. Pass `None` to start a
    /// thread for each job.
    pub fn new(formats: Formats, programs: Programs, spawn: Option<Spawn>) -> Self {
        Self {
            formats,
            programs,
            pipelines: OnceLock::new(),
            importer: OnceLock::new(),
            streamer: Streamer::new(spawn),
        }
    }

    /// Returns `None` before [`Self::start`] or [`Self::start_with`] compiles the pipelines and if
    /// compilation fails.
    pub fn pipelines(&self) -> Option<&Arc<Pipelines>> {
        self.pipelines.get()?.as_ref().ok()
    }

    /// Returns GPU bytes reserved for loaded and incoming triangles, voxels and textures. This
    /// includes temporary buffers for moving triangle pages and excludes unused capacity in
    /// shared buffers.
    pub fn resident_bytes(&self) -> u64 {
        self.streamer.bytes()
    }

    /// Coarse fallbacks and non-streamable model data.
    pub fn pinned_bytes(&self) -> u64 {
        self.streamer.pinned_bytes()
    }

    /// Starts loading a model. This can take a while, so call it from a background thread.
    /// Always pass the same device.
    ///
    /// A model from a file starts with coarse geometry, voxels and textures. [`Self::update`] loads the others
    /// when a camera needs them.
    ///
    /// Returns an error if the device can't support the model or a shader in [`Programs`] fails to
    /// compile. After a shader error, every later call also fails. Create a new loader with
    /// corrected shaders to retry.
    pub fn start(
        &self,
        source: &Source,
        (device, queue): (&w::Device, &w::Queue),
    ) -> Result<Loading> {
        self.start_with(source, (device, queue), Residency::Auto)
    }

    /// Choose a residency policy for this model. Full in-memory sources always keep
    /// their data. For a file, use [`ModelFile::open`] to allow eviction.
    pub fn start_with(
        &self,
        source: &Source,
        (device, queue): (&w::Device, &w::Queue),
        mode: Residency,
    ) -> Result<Loading> {
        let pipelines = self.pipelines.get_or_init(|| {
            let (formats, programs) = (self.formats.clone(), self.programs.clone());
            let made = guarded(device, || Ok(Pipelines::new(device, formats, programs)));
            made.map(Arc::new)
                .map_err(|error| format!("{error:#}\n{}", self.programs.mistakes(device)))
        });
        let pipelines = pipelines
            .as_ref()
            .map_err(|error| anyhow!("the shaders can't be used: {error}"))?;
        let file = match source {
            Source::File(f) => Some(f),
            Source::Gpu(_) => None,
        };
        let prepare = |model: &GpuModel, voxels: &[Option<Voxels>]| {
            let shared = (device, queue);
            let palettes = pipelines.palettes(&model.layout);
            let source = (model, voxels);
            let model = DrawModel::new(shared, pipelines, &self.streamer, file, source, &palettes);
            let model = Arc::new(model?);
            self.set_residency(&model, mode);
            Ok::<_, anyhow::Error>(model)
        };
        let file = match source {
            Source::Gpu(model) => {
                let voxels = model.voxels.iter();
                let voxels = voxels.map(|v| v.as_ref().map(Voxels::Loaded));
                return Ok(Loading {
                    model: prepare(model, &voxels.collect::<Vec<_>>())?,
                    upload: None,
                });
            }
            Source::File(file) => file,
        };
        let voxels = file.voxels().iter();
        let voxels = voxels.map(|v| v.as_ref().map(Voxels::Stored));
        let voxels: Vec<_> = voxels.collect();
        let layout = file.layout();
        if layout.lods.is_empty() {
            // Without meshlets there is nothing to unpack, which saves compiling the importer.
            let model = GpuModel {
                lods: vec![],
                tables: vec![],
                voxels: vec![None; layout.parts.len()],
                textures: vec![None; file.images().len()],
                from_file: true,
                layout: layout.clone(),
            };
            return Ok(Loading {
                model: prepare(&model, &voxels)?,
                upload: None,
            });
        }

        let importer = self
            .importer
            .get_or_init(|| Importer::new(device, queue).map_err(|error| format!("{error:#}")));
        let importer = importer.as_ref().map_err(|e| anyhow!("{e}"))?;
        let upload = importer.upload_with(file, vec![None; layout.parts.len()])?;
        let model = upload.model().context("the upload has no model")?;
        Ok(Loading {
            model: prepare(model, &voxels)?,
            upload: Some(upload.into()),
        })
    }

    /// Changes this model's policy for all copies starting with the next update.
    pub fn set_residency(&self, model: &DrawModel, mode: Residency) {
        self.streamer.mode(model.coarse.id(), mode);
    }
    /// Use `Keep` and continue calling [`Self::update`] until this returns true.
    /// Damaged or unsupported detail stays incomplete. Check the streaming diagnostics.
    pub fn fully_loaded(&self, model: &DrawModel) -> bool {
        self.streamer.complete(model.coarse.id())
    }

    /// Loads and drops triangles, voxels and texture levels according to what the cameras want. Call this once per frame,
    /// after [`Renderer::collect`](super::Renderer::collect) and before preparing any camera.
    /// Pass the renderer's [`wants`](super::Renderer::wants).
    pub fn update(&self, device: &w::Device, wants: &mut Wants, settings: &Settings) -> Stats {
        self.update_timed(device, wants, settings, None)
    }

    /// Benchmark version of [`Self::update`] with optional CPU timings and GPU markers.
    #[doc(hidden)]
    pub fn update_timed(
        &self,
        device: &w::Device,
        wants: &mut Wants,
        settings: &Settings,
        watch: Option<&dyn Watch>,
    ) -> Stats {
        // Without pipelines there are no models.
        let pipelines = self.pipelines();
        pipelines.map_or_else(Stats::default, |pipelines| {
            let pipelines = &pipelines.voxels;
            let gpu = (device, pipelines);
            self.streamer.update(gpu, wants, settings, watch)
        })
    }
}

impl Loading {
    /// Continues the upload without waiting. Returns the model once it can be drawn, and in
    /// every later call. After an error, the model can't be loaded this way anymore.
    pub fn advance(&mut self) -> Result<Option<Arc<DrawModel>>> {
        if let Some(upload) = &mut self.upload {
            if upload.advance()?.is_none() {
                return Ok(None);
            }
            self.upload = None;
        }
        Ok(Some(self.model.clone()))
    }
}
