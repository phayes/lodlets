//! Change mip allocations and their bindings together. A prepared frame keeps its old views.
use super::{
    meshes::Meshes,
    model::Pipelines,
    streamer::Streamer,
    voxels::{Reserved, Want},
};
use crate::{GpuModel, gpu::blocks};
use lodlets::{StoredTexture, TextureInfo, voxels::Error};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use wgpu as w;

pub(super) struct Appearance {
    pub(super) device: w::Device,
    pub(super) queue: w::Queue,
    pipelines: Arc<Pipelines>,
    maps: Vec<[Option<usize>; 5]>,
    base: Views,
    streaming: Vec<(usize, TextureInfo)>,
    current: Mutex<Current>,
}

type Views = Vec<Option<w::TextureView>>;
struct Current {
    meshes: Arc<Meshes>,
    views: Arc<Views>,
    generation: u64,
    memory: Vec<Vec<Reserved>>,
}

/// The independently evictable levels of a single image.
#[derive(Clone)]
pub(crate) struct Chain {
    pub image: Arc<StoredTexture>,
    slot: usize,
    owner: Weak<Appearance>,
}

impl Appearance {
    pub(super) fn new(
        (device, queue): (&w::Device, &w::Queue),
        pipelines: &Arc<Pipelines>,
        model: &GpuModel,
        images: &[Option<StoredTexture>],
        meshes: &Arc<Meshes>,
        materials: &[usize],
    ) -> Arc<Self> {
        let maps = materials
            .iter()
            .map(|&i| {
                let m = &model.layout.scene.materials[i];
                [
                    m.color_texture,
                    m.normal_texture,
                    m.clearcoat_texture,
                    m.clearcoat_roughness_texture,
                    m.metallic_roughness_texture,
                ]
            })
            .collect();
        let streaming = images
            .iter()
            .enumerate()
            .filter_map(|(slot, image)| {
                let image = image.as_ref()?;
                (image.first() > 0).then_some((slot, image.info()))
            })
            .collect();
        Arc::new(Self {
            device: device.clone(),
            queue: queue.clone(),
            pipelines: pipelines.clone(),
            maps,
            base: model.textures.clone(),
            streaming,
            current: Mutex::new(Current {
                meshes: meshes.clone(),
                views: Arc::new(model.textures.clone()),
                generation: 0,
                memory: (0..images.len()).map(|_| Vec::new()).collect(),
            }),
        })
    }

    pub(super) fn register(
        self: &Arc<Self>,
        streamer: &Streamer,
        id: u64,
        images: &[Option<StoredTexture>],
    ) -> Reserved {
        let chains = images.iter().enumerate().map(|(slot, image)| {
            let image = image.as_ref()?;
            (image.first() > 0).then(|| Chain {
                image: Arc::new(image.clone()),
                slot,
                owner: Arc::downgrade(self),
            })
        });
        let bytes = self
            .base
            .iter()
            .flatten()
            .map(|v| {
                let t = v.texture();
                let (bw, bh) = t.format().block_dimensions();
                let block = t.format().block_copy_size(None).unwrap_or(4) as u64;
                (0..t.mip_level_count())
                    .map(|k| {
                        let size = blocks::extent(t, k);
                        (size.width / bw) as u64 * (size.height / bh) as u64 * block
                    })
                    .sum::<u64>()
            })
            .sum();
        streamer.textures(id, bytes, chains)
    }
    pub(super) fn wants(&self, id: u64, offset: usize, pixels: f32, requests: &mut Vec<Want>) {
        if pixels <= 0. {
            return;
        }
        for &(slot, info) in &self.streaming {
            let side = info.width.max(info.height) as f32;
            let level = (side / pixels).log2().floor() as usize;
            if level < info.initial() {
                requests.push(Want {
                    model: id,
                    part: offset + slot,
                    level,
                });
            }
        }
    }

    fn lock(&self) -> MutexGuard<'_, Current> {
        self.current.lock().unwrap_or_else(PoisonError::into_inner)
    }
    pub(super) fn meshes(&self) -> Arc<Meshes> {
        self.lock().meshes.clone()
    }
    pub(super) fn views(&self) -> (u64, Arc<Views>) {
        let current = self.lock();
        (current.generation, current.views.clone())
    }

    pub(super) fn geometry(
        &self,
        arena: Option<&w::Buffer>,
        formats: &[u32],
        update: impl FnOnce(&mut Meshes),
    ) {
        let mut current = self.lock();
        let Current { meshes, views, .. } = &mut *current;
        let meshes = Arc::make_mut(meshes);
        if let Some(arena) = arena {
            for ((mesh, slots), &format) in meshes.list.iter_mut().zip(&self.maps).zip(formats) {
                let maps = slots.map(|s| s.and_then(|i| views[i].as_ref()));
                meshes.tables[mesh.tables][4] =
                    mesh.arena(&self.device, &self.pipelines.meshlets, arena, format, maps);
            }
        }
        update(meshes);
    }

    fn change(&self, slot: usize, view: w::TextureView, memory: Option<Reserved>) {
        let mut current = self.lock();
        if let Some(memory) = memory {
            current.memory[slot].push(memory);
        } else {
            current.memory[slot].pop();
        }
        Arc::make_mut(&mut current.views)[slot] = Some(view);
        let Current { meshes, views, .. } = &mut *current;
        for (mesh, slots) in Arc::make_mut(meshes).list.iter_mut().zip(&self.maps) {
            if slots.contains(&Some(slot)) {
                let maps = slots.map(|s| s.and_then(|i| views[i].as_ref()));
                mesh.rebind(&self.device, &self.pipelines.meshlets, maps);
            }
        }
        current.generation += 1;
    }
}

impl Chain {
    fn rows(&self, level: usize) -> (u32, u32, u32) {
        let info = self.image.info();
        let [_, height] = info.size(level);
        let rows = if info.format == lodlets::TextureFormat::Rgba8 {
            height
        } else {
            height.div_ceil(4)
        };
        let row = (info.bytes(level) / u64::from(rows)) as u32;
        (
            rows,
            row,
            row.next_multiple_of(w::COPY_BYTES_PER_ROW_ALIGNMENT),
        )
    }

    pub(crate) fn staging(&self, level: usize) -> u64 {
        let (rows, _, stride) = self.rows(level);
        u64::from(rows) * u64::from(stride)
    }

    /// Prepare the padded rows on the loading thread. The render thread submits only copies.
    pub(crate) async fn read(&self, device: &w::Device, level: usize) -> Result<w::Buffer, Error> {
        let size = self.staging(level);
        if size > device.limits().max_buffer_size
            || self
                .image
                .info()
                .size(level)
                .into_iter()
                .any(|d| d > device.limits().max_texture_dimension_2d)
        {
            return Err(Error::Invalid("texture exceeds device limits"));
        }
        let data =
            self.image
                .read(level)
                .await
                .map_err(|e| match e.downcast::<std::io::Error>() {
                    Ok(io) => Error::Io(io),
                    Err(_) => Error::Invalid("damaged texture level"),
                })?;
        let buffer = device.create_buffer(&w::BufferDescriptor {
            label: Some("LODlets texture upload"),
            size,
            usage: w::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        let mut view = buffer
            .get_mapped_range_mut(..)
            .map_err(std::io::Error::other)?;
        let (_, row, stride) = self.rows(level);
        if row == stride {
            view.copy_from_slice(&data);
        } else {
            for (i, bytes) in data.chunks_exact(row as usize).enumerate() {
                let at = i * stride as usize;
                view.slice(at..at + bytes.len()).copy_from_slice(bytes);
            }
        }
        drop(view);
        Ok(buffer)
    }

    pub(crate) fn grow(&self, level: usize, buffer: &w::Buffer, memory: Reserved) {
        self.resize(level, Some((buffer, memory)));
    }
    pub(crate) fn shrink(&self, level: usize) {
        self.resize(level + 1, None);
    }
    fn resize(&self, first: usize, new: Option<(&w::Buffer, Reserved)>) {
        let Some(owner) = self.owner.upgrade() else {
            return;
        };
        let snapshot = owner.views().1;
        let old = snapshot[self.slot].as_ref().unwrap().texture();
        if first == self.image.first() {
            owner.change(self.slot, owner.base[self.slot].clone().unwrap(), None);
            return;
        }
        let next =
            blocks::allocate(&owner.device, self.image.info(), first).expect("validated mip size");
        let grow = new.is_some();
        let mut encoder = owner.device.create_command_encoder(&Default::default());
        let memory = new.map(|(buffer, memory)| {
            let layout = w::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.rows(first).2),
                rows_per_image: None,
            };
            encoder.copy_buffer_to_texture(
                w::TexelCopyBufferInfo { buffer, layout },
                next.as_image_copy(),
                next.size(),
            );
            memory
        });
        // Keep the shared tail on the GPU when resizing.
        for level in 0..old.mip_level_count().min(next.mip_level_count()) {
            let src = level + u32::from(!grow);
            let dst = level + u32::from(grow);
            encoder.copy_texture_to_texture(
                w::TexelCopyTextureInfo {
                    mip_level: src,
                    ..old.as_image_copy()
                },
                w::TexelCopyTextureInfo {
                    mip_level: dst,
                    ..next.as_image_copy()
                },
                blocks::extent(old, src),
            );
        }
        owner.queue.submit([encoder.finish()]);
        owner.change(self.slot, next.create_view(&Default::default()), memory);
    }
}
