//! Upload the already filtered mip chain. No decoding or filtering on the draw path.
use super::*;
use lodlets::{StoredTexture, TextureFormat as F, TextureInfo};

pub(crate) fn allocate(device: &w::Device, info: TextureInfo, first: usize) -> Result<w::Texture> {
    if info.format != F::Rgba8 {
        ensure!(
            device
                .features()
                .contains(w::Features::TEXTURE_COMPRESSION_BC),
            "this model uses BC textures. Enable TEXTURE_COMPRESSION_BC on a supported GPU or bake with compress: false"
        );
    }
    let [width, height] = info.size(first);
    ensure!(
        info.aligned(first) && width.max(height) <= device.limits().max_texture_dimension_2d,
        "texture size {width}×{height} is unsupported by this device"
    );
    let format = match (info.format, info.srgb) {
        (F::Rgba8, false) => w::TextureFormat::Rgba8Unorm,
        (F::Rgba8, true) => w::TextureFormat::Rgba8UnormSrgb,
        (F::Bc5, _) => w::TextureFormat::Bc5RgUnorm,
        (F::Bc7, false) => w::TextureFormat::Bc7RgbaUnorm,
        (F::Bc7, true) => w::TextureFormat::Bc7RgbaUnormSrgb,
    };
    Ok(device.create_texture(&w::TextureDescriptor {
        label: Some("LODlets texture"),
        size: w::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        dimension: w::TextureDimension::D2,
        format,
        texture_binding_view_dimension: None,
        sample_count: 1,
        mip_level_count: (info.levels() - first) as u32,
        view_formats: &[],
        usage: w::TextureUsages::TEXTURE_BINDING
            | w::TextureUsages::COPY_DST
            | w::TextureUsages::COPY_SRC,
    }))
}

/// Include partial blocks on levels smaller than the 4×4 block size.
pub(crate) fn extent(texture: &w::Texture, level: u32) -> w::Extent3d {
    texture
        .size()
        .mip_level_size(level, w::TextureDimension::D2)
        .physical_size(texture.format())
}

pub(crate) fn write(queue: &w::Queue, texture: &w::Texture, level: u32, data: &[u8]) {
    let size = extent(texture, level);
    let stride = size.width / texture.format().block_dimensions().0
        * texture.format().block_copy_size(None).unwrap();
    queue.write_texture(
        w::TexelCopyTextureInfo {
            mip_level: level,
            ..texture.as_image_copy()
        },
        data,
        w::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(stride),
            rows_per_image: None,
        },
        size,
    );
}

pub(super) fn upload(shared: &Shared, image: &StoredTexture) -> Result<w::TextureView> {
    let first = image.first();
    let texture = allocate(&shared.device, image.info(), first)?;
    for level in first..image.info().levels() {
        write(
            &shared.queue,
            &texture,
            (level - first) as u32,
            image.bytes(level).context("missing resident texture mip")?,
        );
    }
    Ok(texture.create_view(&Default::default()))
}

/// Save complete runtime mip chains byte for byte. Input textures that need
/// conversion, or have no smaller levels, use the RGBA path.
pub(super) struct Copy {
    info: TextureInfo,
    levels: Vec<(Readback, usize, usize)>,
}

impl Copy {
    pub(super) fn record(
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        texture: &w::Texture,
        srgb: bool,
    ) -> Result<Option<Self>> {
        use w::TextureFormat as T;
        let format = match (texture.format(), srgb) {
            (T::Rgba8Unorm, false) | (T::Rgba8UnormSrgb, true) => F::Rgba8,
            (T::Bc5RgUnorm, false) => F::Bc5,
            (T::Bc7RgbaUnorm, false) | (T::Bc7RgbaUnormSrgb, true) => F::Bc7,
            _ => return Ok(None),
        };
        let info = TextureInfo {
            width: texture.width(),
            height: texture.height(),
            format,
            srgb,
        };
        if !texture.usage().contains(w::TextureUsages::COPY_SRC)
            || info.levels() != texture.mip_level_count() as usize
            || texture.depth_or_array_layers() != 1
        {
            return Ok(None);
        }
        let (bw, bh) = texture.format().block_dimensions();
        let levels = (0..texture.mip_level_count())
            .map(|mip_level| {
                let size = extent(texture, mip_level);
                let row = size.width / bw * texture.format().block_copy_size(None).unwrap();
                let stride = row.next_multiple_of(w::COPY_BYTES_PER_ROW_ALIGNMENT);
                let length = u64::from(stride) * u64::from(size.height / bh);
                ensure!(
                    length <= device.limits().max_buffer_size,
                    "texture level exceeds GPU buffer size"
                );
                let read = Readback::record_with(device, encoder, length, |encoder, buffer| {
                    let source = w::TexelCopyTextureInfo {
                        mip_level,
                        ..texture.as_image_copy()
                    };
                    let layout = w::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(stride),
                        rows_per_image: None,
                    };
                    encoder.copy_texture_to_buffer(
                        source,
                        w::TexelCopyBufferInfo { buffer, layout },
                        size,
                    );
                });
                Ok((read, row as usize, stride as usize))
            })
            .collect::<Result<_>>()?;
        Ok(Some(Self { info, levels }))
    }

    pub(super) fn wait(self, opaque: bool) -> Result<StoredTexture> {
        let levels = self
            .levels
            .into_iter()
            .map(|(read, used, stride)| {
                let bytes: Vec<u8> = read.wait()?;
                let mut data: Vec<u8> = bytes
                    .chunks(stride)
                    .flat_map(|r| &r[..used])
                    .copied()
                    .collect();
                if opaque && self.info.format == F::Rgba8 {
                    data.iter_mut().skip(3).step_by(4).for_each(|a| *a = 255);
                }
                Ok(data)
            })
            .collect::<Result<_>>()?;
        StoredTexture::new(self.info, levels)
    }
}
