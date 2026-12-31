//! Build a mip chain for each distinct use of an image.
use super::{Image, Pixels, Vec3, Vec4, linear};
use crate::{MaterialSettings, ModelLayout, StoredTexture, TextureFormat, TextureInfo};
use anyhow::{Context, Result, ensure};
use std::collections::{BTreeSet, HashMap};

/// Make uncompressed mips for models created while the app is running.
/// Pixels of a cutout contribute in proportion to their opacity.
pub fn runtime_textures(images: Vec<Option<Image>>) -> Result<Vec<Option<StoredTexture>>> {
    crate::file::check_images(images.iter().flatten().map(|i| [i.width, i.height]))?;
    images
        .into_iter()
        .map(|image| {
            image
                .map(|image| {
                    let info = TextureInfo {
                        width: image.width,
                        height: image.height,
                        srgb: image.srgb,
                        format: TextureFormat::Rgba8,
                    };
                    let mut pixels = rgba(&image)?;
                    let mut levels = vec![image.rgba];
                    while levels.len() < info.levels() {
                        pixels = pixels.halve(info.srgb);
                        levels.push(bytes(&pixels, info.srgb));
                    }
                    StoredTexture::new(info, levels)
                })
                .transpose()
        })
        .collect()
}

fn rgba(image: &Image) -> Result<Pixels> {
    Pixels::new(image, |[r, g, b, a]| {
        let channel = |v: u8| {
            if image.srgb {
                linear(v)
            } else {
                v as f32 / 255.
            }
        };
        Vec4::new(channel(r), channel(g), channel(b), a as f32 / 255.)
    })
}
fn bytes(pixels: &Pixels, srgb: bool) -> Vec<u8> {
    let channel = |v: f32| {
        if !srgb {
            v
        } else if v <= 0.0031308 {
            12.92 * v
        } else {
            1.055 * v.powf(1. / 2.4) - 0.055
        }
    };
    pixels
        .values
        .iter()
        .flat_map(|v| [channel(v.x), channel(v.y), channel(v.z), v.w].map(byte))
        .collect()
}
fn byte(v: f32) -> u8 {
    (255. * v).round() as u8
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Use {
    Color(u32),
    Normal,
    Values,
    Finish {
        normal: usize,
        scale: u32,
        roughness: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Job {
    source: Option<usize>,
    usage: Use,
    limit: u32,
    compress: bool,
}

/// Bake triangle textures, splitting slots that need different cutoffs, normal filtering
/// or size limits. Pass raw images in the original material order. Updates the material
/// texture indices and roughness factors. Enable `bake-textures` for desktop BC blocks.
pub fn bake_textures(
    layout: &mut ModelLayout,
    images: Vec<Option<Image>>,
) -> Result<Vec<Option<StoredTexture>>> {
    ensure!(
        layout.used_textures().len() == images.len(),
        "wrong number of source textures"
    );
    crate::file::check_images(images.iter().flatten().map(|i| [i.width, i.height]))?;
    let mut ids = HashMap::new();
    let mut jobs = vec![None; images.len()];
    let used: BTreeSet<_> = layout
        .lods
        .iter()
        .map(|l| layout.scene.surfaces[l.surface].material)
        .collect();
    for index in used {
        let m = &mut layout.scene.materials[index];
        let settings = layout
            .recipe
            .material_rule(m.name.as_deref())
            .map(|(_, s)| *s)
            .unwrap_or_default();
        let MaterialSettings {
            max_texture: limit,
            compress,
            ..
        } = settings;
        let mut assign = |slot: &mut Option<usize>, usage: Use| {
            if slot.is_none() && !matches!(usage, Use::Finish { .. }) {
                return;
            }
            let job = Job {
                source: *slot,
                usage,
                limit,
                compress,
            };
            *slot = Some(*ids.entry(job).or_insert_with(|| {
                if let Some(id) = job.source
                    && jobs[id].is_none()
                {
                    jobs[id] = Some(job);
                    id
                } else {
                    jobs.push(Some(job));
                    jobs.len() - 1
                }
            }));
        };
        let cutoff = m
            .cutoff
            .map_or(0., |c| if m.color.w > 0. { c / m.color.w } else { 0. });
        assign(&mut m.color_texture, Use::Color(cutoff.to_bits()));
        assign(&mut m.emissive_texture, Use::Color(0));
        // Packed ORM shares one texture. Roughness filtering preserves red and blue.
        let packed =
            m.occlusion_texture.is_some() && m.occlusion_texture == m.metallic_roughness_texture;
        if !packed {
            assign(&mut m.occlusion_texture, Use::Values);
        }
        for slot in [&mut m.clearcoat_texture, &mut m.clearcoat_roughness_texture] {
            assign(slot, Use::Values);
        }
        let usage = if let Some(normal) = m.normal_texture {
            let roughness = m.roughness.to_bits();
            // The map stores the full adjusted roughness for each mip.
            m.roughness = 1.;
            Use::Finish {
                normal,
                roughness,
                scale: m.normal_scale.to_bits(),
            }
        } else {
            Use::Values
        };
        assign(&mut m.metallic_roughness_texture, usage);
        if packed {
            m.occlusion_texture = m.metallic_roughness_texture;
        }
        assign(&mut m.normal_texture, Use::Normal);
    }
    ensure!(jobs.len() <= 65536, "too many distinct texture uses");
    let image = |id: usize| {
        images
            .get(id)
            .and_then(Option::as_ref)
            .context("missing source image")
    };
    let prepare = |job: Job| -> Result<StoredTexture> {
        let normal = if let Use::Finish { normal, .. } = job.usage {
            Some(image(normal)?)
        } else {
            None
        };
        let source = job.source.map(image).transpose()?;
        let reference = normal.or(source).context("missing texture input")?;
        let resolution = source
            .filter(|s| {
                s.width as u64 * s.height as u64 > reference.width as u64 * reference.height as u64
            })
            .unwrap_or(reference);
        let info = shape(resolution, job);
        if matches!(job.usage, Use::Color(_)) {
            ensure!(reference.srgb, "base and emissive colours must be sRGB");
        } else {
            ensure!(
                !reference.srgb && !source.is_some_and(|i| i.srgb),
                "material data must be linear"
            );
        }
        let levels = match job.usage {
            Use::Normal => normals(reference, info)?,
            Use::Finish {
                scale, roughness, ..
            } => finish(
                source,
                reference,
                info,
                f32::from_bits(scale),
                f32::from_bits(roughness),
            )?,
            Use::Color(_) | Use::Values => {
                if info.size(0) == [reference.width, reference.height] {
                    ensure!(
                        reference.rgba.len() as u64
                            == 4 * reference.width as u64 * reference.height as u64,
                        "malformed texture input"
                    );
                    vec![reference.rgba.clone()]
                } else {
                    let data = resize(rgba(reference)?, info, info.srgb)?;
                    vec![bytes(&data, info.srgb)]
                }
            }
        };
        encode(info, levels, job.usage)
    };
    // Bound peak memory by processing images one at a time. Each encoder
    // can use the Rayon pool for independent block rows.
    jobs.into_iter()
        .map(|job| job.map(prepare).transpose())
        .collect()
}

fn shape(image: &Image, job: Job) -> TextureInfo {
    let scale = (job.limit as f32 / image.width.max(image.height) as f32).min(1.);
    let mut size = [image.width, image.height].map(|d| ((d as f32 * scale).round() as u32).max(1));
    let format = if job.compress && cfg!(feature = "bake-textures") && size.iter().all(|&n| n >= 4)
    {
        // Align not only the base level but also the first texture allocation.
        let mut step = 4;
        while size[0].max(size[1]) > 128 * (step / 4) && step * 2 <= size[0].min(size[1]) {
            step *= 2;
        }
        size = size.map(|d| ((d + step / 2).min(job.limit) / step).max(1) * step);
        if job.usage == Use::Normal {
            TextureFormat::Bc5
        } else {
            TextureFormat::Bc7
        }
    } else {
        TextureFormat::Rgba8
    };
    TextureInfo {
        width: size[0],
        height: size[1],
        srgb: image.srgb,
        format,
    }
}

fn resize(mut data: Pixels, info: TextureInfo, alpha: bool) -> Result<Pixels> {
    let size = glam::UVec2::new(info.width, info.height);
    if data.size == size {
        return Ok(data);
    }
    if alpha {
        for p in &mut data.values {
            *p = (p.truncate() * p.w).extend(p.w);
        }
    }
    let image = image::Rgba32FImage::from_raw(
        data.size.x,
        data.size.y,
        bytemuck::cast_slice(&data.values).to_vec(),
    )
    .context("invalid texture dimensions")?;
    let out = image::imageops::resize(
        &image,
        size.x,
        size.y,
        image::imageops::FilterType::Triangle,
    );
    let values = out
        .pixels()
        .map(|v| {
            let p = Vec4::from_array(v.0);
            if alpha && p.w > 0. {
                (p.truncate() / p.w).extend(p.w)
            } else {
                p
            }
        })
        .collect();
    Ok(Pixels { size, values })
}

fn directions(image: &Image, info: TextureInfo) -> Result<Pixels> {
    let data = Pixels::new(image, |[x, y, z, _]| {
        let n = Vec3::new(x as f32, y as f32, z as f32) * (2. / 255.) - 1.;
        let n = n.with_z(n.z.max(0.)).normalize_or(Vec3::Z);
        (n * 0.5 + 0.5).extend(1.)
    })?;
    resize(data, info, false)
}
fn normals(image: &Image, info: TextureInfo) -> Result<Vec<Vec<u8>>> {
    let mut directions = directions(image, info)?;
    let mut levels = vec![];
    loop {
        let pixels = directions
            .values
            .iter()
            .flat_map(|p| {
                let n = (p.truncate() * 2. - 1.).normalize_or(Vec3::Z);
                (n * 0.5 + 0.5).extend(1.).to_array().map(byte)
            })
            .collect();
        levels.push(pixels);
        if levels.len() == info.levels() {
            return Ok(levels);
        }
        directions = directions.halve(false);
    }
}
fn finish(
    source: Option<&Image>,
    normal: &Image,
    info: TextureInfo,
    scale: f32,
    roughness: f32,
) -> Result<Vec<Vec<u8>>> {
    let mut directions = directions(normal, info)?;
    let mut material = source
        .map(|image| resize(rgba(image)?, info, false))
        .transpose()?;
    let mut levels = vec![];
    loop {
        let pixels = directions
            .values
            .iter()
            .enumerate()
            .flat_map(|(i, p)| {
                let mut m = material.as_ref().map_or(Vec4::ONE, |data| data.values[i]);
                // The length of the average of unit normals records the spread of
                // the bumps. Add that variance to squared GGX alpha.
                let length = (p.truncate() * 2. - 1.).length().clamp(1e-4, 1.);
                let variance = ((1. - length) / length) * scale * scale;
                m.y = ((m.y * roughness).powi(4) + variance).min(1.).sqrt().sqrt();
                m.to_array().map(byte)
            })
            .collect();
        levels.push(pixels);
        if levels.len() == info.levels() {
            return Ok(levels);
        }
        directions = directions.halve(false);
        material = material.map(|m| m.halve(false));
    }
}

#[cfg(feature = "bake-textures")]
fn encode(info: TextureInfo, levels: Vec<Vec<u8>>, usage: Use) -> Result<StoredTexture> {
    use ctt::{AlphaMode, ColorSpace, Format, FormatDesc, TargetFormat};
    let mips = levels
        .iter()
        .enumerate()
        .map(|(i, data)| {
            let [width, height] = info.size(i);
            ctt::SurfaceRef {
                width,
                height,
                data,
                depth: 1,
                stride: width * 4,
                slice_stride: 0,
            }
        })
        .collect();
    let (format, color_space) = if info.srgb {
        (Format::R8G8B8A8_SRGB, ColorSpace::Srgb)
    } else {
        (Format::R8G8B8A8_UNORM, ColorSpace::Linear)
    };
    let alpha = if info.srgb {
        AlphaMode::Straight
    } else {
        AlphaMode::Opaque
    };
    let input = ctt::ImageRef {
        surfaces: vec![mips],
        kind: ctt::TextureKind::Texture2D,
        desc: FormatDesc {
            format,
            color_space,
            alpha,
        },
    };
    let compressed = |format| {
        Some(TargetFormat::Compressed {
            format,
            encoder: ctt::encoders::Encoder::Auto,
        })
    };
    let format = match info.format {
        TextureFormat::Bc5 => compressed(Format::BC5_UNORM_BLOCK),
        TextureFormat::Bc7 if info.srgb => compressed(Format::BC7_SRGB_BLOCK),
        TextureFormat::Bc7 => compressed(Format::BC7_UNORM_BLOCK),
        TextureFormat::Rgba8 => None,
    };
    let mipmap_alpha_cutoff = match usage {
        Use::Color(bits) => Some(f32::from_bits(bits)).filter(|&v| v > 0. && v <= 1.),
        _ => None,
    };
    let image = ctt::convert(
        input,
        ctt::ConvertSettings {
            format,
            mipmap: levels.len() == 1,
            mipmap_alpha_cutoff,
            allow_discarding_alpha: true,
            ..Default::default()
        },
    )
    .context("could not encode texture mips")?;
    let levels = image
        .surfaces
        .into_iter()
        .next()
        .context("encoder returned no texture")?;
    StoredTexture::new(info, levels.into_iter().map(|s| s.data).collect())
}

#[cfg(not(feature = "bake-textures"))]
fn encode(info: TextureInfo, mut levels: Vec<Vec<u8>>, _usage: Use) -> Result<StoredTexture> {
    if levels.len() == 1 {
        let image = Image {
            width: info.width,
            height: info.height,
            srgb: info.srgb,
            rgba: levels.remove(0),
        };
        return runtime_textures(vec![Some(image)])?
            .pop()
            .flatten()
            .context("missing image");
    }
    StoredTexture::new(info, levels)
}
