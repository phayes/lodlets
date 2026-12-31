//! Independently readable levels of one texture, in upload order.
use super::{
    container::{Codec, Section},
    ranges::RangeSource,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{fmt, sync::Arc};

/// Pixel or block layout of a baked texture. Both compressed formats use 16 bytes per 4×4 block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TextureFormat {
    Rgba8,
    Bc5,
    Bc7,
}

/// Dimensions at full detail. Mip zero is the largest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextureInfo {
    pub width: u32,
    pub height: u32,
    pub srgb: bool,
    pub format: TextureFormat,
}

impl TextureInfo {
    pub(super) fn validate(self) -> Result<()> {
        ensure!(
            self.width > 0
                && self.height > 0
                && self.width.max(self.height) <= super::LARGEST_IMAGE,
            "invalid texture size"
        );
        ensure!(
            self.format != TextureFormat::Bc5 || !self.srgb,
            "normal blocks require linear data"
        );
        ensure!(
            self.aligned(0),
            "block-compressed texture dimensions must be multiples of four"
        );
        Ok(())
    }

    pub fn levels(self) -> usize {
        (self.width.max(self.height).ilog2() + 1) as usize
    }
    pub fn size(self, level: usize) -> [u32; 2] {
        [self.width, self.height].map(|d| (d >> level).max(1))
    }
    pub fn bytes(self, level: usize) -> u64 {
        let [w, h] = self.size(level).map(u64::from);
        match self.format {
            TextureFormat::Rgba8 => 4 * w * h,
            _ => 16 * w.div_ceil(4) * h.div_ceil(4),
        }
    }
    /// Can this level be the largest one in a GPU allocation?
    pub fn aligned(self, level: usize) -> bool {
        self.format == TextureFormat::Rgba8 || self.size(level).iter().all(|d| d.is_multiple_of(4))
    }
    /// Largest level resident at startup, normally no more than 128 pixels on either axis.
    pub fn initial(self) -> usize {
        let mut level = 0;
        while self.size(level).into_iter().any(|d| d > 128) && self.aligned(level + 1) {
            level += 1;
        }
        level
    }
}

/// One complete GPU texture. Entries for large mips may still refer to a file.
#[derive(Clone, Debug, PartialEq)]
pub struct StoredTexture {
    info: TextureInfo,
    levels: Vec<Mip>,
}

#[derive(Clone)]
enum Mip {
    Resident(Arc<[u8]>),
    File(Arc<dyn RangeSource>, Section),
}
impl PartialEq for Mip {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Resident(a), Self::Resident(b)) => a == b,
            (Self::File(_, a), Self::File(_, b)) => a == b,
            _ => false,
        }
    }
}
impl fmt::Debug for Mip {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::File(_, s) => s.fmt(f),
            Self::Resident(bytes) => f.debug_tuple("Resident").field(&bytes.len()).finish(),
        }
    }
}

impl StoredTexture {
    /// Supply every level, largest first, without row padding.
    pub fn new(info: TextureInfo, levels: Vec<Vec<u8>>) -> Result<Self> {
        info.validate()?;
        ensure!(
            levels.len() == info.levels()
                && levels
                    .iter()
                    .enumerate()
                    .all(|(i, l)| l.len() as u64 == info.bytes(i)),
            "a texture has missing or incorrectly sized mip levels"
        );
        Ok(Self {
            info,
            levels: levels
                .into_iter()
                .map(|b| Mip::Resident(b.into()))
                .collect(),
        })
    }
    pub fn info(&self) -> TextureInfo {
        self.info
    }
    pub fn bytes(&self, level: usize) -> Option<&[u8]> {
        match self.levels.get(level)? {
            Mip::Resident(b) => Some(b),
            Mip::File(..) => None,
        }
    }
    /// First mip available without fetching anything else.
    pub fn first(&self) -> usize {
        self.levels.partition_point(|m| matches!(m, Mip::File(..)))
    }
    /// Exact GPU payload size starting at `level`.
    pub fn gpu_bytes(&self, level: usize) -> u64 {
        (level..self.info.levels())
            .map(|i| self.info.bytes(i))
            .sum()
    }
    /// Bytes still to fetch at this level. Zero for a resident level.
    pub fn unread(&self, level: usize) -> u64 {
        match &self.levels[level] {
            Mip::File(_, section) => section.stored,
            Mip::Resident(_) => 0,
        }
    }
    /// Read and verify one mip. The returned bytes can go straight to the GPU.
    pub async fn read(&self, level: usize) -> Result<Arc<[u8]>> {
        match self
            .levels
            .get(level)
            .context("texture mip index out of range")?
        {
            Mip::Resident(b) => Ok(b.clone()),
            Mip::File(source, section) => {
                let bytes = source.read(section.range()).await?;
                Ok(section.decode(&bytes)?.into_owned().into())
            }
        }
    }

    pub(super) fn open(
        info: TextureInfo,
        bytes: &[u8],
        source: Option<&Arc<dyn RangeSource>>,
        mut lookup: impl FnMut(usize) -> Option<Section>,
    ) -> Result<Self> {
        info.validate()?;
        let levels = (0..info.levels())
            .map(|level| {
                let section = lookup(level).context("missing texture level")?;
                ensure!(
                    section.decoded == info.bytes(level)
                        && match section.codec {
                            Codec::Raw => section.decoded == section.stored,
                            Codec::Zstd => section.stored > 0 && section.stored < section.decoded,
                        },
                    "incorrect texture mip length"
                );
                if let Some(data) = section.within(bytes) {
                    Ok(Mip::Resident(section.decode(data)?.into_owned().into()))
                } else {
                    ensure!(
                        level < info.initial(),
                        "the file head lacks a coarse texture level"
                    );
                    Ok(Mip::File(
                        source.context("the texture is truncated")?.clone(),
                        section,
                    ))
                }
            })
            .collect::<Result<_>>()?;
        Ok(Self { info, levels })
    }
}

// The maximum dimension is 16384, so the low four bits can name any mip.
pub(super) fn index(slot: usize, level: usize) -> u32 {
    (slot as u32) << 4 | level as u32
}

/// Mips needed to draw immediately, followed by successive refinements of every texture.
pub(super) fn order(images: &[Option<StoredTexture>]) -> (usize, Vec<(usize, usize)>) {
    let mut list = vec![];
    let used = || {
        images
            .iter()
            .enumerate()
            .filter_map(|(i, t)| Some((i, t.as_ref()?.info())))
    };
    for (i, info) in used() {
        list.extend(
            (info.initial()..info.levels())
                .rev()
                .map(|level| (i, level)),
        );
    }
    let head = list.len();
    for step in 1..=used().map(|(_, t)| t.initial()).max().unwrap_or(0) {
        list.extend(used().filter_map(|(i, t)| Some((i, t.initial().checked_sub(step)?))));
    }
    (head, list)
}
