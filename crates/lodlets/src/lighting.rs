//! A sparse, density-only copy of a model, independent of its visible LODs.
use crate::{
    ModelConfig, Part, SourceModel, bake,
    voxels::{Grid, MAX_LEVELS},
};
use anyhow::{Context, Result, ensure};
use glam::{UVec3, Vec3};
use std::io::{Cursor, Read};
use twox_hash::XxHash3_128;

/// A cell index in x-fastest linear order and the optical depth across one cell.
/// Light travelling this distance is multiplied by `exp(-depth)`.
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable, PartialEq)]
#[repr(C)]
pub struct Sample {
    pub index: u32,
    pub depth: f32,
}

/// A validated field of optical depths, in increasing cell order.
#[derive(Debug)]
pub struct Field {
    grid: Grid,
    samples: Vec<Sample>,
}

impl Field {
    /// Accepts an app's own density samples, including geometry drawn by another renderer.
    pub fn new(grid: Grid, samples: Vec<Sample>) -> Result<Self> {
        grid.validate()?;
        ensure!(
            samples.iter().all(|c| c.index < grid.cells()
                && c.depth.is_finite()
                && c.depth > 0.
                && c.depth <= 64.)
                && samples.windows(2).all(|p| p[0].index < p[1].index),
            "invalid light field samples"
        );
        Ok(Self { grid, samples })
    }
    pub fn grid(&self) -> Grid {
        self.grid
    }
    pub fn samples(&self) -> &[Sample] {
        &self.samples
    }
}

/// Coarse copies of the same object at increasing cell widths.
#[derive(Debug)]
pub struct LightCopy(Vec<Field>);

const SIGNATURE: &[u8; 8] = b"LODLITE1";
const LIMIT: usize = 128 << 20;

impl LightCopy {
    pub fn new(fields: Vec<Field>) -> Result<Self> {
        ensure!(
            (1..=MAX_LEVELS).contains(&fields.len())
                && fields.windows(2).all(|p| p[1].grid.edge > p[0].grid.edge),
            "invalid light field levels"
        );
        Ok(Self(fields))
    }
    pub fn fields(&self) -> &[Field] {
        &self.0
    }

    /// Samples every placement in a valid source model, including triangles and alpha masks.
    /// Each level doubles the preceding cell width. The visible part policies are ignored.
    pub fn bake(
        model: &SourceModel,
        config: &ModelConfig,
        edge: f32,
        levels: usize,
    ) -> Result<Self> {
        ensure!(
            (1..=MAX_LEVELS).contains(&levels),
            "invalid light level count"
        );
        let part = Part {
            palette: vec![],
            part_name: None,
            policy: config.policy(None),
            placements: (0..model.scene.placements.len()).collect(),
            merges: 0,
            set: None,
        };
        let edges: Vec<_> = (0..levels).map(|i| edge * (1u32 << i) as f32).collect();
        let data = part.source(model, config)?.prepare()?.bake(
            &edges,
            bake::Settings {
                samples: 4,
                ..Default::default()
            },
        )?;
        let mut fields = vec![];
        for level in data.levels() {
            let grid = level.grid();
            let mut samples = Vec::with_capacity(level.occupied());
            for c in level.occupied_cells() {
                let index = c.x + grid.dims.x * (c.y + grid.dims.y * c.z);
                let depth = f32::from_bits(level.record(c).unwrap()[4]) * grid.edge;
                samples.push(Sample { index, depth });
            }
            samples.sort_unstable_by_key(|s| s.index);
            fields.push(Field::new(grid, samples)?);
        }
        Self::new(fields)
    }

    /// Encodes up to 128 MiB of samples and metadata into a compressed sidecar.
    /// Include source, settings and light widths in the cache key.
    pub fn encode(&self, key: [u8; 16]) -> Result<Vec<u8>> {
        let mut data = Vec::new();
        for field in &self.0 {
            let g = field.grid;
            ensure!(
                data.len() + 32 + 8 * field.samples.len() <= LIMIT,
                "light data exceeds the sidecar limit"
            );
            for n in g
                .lower
                .to_array()
                .map(f32::to_bits)
                .into_iter()
                .chain([g.edge.to_bits()])
                .chain(g.dims.to_array())
                .chain([field.samples.len() as u32])
            {
                data.extend(n.to_le_bytes());
            }
            let mut prev = 0;
            for c in &field.samples {
                data.extend((c.index - prev).to_le_bytes());
                prev = c.index;
            }
            for c in &field.samples {
                data.extend(c.depth.to_le_bytes());
            }
        }
        let mut out = SIGNATURE.to_vec();
        out.extend(key);
        out.extend(XxHash3_128::oneshot(&data).to_le_bytes());
        out.extend(zstd::bulk::compress(&data, 3)?);
        Ok(out)
    }
    /// Rejects stale, corrupt and oversized sidecars before uploading to a device.
    pub fn decode(bytes: &[u8], key: [u8; 16]) -> Result<Self> {
        ensure!(
            bytes.len() > 40 && &bytes[..8] == SIGNATURE && bytes[8..24] == key,
            "unknown or stale light copy"
        );
        let mut decoder = zstd::stream::Decoder::new(&bytes[40..])?;
        decoder.window_log_max(27)?;
        let mut data = vec![];
        decoder.take(LIMIT as u64 + 1).read_to_end(&mut data)?;
        ensure!(
            data.len() <= LIMIT && XxHash3_128::oneshot(&data).to_le_bytes() == bytes[24..40],
            "bad light data"
        );
        let mut input = Cursor::new(data.as_slice());
        fn word(c: &mut Cursor<&[u8]>) -> Result<u32> {
            let mut bytes = [0; 4];
            c.read_exact(&mut bytes)?;
            Ok(u32::from_le_bytes(bytes))
        }
        let mut fields = vec![];
        while input.position() < data.len() as u64 {
            ensure!(fields.len() < MAX_LEVELS, "too many fields");
            let mut f = || word(&mut input).map(f32::from_bits);
            let lower = Vec3::new(f()?, f()?, f()?);
            let edge = f()?;
            let dims = UVec3::new(word(&mut input)?, word(&mut input)?, word(&mut input)?);
            let grid = Grid { lower, edge, dims };
            grid.validate()?;
            let n = word(&mut input)?;
            ensure!(
                n <= grid.cells() && n as usize <= (data.len() - input.position() as usize) / 8,
                "invalid cell count"
            );
            let mut samples = Vec::with_capacity(n as usize);
            let mut index = 0u32;
            for _ in 0..n {
                index = index
                    .checked_add(word(&mut input)?)
                    .context("cell index overflow")?;
                samples.push(Sample { index, depth: 0. });
            }
            for c in &mut samples {
                c.depth = f32::from_bits(word(&mut input)?);
            }
            fields.push(Field::new(grid, samples)?);
        }
        Self::new(fields)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn light_copy_round_trip() {
        let grid = Grid {
            lower: Vec3::splat(-1.),
            edge: 0.5,
            dims: UVec3::splat(4),
        };
        let a = Sample {
            index: 0,
            depth: 0.42,
        };
        let b = Sample {
            index: 63,
            depth: 4.,
        };
        for bad in [
            vec![b, b],
            vec![b, a],
            vec![Sample { index: 64, ..a }],
            vec![Sample {
                depth: f32::NAN,
                ..a
            }],
        ] {
            assert!(Field::new(grid, bad).is_err());
        }
        let copy = LightCopy::new(vec![Field::new(grid, vec![a, b]).unwrap()]).unwrap();
        let mut data = copy.encode([1; 16]).unwrap();
        let got = LightCopy::decode(&data, [1; 16]).unwrap();
        assert_eq!(got.fields()[0].samples(), [a, b]);
        assert_eq!(got.fields()[0].grid().upper(), grid.upper());
        assert!(LightCopy::decode(&data, [2; 16]).is_err());
        data.pop();
        assert!(LightCopy::decode(&data, [1; 16]).is_err());
    }
}
