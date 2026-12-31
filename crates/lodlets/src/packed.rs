//! Vertex buffers for drawing and storage. Use `Vertex` while baking.
use crate::{
    Material, Vertex,
    bake::{accel, valid_color},
};
use anyhow::{Result, ensure};
use glam::{Vec2, Vec2Swizzles, Vec3, Vec4};

/// The first word of a vertex buffer. The low four bits give the row length in words.
/// Rows contain xyz, an octahedral normal, optional UV and an optional signed tangent.
/// See `layout/vertex.wesl` for the corresponding shader functions.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct VertexFormat(u32);

const WIDE: u32 = 16;
const TANGENT: u32 = 32;
const FLAT: u32 = 0x8000_8000;

impl VertexFormat {
    /// Repeating UVs, keep_uvs and opacity masks use two floats to keep texel choices exact.
    /// Other UVs use two 16-bit fractions in one word.
    pub fn new(material: &Material, repeating: bool) -> Self {
        if !material.has_uvs() {
            return Self(4);
        }
        Self::textured(
            repeating
                || material.keep_uvs
                || (material.cutoff.is_some() && material.color_texture.is_some()),
            material.has_tangents(),
        )
    }

    fn textured(repeating: bool, tangents: bool) -> Self {
        let uv = if repeating { WIDE | 6 } else { 5 };
        Self(if tangents { (uv + 1) | TANGENT } else { uv })
    }

    pub fn header(self) -> u32 {
        self.0
    }
    pub fn stride(self) -> usize {
        (self.0 & 15) as usize
    }
    /// Byte length of the header and the given number of rows, excluding colours.
    pub fn bytes(self, count: u32) -> u64 {
        4 + 4 * self.stride() as u64 * u64::from(count)
    }
    pub(crate) fn check_row(self, row: &[u32]) -> Result<()> {
        ensure!(
            row[..3].iter().all(|&w| f32::from_bits(w).is_finite())
                && (!self.wide() || row[4..6].iter().all(|&w| f32::from_bits(w).is_finite())),
            "a vertex has a value that isn't a finite number"
        );
        Ok(())
    }
    fn wide(self) -> bool {
        self.0 & WIDE != 0
    }
    fn tangents(self) -> bool {
        self.0 & TANGENT != 0
    }
}

fn signs(v: Vec2) -> Vec2 {
    v.map(|x| if x < 0. { -1. } else { 1. })
}

// The two signed components never take their most negative value. Reserve it for missing data.
fn direction(v: Vec3, tangent: bool) -> u32 {
    if v.length_squared() <= 1e-20 {
        return FLAT;
    }
    let scale = v.abs().max_element();
    let n = v / scale;
    let p = n.truncate() / n.abs().element_sum();
    let p = if n.z < 0. {
        (Vec2::ONE - p.yx().abs()) * signs(p)
    } else {
        p
    };
    let [x, y] = (p * Vec2::new(32767., if tangent { 16383. } else { 32767. }))
        .round()
        .as_ivec2()
        .to_array();
    (x as u32 & 65535) | ((y as u32 & if tangent { 32767 } else { 65535 }) << 16)
}

fn decode(word: u32, tangent: bool) -> Vec3 {
    if word == FLAT {
        return Vec3::ZERO;
    }
    let x = word as i16 as f32 / 32767.;
    let y = if tangent {
        ((word << 1) as i32 >> 17) as f32 / 16383.
    } else {
        (word as i32 >> 16) as f32 / 32767.
    };
    let p = Vec2::new(x, y);
    let z = 1. - x.abs() - y.abs();
    (p + signs(p) * z.min(0.)).extend(z).normalize()
}

/// Packed vertices of one surface, without any extra vertices added by leaf growth.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedVertices(Vec<u32>);

impl PackedVertices {
    /// Packs the attributes that the material uses. Positions always keep their exact bits.
    pub fn pack(material: &Material, vertices: &[Vertex]) -> Result<Self> {
        ensure!(!vertices.is_empty(), "no vertices");
        let repeating = material.has_uvs()
            && vertices
                .iter()
                .any(|v| v.uv.min_element() < 0. || v.uv.max_element() > 1.);
        let format = VertexFormat::new(material, repeating);
        let mut words = Vec::with_capacity(1 + vertices.len() * format.stride());
        words.push(format.header());
        for v in vertices {
            ensure!(
                v.position.is_finite()
                    && v.normal.is_finite()
                    && v.uv.is_finite()
                    && v.tangent.is_finite(),
                "a vertex has a value that isn't a finite number"
            );
            words.extend(v.position.to_array().map(f32::to_bits));
            words.push(direction(v.normal, false));
            if format.wide() {
                words.extend(v.uv.to_array().map(f32::to_bits));
            } else if format.stride() > 4 {
                let [x, y] = (v.uv * 65535.).round().as_uvec2().to_array();
                words.push(x | y << 16);
            }
            if format.tangents() {
                words.push(
                    direction(v.tangent.truncate(), true) | (u32::from(v.tangent.w < 0.) << 31),
                );
            }
        }
        Ok(Self(words))
    }

    /// Checks the header, row lengths and floating-point values of a saved buffer.
    pub fn from_words(words: Vec<u32>) -> Result<Self> {
        let Some((&header, data)) = words.split_first() else {
            anyhow::bail!("missing vertex format")
        };
        let f = VertexFormat(header);
        ensure!(
            header == 4 || f == VertexFormat::textured(f.wide(), f.tangents()),
            "unknown vertex format"
        );
        ensure!(
            !data.is_empty() && data.len().is_multiple_of(f.stride()),
            "invalid vertex length"
        );
        for row in data.chunks_exact(f.stride()) {
            f.check_row(row)?;
        }
        Ok(Self(words))
    }
    pub fn words(&self) -> &[u32] {
        &self.0
    }
    pub fn format(&self) -> VertexFormat {
        VertexFormat(self.0[0])
    }
    pub fn len(&self) -> usize {
        (self.0.len() - 1) / self.format().stride()
    }
    pub fn is_empty(&self) -> bool {
        self.0.len() == 1
    }

    /// Decodes a row. Requires `index < self.len()`. Omitted attributes are zero.
    pub fn vertex(&self, index: usize) -> Vertex {
        let f = self.format();
        let row = &self.0[1 + index * f.stride()..][..f.stride()];
        let position = Vec3::from_array([row[0], row[1], row[2]].map(f32::from_bits));
        let uv = if f.wide() {
            Vec2::new(f32::from_bits(row[4]), f32::from_bits(row[5]))
        } else if f.stride() > 4 {
            Vec2::new((row[4] & 65535) as f32, (row[4] >> 16) as f32) / 65535.
        } else {
            Vec2::ZERO
        };
        let tangent = if f.tangents() && row[f.stride() - 1] != FLAT {
            let word = row[f.stride() - 1];
            decode(word, true).extend(if word >> 31 == 1 { -1. } else { 1. })
        } else {
            Vec4::ZERO
        };
        Vertex {
            position,
            uv,
            normal: decode(row[3], false),
            tangent,
        }
    }
}

/// Linear RGB with nine bits per channel and a shared five-bit exponent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(transparent)]
pub struct VertexColor(pub u32);
impl VertexColor {
    pub fn pack(color: Vec3) -> Result<Self> {
        ensure!(
            valid_color(color),
            "a vertex colour is negative, too large or not a number"
        );
        Ok(Self(accel::pack_color(color)))
    }
    pub fn unpack(self) -> Vec3 {
        accel::unpack_color(self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_position_bits_and_only_the_required_attributes() {
        let mut v = Vertex {
            position: Vec3::new(-0., f32::MIN_POSITIVE, 713.123),
            normal: Vec3::NEG_Z,
            uv: Vec2::new(1., 0.456),
            tangent: Vec3::X.extend(-1.),
        };
        let mut m = Material::default();
        let pack = |m: &Material, v: Vertex, stride: usize| {
            let buf = PackedVertices::pack(m, &[v, v]).unwrap();
            assert_eq!(buf.format().stride(), stride);
            assert_eq!(buf.words().len(), 1 + stride * 2);
            assert_eq!(
                buf.format().bytes(2),
                std::mem::size_of_val(buf.words()) as u64
            );
            assert_eq!(
                PackedVertices::from_words(buf.words().to_vec()).unwrap(),
                buf
            );
            let out = buf.vertex(1);
            assert_eq!(
                v.position.to_array().map(f32::to_bits),
                out.position.to_array().map(f32::to_bits)
            );
            assert_eq!(out.normal, v.normal);
            assert_eq!(
                out.tangent,
                if m.has_tangents() {
                    v.tangent
                } else {
                    Vec4::ZERO
                }
            );
            if buf.format().wide() {
                assert_eq!(v.uv, out.uv);
            } else if m.has_uvs() {
                assert!(out.uv.abs_diff_eq(v.uv, 0.5 / 65535. + f32::EPSILON));
            } else {
                assert_eq!(out.uv, Vec2::ZERO);
            }
        };
        pack(&m, v, 4);
        m.occlusion_texture = Some(0);
        pack(&m, v, 5);
        pack(
            &Material {
                keep_uvs: true,
                ..Default::default()
            },
            v,
            7,
        );
        pack(
            &Material {
                color_texture: Some(0),
                cutoff: Some(0.5),
                ..Default::default()
            },
            v,
            6,
        );
        m.normal_texture = Some(1);
        pack(&m, v, 6);
        v.uv = Vec2::new(-234.625, 10_000.25);
        pack(&m, v, 7);
        m.normal_texture = None;
        pack(&m, v, 6);
        pack(
            &Material {
                keep_uvs: true,
                ..Default::default()
            },
            v,
            7,
        );
        pack(&Material::default(), v, 4);
    }

    #[test]
    fn directions_round_trip_in_all_octants_and_keep_handedness() {
        let m = Material {
            keep_uvs: true,
            ..Default::default()
        };
        for x in -4..=4 {
            for y in -4..=4 {
                for z in -4..=4 {
                    let n = Vec3::new(x as f32, y as f32, z as f32).normalize_or_zero();
                    for sign in [-1., 1.] {
                        let v = Vertex {
                            normal: n,
                            tangent: n.extend(sign),
                            ..Default::default()
                        };
                        let out = PackedVertices::pack(&m, &[v]).unwrap().vertex(0);
                        if n == Vec3::ZERO {
                            assert_eq!(out.normal, Vec3::ZERO);
                            assert_eq!(out.tangent, Vec4::ZERO);
                        } else {
                            assert!(n.distance(out.normal) < 0.00008);
                            assert!(n.distance(out.tangent.truncate()) < 0.00015);
                            assert_eq!(sign, out.tangent.w);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rejects_bad_headers_lengths_and_nonfinite_values() {
        for v in [
            vec![],
            vec![4],
            vec![4, 0],
            vec![0; 6],
            vec![36, 0, 0, 0, 0],
            vec![4, f32::NAN.to_bits(), 0, 0, 0],
            vec![22, 0, 0, 0, 0, 0, f32::INFINITY.to_bits()],
        ] {
            assert!(PackedVertices::from_words(v).is_err());
        }
        let m = Material::default();
        assert!(PackedVertices::pack(&m, &[]).is_err());
        assert!(PackedVertices::pack(&m, &[Vertex::at(Vec3::NAN)]).is_err());
    }

    #[test]
    fn shared_exponent_preserves_bright_colours() {
        for c in [Vec3::ZERO, Vec3::new(0.25, 2., 7.5), Vec3::splat(65408.)] {
            assert_eq!(c, VertexColor::pack(c).unwrap().unpack());
        }
        for c in [Vec3::NEG_X, Vec3::NAN, Vec3::splat(65409.)] {
            assert!(VertexColor::pack(c).is_err());
        }
    }
}
