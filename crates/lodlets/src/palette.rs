//! Voxel finishes in first-use order within a part.
use crate::{Material, ModelConfig, ModelScene, Part, SourceModel, bake::Vote, textures::linear};
use anyhow::{Context, Result, ensure};
use glam::{DVec3, Vec3};
use serde::{Deserialize, Serialize};

const LIMIT: usize = 256;

/// A voxel uses its own colour and normal distribution with one of these finishes.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VoxelMaterial {
    pub roughness: f32,
    pub metallic: f32,
    pub reflectance: f32,
    /// Linear RGB. Channels can exceed one.
    pub glow: Vec3,
    pub clearcoat: f32,
    /// Fraction of diffuse light arriving from the back.
    pub diffuse_transmission: f32,
    /// Linear RGB multiplier for transmitted light.
    pub transmission_color: Vec3,
    pub clearcoat_roughness: f32,
    pub unlit: bool,
}

impl Default for VoxelMaterial {
    fn default() -> Self {
        Self::from_maps(&Material::default(), &[])
    }
}

impl VoxelMaterial {
    fn from_maps(m: &Material, means: &[Vec3]) -> Self {
        let mean = |id: Option<usize>| id.and_then(|i| means.get(i)).copied().unwrap_or(Vec3::ONE);
        let finish = mean(m.metallic_roughness_texture);
        Self {
            roughness: m.roughness * finish.y,
            metallic: m.metallic * finish.z,
            reflectance: m.reflectance,
            glow: m.emissive * mean(m.emissive_texture),
            clearcoat: m.clearcoat * mean(m.clearcoat_texture).x,
            clearcoat_roughness: m.clearcoat_roughness * mean(m.clearcoat_roughness_texture).y,
            diffuse_transmission: if m.unlit { 0. } else { m.diffuse_transmission },
            transmission_color: m.transmission_color,
            unlit: m.unlit,
        }
    }

    fn valid(self) -> bool {
        [
            self.roughness,
            self.metallic,
            self.reflectance,
            self.clearcoat,
            self.diffuse_transmission,
            self.transmission_color.x,
            self.transmission_color.y,
            self.transmission_color.z,
            self.clearcoat_roughness,
        ]
        .into_iter()
        .all(|v| (0. ..=1.).contains(&v))
            && self.glow.is_finite()
            && self.glow.min_element() >= 0.
    }
}

impl crate::Image {
    /// Average RGB of this map, decoding each sRGB channel before averaging.
    /// Returns an error for an empty image or a malformed pixel buffer.
    pub fn linear_mean(&self) -> Result<Vec3> {
        let (pixels, rest) = self.rgba.as_chunks::<4>();
        ensure!(
            rest.is_empty()
                && !pixels.is_empty()
                && pixels.len() as u64 == u64::from(self.width) * u64::from(self.height),
            "invalid material map dimensions"
        );
        let decode = |c: u8| {
            if self.srgb {
                linear(c)
            } else {
                f32::from(c) / 255.
            }
        };
        let sum = pixels.iter().fold(DVec3::ZERO, |sum, &[r, g, b, _]| {
            sum + Vec3::new(decode(r), decode(g), decode(b)).as_dvec3()
        });
        Ok((sum / pixels.len() as f64).as_vec3())
    }
}

impl Material {
    /// Texture indices whose averages contribute to a voxel finish.
    pub fn finish_maps(&self) -> impl Iterator<Item = usize> {
        [
            self.metallic_roughness_texture,
            self.emissive_texture,
            self.clearcoat_texture,
            self.clearcoat_roughness_texture,
        ]
        .into_iter()
        .flatten()
    }
}

impl SourceModel {
    /// Linear means of the maps used for voxel finishes, indexed by image.
    /// An image that doesn't affect a finish has a multiplier of one.
    pub fn finish_maps(&self) -> Result<Vec<Vec3>> {
        let mut means = vec![Vec3::ONE; self.images.len()];
        let mut seen = vec![false; means.len()];
        for m in &self.scene.materials {
            for id in m.finish_maps() {
                let image = self.images.get(id).context("missing material map")?;
                if std::mem::replace(&mut seen[id], true) {
                    continue;
                }
                means[id] = image.linear_mean()?;
            }
        }
        Ok(means)
    }
}

impl Part {
    /// Set the part's palette using per-image linear averages. An empty slice uses just
    /// the material factors, as when planning before the images are available.
    pub fn set_palette(&mut self, scene: &ModelScene, means: &[Vec3]) -> Result<()> {
        self.palette.clear();
        if !self.policy.lod.own.voxlets() {
            return Ok(());
        }
        let ids = self.contents(scene).materials;
        ensure!(
            ids.len() <= LIMIT,
            "{} needs {} voxel materials, the limit is 256",
            self.label(),
            ids.len()
        );
        self.palette.extend(
            ids.iter()
                .map(|&id| VoxelMaterial::from_maps(&scene.materials[id], means)),
        );
        // Keep the first entries in the same order as the materials in the bake.
        for (index, &id) in ids.iter().enumerate() {
            if self.palette.len() + 3 > LIMIT {
                break;
            }
            if scene.materials[id].emissive != Vec3::ZERO {
                let own = self.palette[index];
                self.palette
                    .extend([0.125, 0.375, 0.625].map(|scale| VoxelMaterial {
                        glow: own.glow * scale,
                        ..own
                    }));
            }
        }
        self.check_palette(scene)
    }

    /// The position in [`ModelScene::materials`] of the material behind each entry of
    /// [`Self::palette`]. An entry has `None` if the scene doesn't know its material, as for
    /// voxels that were stored without a scene.
    pub fn palette_materials(&self, scene: &ModelScene) -> Vec<Option<usize>> {
        let ids = self.contents(scene).materials;
        let mut own = ids.clone();
        // Glowing materials have three dimmer entries each, after those of all materials.
        for id in ids {
            if own.len() + 3 > self.palette.len() {
                break;
            }
            if scene.materials[id].emissive != Vec3::ZERO {
                own.extend([id; 3]);
            }
        }
        let mut own: Vec<_> = own.into_iter().map(Some).collect();
        own.resize(self.palette.len(), None);
        own
    }

    pub(crate) fn check_palette(&self, scene: &ModelScene) -> Result<()> {
        let len = self.palette.len();
        let fits = if self.policy.lod.own.voxlets() {
            (1..=LIMIT).contains(&len) && len >= self.contents(scene).materials.len()
        } else {
            len == 0
        };
        ensure!(
            fits && self.palette.iter().all(|m| m.valid()),
            "{} has an invalid voxel palette",
            self.label()
        );
        Ok(())
    }

    /// Coverage weights and optional dim glow variants in the order of `Part::contents`.
    /// Pass the material indices returned for this part.
    pub fn votes(&self, scene: &ModelScene, config: &ModelConfig, ids: &[usize]) -> Vec<Vote> {
        let mut next = ids.len();
        ids.iter()
            .map(|&id| {
                let m = &scene.materials[id];
                let priority = config
                    .material_rule(m.name.as_deref())
                    .map_or(1., |(_, rule)| rule.priority);
                let dim = if m.emissive != Vec3::ZERO && next + 3 <= self.palette.len() {
                    next += 3;
                    (next - 3) as u32
                } else {
                    0
                };
                Vote { priority, dim }
            })
            .collect()
    }
}
