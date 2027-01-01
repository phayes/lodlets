//! Matches parts to settings and divides a model into parts.
mod listing;

use crate::voxels::bake::Source;
use crate::{
    Material, ModelConfig, ModelScene, Policy, SourceModel, Use, VoxelMaterial, model::label,
};
use anyhow::{Result, ensure};
use glam::{BVec3, Vec3, Vec3A};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

/// Where a placement's part name came from, in order of priority.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PartOrigin {
    /// `bake_part` on the scene object.
    Object,
    /// `bake_part` on a primitive, the triangles in a mesh that share a material.
    Primitive,
    /// `bake_part` on the mesh.
    Mesh,
    /// `bake_part` on the material.
    Material,
    /// The object's name matches a rule in the settings.
    ObjectName,
    /// The mesh's name matches a rule in the settings.
    MeshName,
    /// The material's name matches a rule in the settings.
    MaterialName,
    /// Nothing matched, so the part uses the default settings.
    Default,
}

impl fmt::Display for PartOrigin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Object => "object property",
            Self::Primitive => "primitive property",
            Self::Mesh => "mesh property",
            Self::Material => "material property",
            Self::ObjectName => "object name",
            Self::MeshName => "mesh name",
            Self::MaterialName => "material name",
            Self::Default => "default settings",
        })
    }
}

/// A set of placements that share settings and change detail together.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Part {
    /// Surface finishes indexed by the high byte of a voxel's colour. Empty for triangles alone.
    pub palette: Vec<VoxelMaterial>,
    /// `None` for placements without a part name.
    pub part_name: Option<String>,
    pub policy: Policy,
    /// Positions in [`ModelScene::placements`], in increasing order.
    pub placements: Vec<usize>,
    /// Number of following parts this part replaces, or zero for ordinary parts.
    ///
    /// A merged copy repeats its pieces' placements as voxels. It takes over once all pieces use
    /// only voxels. A shared set can include both the merged copy and its pieces.
    pub merges: usize,
    /// Name in [`ModelConfig::shared_voxlets`] if this part is a shared set. Its voxels gradually replace
    /// the next `merges` parts, including any triangles.
    pub set: Option<String>,
}

/// Groups placements into parts. Each placement belongs to one ordinary part and may also appear
/// in a merged part for distant views.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelPlan {
    pub parts: Vec<Part>,
    /// Where each placement's part name came from, matching [`ModelScene::placements`].
    pub origins: Vec<PartOrigin>,
}

impl ModelPlan {
    /// Looks for `bake_part` on the node, primitive, mesh and material, in that order.
    /// If none has a part name, checks names for an exact match in node, mesh, material order.
    /// If no name matches exactly, the first matching glob in the recipe wins.
    ///
    /// Returns an error for invalid settings, an unknown explicit part name or missing voxel
    /// sizes when a part needs voxels. Invalid surface or material indices panic.
    pub fn new(scene: &ModelScene, config: &ModelConfig) -> Result<Self> {
        config.validate()?;

        // Group placements by part name. Placements without a rule form a group of their own.
        let mut groups = BTreeMap::<Option<String>, Vec<usize>>::new();
        let mut origins = Vec::with_capacity(scene.placements.len());
        let rules = config.rules();
        for (id, placement) in scene.placements.iter().enumerate() {
            let matched = rules.resolve(scene, id);
            if let Assignment::Missing { value, origin } = matched {
                anyhow::bail!(
                    "{} specifies bake_part {value:?} ({origin}), which isn't in the settings",
                    label("object", placement.node, placement.node_name.as_deref())
                );
            }
            groups
                .entry(matched.key().map(str::to_owned))
                .or_default()
                .push(id);
            origins.push(matched.origin());
        }

        // Group parts by shared set, starting with those that belong to none.
        let mut sets = BTreeMap::<Option<String>, Vec<Part>>::new();
        for (part_name, placements) in groups {
            let policy = config.policy(part_name.as_deref());
            let parts = sets.entry(policy.lod.shared.clone()).or_default();
            Self::divide_group(scene, config, (part_name, policy, placements), parts);
        }

        // Each set must directly precede the parts counted by `merges`.
        let mut parts = vec![];
        for (name, members) in sets {
            if let Some(name) = name {
                let single = members.iter().filter(|part| part.merges == 0);
                let mut placements: Vec<_> = single.flat_map(|p| &p.placements).copied().collect();
                placements.sort_unstable();
                parts.push(Part {
                    palette: vec![],
                    part_name: None,
                    policy: config.shared_voxlets[&name].policy(),
                    placements,
                    merges: members.len(),
                    set: Some(name),
                });
            }
            parts.extend(members);
        }

        if let Some(part) = parts.iter().find(|p| p.policy.lod.own.voxlets()) {
            ensure!(
                config.voxlets.finest.is_some(),
                "{} needs voxels. Set voxlets.finest and voxlets.levels",
                part.label()
            );
        }
        for part in &mut parts {
            part.set_palette(scene, &[])?;
        }
        Ok(Self { parts, origins })
    }

    /// Adds one rule's placements to `parts`. If they exceed the limit, split them into smaller
    /// groups of nearby placements.
    fn divide_group(
        scene: &ModelScene,
        config: &ModelConfig,
        (part_name, policy, placements): (Option<String>, Policy, Vec<usize>),
        parts: &mut Vec<Part>,
    ) {
        let part = |policy, placements, merges| Part {
            palette: vec![],
            part_name: part_name.clone(),
            policy,
            placements,
            merges,
            set: None,
        };
        let limit = policy.split.map(|limit| limit as usize);
        let Some(limit) = limit.filter(|&limit| placements.len() > limit) else {
            parts.push(part(policy, placements, 0));
            return;
        };
        let centers = placements.iter().map(|&id| {
            let p = &scene.placements[id];
            let (low, high) = scene.surfaces[p.surface].bounds;
            p.transform.transform_point3(0.5 * (low + high))
        });
        let pieces: Vec<Vec<_>> = divide(&centers.collect::<Vec<_>>(), limit)
            .into_iter()
            .map(|piece| piece.into_iter().map(|i| placements[i]).collect())
            .collect();

        // If the pieces have a merged copy, list it just before them.
        let merge = policy.merge && policy.lod.own == Use::Both;
        if merge && compact(scene, &placements, &policy, config) {
            let mut voxels = policy.clone();
            voxels.lod.own = Use::Voxlets;
            parts.push(part(voxels, placements, pieces.len()));
        }
        let pieces = pieces.into_iter();
        parts.extend(pieces.map(|piece| part(policy.clone(), piece, 0)));
    }

    /// Lists each part's name, its source, placement and triangle counts, and how it draws.
    /// Pass the scene used to make this plan. Mismatched indices can panic.
    pub fn describe(&self, scene: &ModelScene) -> String {
        let mut text = String::new();
        for (i, part) in self.parts.iter().enumerate() {
            let triangles: u64 = part
                .placements
                .iter()
                .map(|&id| u64::from(scene.surfaces[scene.placements[id].surface].triangles))
                .sum();
            let mut origins: Vec<_> = part.placements.iter().map(|&id| self.origins[id]).collect();
            origins.sort_unstable();
            origins.dedup();
            let origins: Vec<_> = origins.iter().map(ToString::to_string).collect();
            let merges = match part.merges {
                0 => String::new(),
                count => format!(", merges the next {count} parts"),
            };
            text += &format!(
                "{i:3}  {}  from {}  {} placements  {triangles} triangles  {}{merges}\n",
                part.label(),
                origins.join(" and "),
                part.placements.len(),
                part.policy.lod,
            );
        }
        text
    }

    /// Lists texture details averaged by the palette and properties lost at distance.
    /// Pass the scene used to make this plan. Mismatched indices can panic.
    pub fn warnings(&self, scene: &ModelScene) -> Vec<String> {
        let mut found = BTreeSet::new();
        for part in self.parts.iter().filter(|p| p.policy.lod.own.voxlets()) {
            for id in part.contents(scene).materials {
                let material = &scene.materials[id];
                let name = label("material", id, material.name.as_deref());
                for detail in approximations(material, part.policy.far_mesh) {
                    found.insert(format!("{} uses {name}, {detail}", part.label()));
                }
            }
        }
        found.into_iter().collect()
    }
}

/// Whether one voxel grid suits the whole group. Widely separated pieces may need different
/// levels of detail. Returns false without voxel sizes.
fn compact(
    scene: &ModelScene,
    placements: &[usize],
    policy: &Policy,
    config: &ModelConfig,
) -> bool {
    // Maximum span in finest voxels when `switch_scale` is 1.
    const LONGEST: f32 = 1024.;
    let Some(edge) = config.voxlets.finest else {
        return false;
    };

    // Transform all eight corners of each placement's bounds to account for rotation.
    let (mut low, mut high) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    for &id in placements {
        let placement = &scene.placements[id];
        let (from, to) = scene.surfaces[placement.surface].bounds;
        for corner in 0..8 {
            let upper = BVec3::new(corner & 1 != 0, corner & 2 != 0, corner & 4 != 0);
            let point = Vec3::select(upper, to, from);
            let point = placement.transform.transform_point3(point);
            (low, high) = (low.min(point), high.max(point));
        }
    }

    (high - low).max_element() * policy.switch_scale <= LONGEST * edge
        && crate::voxels::Grid::covering(low, high, edge).is_ok()
}

fn approximations(material: &Material, far: bool) -> Vec<&'static str> {
    let mut changes = vec![];
    if material.metallic_roughness_texture.is_some() {
        changes.push("whose metal and roughness map is averaged in voxels");
    }
    if material.emissive_texture.is_some() {
        changes.push("whose glow map is averaged in voxels");
    }
    if material.clearcoat_texture.is_some() || material.clearcoat_roughness_texture.is_some() {
        changes.push("whose clearcoat maps are averaged in voxels");
    }
    if far && material.diffuse_transmission > 0. && material.transmission_color != Vec3::ONE {
        changes.push("whose transmission tint is reduced to luminance on far meshes");
    }
    if far && material.clearcoat > 0. {
        changes.push("whose clearcoat is lost on far meshes");
    }
    if far && material.unlit {
        changes.push("which is unlit but receives light on far meshes");
    }
    if far && material.emissive != Vec3::ZERO {
        changes.push("whose glow is lost on far meshes");
    }
    changes
}

impl Part {
    pub(crate) fn label(&self) -> String {
        match (&self.set, &self.part_name) {
            (Some(set), _) => format!("shared voxels {set:?}"),
            (None, Some(part_name)) => format!("part {part_name:?}"),
            (None, None) => "part without a rule".into(),
        }
    }

    /// Copies this part for voxel baking, preserving placement order. Pass the original
    /// model and settings. Invalid indices can panic and material conversion can fail.
    pub fn source(&self, model: &SourceModel, config: &ModelConfig) -> Result<Source> {
        let contents = self.contents(&model.scene);
        let limit = config.voxlets.max_texture;
        let votes = self.votes(&model.scene, config, &contents.materials);
        let materials = contents.materials.iter().zip(votes);
        let meshes = contents.surfaces.iter();
        Ok(Source {
            materials: materials
                .map(|(&id, vote)| {
                    let mut m = model.bake_material(id, limit)?;
                    m.vote = vote;
                    Ok(m)
                })
                .collect::<Result<_>>()?,
            meshes: meshes
                .map(|&(id, material)| crate::voxels::bake::Mesh {
                    vertices: model.meshes[id].vertices.clone(),
                    colors: model.meshes[id].colors.clone(),
                    faces: model.meshes[id].faces.clone(),
                    material,
                })
                .collect(),
            placements: contents.placements,
        })
    }

    /// Numbers surfaces and materials in order of first use by this part.
    pub fn contents(&self, scene: &ModelScene) -> Contents {
        let mut contents = Contents::default();
        let mut surfaces = BTreeMap::new();
        let mut materials = BTreeMap::new();
        for &id in &self.placements {
            let placement = &scene.placements[id];
            let mesh = *surfaces.entry(placement.surface).or_insert_with(|| {
                let from = scene.surfaces[placement.surface].material;
                let material = *materials.entry(from).or_insert_with(|| {
                    contents.materials.push(from);
                    contents.materials.len() - 1
                });
                contents.surfaces.push((placement.surface, material));
                contents.surfaces.len() - 1
            });
            contents.placements.push(crate::voxels::bake::Placement {
                mesh,
                transform: placement.transform,
                color: placement.color,
            });
        }
        contents
    }
}

/// The share of a scene that one part uses.
#[derive(Default)]
pub struct Contents {
    /// Positions in [`ModelScene::materials`].
    pub materials: Vec<usize>,
    /// Each pair gives the scene surface index and the part's local material index.
    pub surfaces: Vec<(usize, usize)>,
    /// Placements with mesh indices into this part's `surfaces`.
    pub placements: Vec<crate::voxels::bake::Placement>,
}

/// The recipe rule for one placement. Explicit properties are authoritative, so a
/// missing rule for one is reported even if a mesh or material name would match.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Assignment<'a> {
    Defaults,
    Missing {
        value: &'a str,
        origin: PartOrigin,
    },
    Rule {
        key: &'a str,
        value: &'a str,
        origin: PartOrigin,
    },
}

impl<'a> Assignment<'a> {
    /// The recipe key, which can differ from the name in the model.
    pub fn key(self) -> Option<&'a str> {
        match self {
            Self::Rule { key, .. } => Some(key),
            _ => None,
        }
    }

    /// Which property or name was used, or [`PartOrigin::Default`] when no rule matches.
    pub fn origin(self) -> PartOrigin {
        match self {
            Self::Rule { origin, .. } | Self::Missing { origin, .. } => origin,
            Self::Defaults => PartOrigin::Default,
        }
    }
}

/// Compile the patterns once for a whole model, including when a recipe is
/// incomplete and an editor needs to explain why planning failed.
pub struct PartRules<'a> {
    config: &'a ModelConfig,
    globs: Vec<(&'a str, glob::Pattern)>,
}

impl ModelConfig {
    /// Prepares the same part name lookup used by [`ModelPlan::new`].
    pub fn rules(&self) -> PartRules<'_> {
        let globs = self
            .parts
            .keys()
            .filter(|k| k.contains(['*', '?', '[']))
            // An unmatched bracket in an existing asset name is still a valid literal.
            .filter_map(|k| Some((k.as_str(), glob::Pattern::new(k).ok()?)))
            .collect();
        PartRules {
            config: self,
            globs,
        }
    }
}

impl<'a> PartRules<'a> {
    /// Returns the winning key for a single name or property.
    pub fn matching(&self, value: &str) -> Option<&'a str> {
        self.config
            .parts
            .get_key_value(value)
            .map(|(k, _)| k.as_str())
            .or_else(|| {
                self.globs
                    .iter()
                    .find(|(_, glob)| glob.matches(value))
                    .map(|&(k, _)| k)
            })
    }

    /// Resolves a placement by index. Names compete first by exact match in
    /// object, mesh, material order, then by pattern in recipe order.
    pub fn resolve<'s>(&'s self, scene: &'s ModelScene, id: usize) -> Assignment<'s> {
        let p = &scene.placements[id];
        let mesh = &scene.surfaces[p.surface];
        let mat = &scene.materials[mesh.material];
        for (property, origin) in [
            (&p.node_part, PartOrigin::Object),
            (&mesh.part_name, PartOrigin::Primitive),
            (&mesh.mesh_part, PartOrigin::Mesh),
            (&mat.part_name, PartOrigin::Material),
        ] {
            if let Some(value) = property {
                return match self.matching(value) {
                    Some(key) => Assignment::Rule { key, value, origin },
                    None => Assignment::Missing { value, origin },
                };
            }
        }
        let fields = [
            (&p.node_name, PartOrigin::ObjectName),
            (&mesh.name, PartOrigin::MeshName),
            (&mat.name, PartOrigin::MaterialName),
        ];
        let names = fields
            .into_iter()
            .filter_map(|(s, origin)| Some((s.as_deref()?, origin)));
        for (value, origin) in names.clone() {
            if self.config.parts.contains_key(value) {
                return Assignment::Rule {
                    key: value,
                    value,
                    origin,
                };
            }
        }
        for (key, pattern) in &self.globs {
            if let Some((value, origin)) = names.clone().find(|(v, _)| pattern.matches(v)) {
                return Assignment::Rule { key, value, origin };
            }
        }
        Assignment::Defaults
    }
}

/// Groups nearby points into sets of at most `limit` points. Each set contains sorted
/// indices into `points`. The same input always gives the same groups. Empty input
/// gives one empty group. Panics if `limit` is zero.
pub fn divide(points: &[Vec3], limit: usize) -> Vec<Vec<usize>> {
    assert!(limit > 0, "a set must hold at least one point");
    let mut done = vec![];
    let mut waiting = vec![(0..points.len()).collect::<Vec<_>>()];
    while let Some(mut set) = waiting.pop() {
        if set.len() <= limit {
            set.sort_unstable();
            done.push(set);
            continue;
        }
        // Split along the longest axis so the left half fills whole groups.
        let (low, high) = set
            .iter()
            .fold((Vec3A::INFINITY, Vec3A::NEG_INFINITY), |(l, h), &i| {
                (l.min(points[i].into()), h.max(points[i].into()))
            });
        let axis = (high - low).max_position();
        set.sort_unstable_by(|&a, &b| points[a][axis].total_cmp(&points[b][axis]).then(a.cmp(&b)));
        let left = set.len().div_ceil(limit).div_ceil(2) * limit;
        let right = set.split_off(left.min(set.len() - 1));
        waiting.extend([right, set]);
    }
    done
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warnings_cover_only_approximated_materials() {
        let mut m = Material {
            roughness: 0.4,
            metallic: 1.,
            emissive: Vec3::Z,
            ..Default::default()
        };
        assert!(approximations(&m, false).is_empty());
        assert_eq!(
            approximations(&m, true),
            ["whose glow is lost on far meshes"]
        );
        m.metallic_roughness_texture = Some(0);
        m.emissive_texture = Some(1);
        assert_eq!(
            approximations(&m, false),
            [
                "whose metal and roughness map is averaged in voxels",
                "whose glow map is averaged in voxels"
            ]
        );
    }

    #[test]
    fn division_keeps_neighbours_together() {
        // Two clumps far apart, listed alternately.
        let points: Vec<_> = (0..20)
            .map(|i| Vec3::new((i % 2) as f32 * 100., i as f32 * 0.1, 0.))
            .collect();
        let sets = divide(&points, 10);
        assert_eq!(sets.len(), 2);
        assert_eq!(sets[0], (0..20).step_by(2).collect::<Vec<_>>());
        assert_eq!(sets[1], (1..20).step_by(2).collect::<Vec<_>>());
    }

    #[test]
    fn division_uses_few_sets_and_loses_nothing() {
        // Even points at identical positions must get separate entries.
        let points: Vec<_> = (0..2499)
            .map(|i| Vec3::new((i * 37 % 101) as f32, (i % 7) as f32, (i * 11 % 53) as f32))
            .collect();
        let sets = divide(&points, 256);
        assert_eq!(sets.len(), 10);
        assert!(sets.iter().all(|s| s.len() <= 256));
        let mut all = sets.concat();
        all.sort_unstable();
        assert_eq!(all, (0..2499).collect::<Vec<_>>());
        assert_eq!(divide(&[Vec3::ONE; 5], 2).len(), 3);
        assert_eq!(divide(&[Vec3::ONE; 2], 1), [vec![0], vec![1]]);
    }
}
