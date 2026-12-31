//! Bake settings shared by model files and geometry already on the GPU.
mod preset;
pub use preset::PartPreset;

use crate::voxels::{Density, MAX_LEVELS, bake::KeepFilled};
use anyhow::Context;
use anyhow::{Result, ensure};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
#[cfg(feature = "import")]
use std::{
    fs,
    path::{Path, PathBuf},
};

/// Whether a part uses its own triangles, voxels or both before any shared set takes over.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Use {
    /// Triangles at every distance, until the part is too small to see.
    #[default]
    Meshlets,
    /// Voxels at every distance.
    Voxlets,
    /// Triangles near the camera and voxels further away.
    Both,
}

impl Use {
    /// Whether to bake meshlets for this part.
    pub fn meshlets(self) -> bool {
        self != Self::Voxlets
    }
    /// Whether to bake voxels for this part.
    pub fn voxlets(self) -> bool {
        self != Self::Meshlets
    }
}

/// How to draw a part as the camera moves away.
///
/// Start the YAML list with `meshlets` (triangles), `voxlets` (voxels) or both in that order. You
/// can finish with one name from [`ModelConfig::shared_voxlets`]. For example, `[meshlets, voxlets, tree]`
/// draws leaves as triangles, then as leaf voxels, then as part of the whole tree.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "Vec<String>", into = "Vec<String>")]
pub struct Lod {
    /// What the part draws on its own. Defaults to triangles only.
    pub own: Use,
    /// Optional name of the voxel set that replaces this part in the distance.
    pub shared: Option<String>,
}

const MESHLETS: &str = "meshlets";
const VOXLETS: &str = "voxlets";

impl From<Use> for Lod {
    fn from(own: Use) -> Self {
        Self { own, shared: None }
    }
}

impl TryFrom<Vec<String>> for Lod {
    type Error = String;

    fn try_from(list: Vec<String>) -> Result<Self, String> {
        // Read the part's own choices first. Only a shared set name may follow.
        let names: Vec<_> = list.iter().map(String::as_str).collect();
        let (own, rest) = match names[..] {
            [MESHLETS, VOXLETS, ref rest @ ..] => (Use::Both, rest),
            [MESHLETS, ref rest @ ..] => (Use::Meshlets, rest),
            [VOXLETS, ref rest @ ..] => (Use::Voxlets, rest),
            _ => {
                return Err(format!(
                    "lod must start with meshlets or voxlets: {names:?}"
                ));
            }
        };
        match *rest {
            [] => Ok(own.into()),
            [name] if ![MESHLETS, VOXLETS].contains(&name) => Ok(Self {
                own,
                shared: Some(name.into()),
            }),
            _ => Err(format!(
                "lod must be meshlets, voxlets or both in that order, and then at most one \
                 shared set: {names:?}"
            )),
        }
    }
}

impl From<Lod> for Vec<String> {
    fn from(lod: Lod) -> Self {
        let own = [(lod.own.meshlets(), MESHLETS), (lod.own.voxlets(), VOXLETS)];
        let own = own.into_iter().filter(|(used, _)| *used);
        own.map(|(_, name)| name.into()).chain(lod.shared).collect()
    }
}

impl std::fmt::Display for Lod {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&Vec::from(self.clone()).join(", then "))
    }
}

/// Voxels that gradually replace several parts together as the camera moves away.
///
/// For example, end [`Policy::lod`] with `tree` for both wood and leaves to include every
/// placement with either rule in the `tree` set.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SharedVoxels {
    /// Smallest voxel width in model units. Choose a value from [`VoxletSettings::widths`]. The set
    /// uses this width and all larger ones. Larger widths move the switch farther away.
    ///
    /// If a rule switches from triangles to its own voxels first, the shared width must be at least
    /// twice the rule's finest width. Divide each width by its own `switch_scale` before comparing them.
    /// This lets the first switch finish before the next begins.
    pub finest: f32,
    /// How soon the shared set takes over. Must be positive. Defaults to 1. See
    /// [`Policy::switch_scale`].
    #[serde(default = "one")]
    pub switch_scale: f32,
    /// How to estimate how much of each voxel is covered. Defaults to uniform. See [`Policy::density`].
    #[serde(default = "uniform")]
    pub density: Density,
    /// Makes shared voxels opaque by default. Set to `false` if thin branches
    /// disappear. See [`Policy::opaque`] for the trade-offs.
    #[serde(default = "yes")]
    pub opaque: bool,
    /// Sets which opaque voxels the baker always keeps in this shared set.
    /// Shared sets do not inherit this setting from parts or `defaults`. See [`Policy::keep_filled`].
    #[serde(default)]
    pub keep_filled: KeepFilled,
    /// Save memory at the cost of some precision. Defaults to false. See [`Policy::compact`].
    #[serde(default)]
    pub compact: bool,
    /// Include the whole set in the group's distant mesh by default. This overrides each rule's
    /// [`Policy::far_mesh`].
    #[serde(default = "yes")]
    pub far_mesh: bool,
}

fn one() -> f32 {
    1.
}

fn yes() -> bool {
    true
}

fn uniform() -> Density {
    Density::Uniform
}

impl SharedVoxels {
    /// Creates a set with the given minimum voxel width and all other settings at their defaults.
    pub fn new(finest: f32) -> Self {
        Self {
            finest,
            switch_scale: 1.,
            density: Density::Uniform,
            opaque: true,
            keep_filled: KeepFilled::default(),
            compact: false,
            far_mesh: true,
        }
    }

    /// Builds the voxel-only drawing policy for the shared set.
    pub(crate) fn policy(&self) -> Policy {
        Policy {
            lod: Use::Voxlets.into(),
            switch_scale: self.switch_scale,
            density: self.density,
            opaque: self.opaque,
            keep_filled: self.keep_filled,
            compact: self.compact,
            far_mesh: self.far_mesh,
            ..ModelConfig::default().policy(None)
        }
    }
}

/// Voxel sizes and sampling, shared by the whole model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VoxletSettings {
    /// Smallest voxel width in model units. Set this and levels together for voxel parts.
    /// Smaller voxels let triangles turn into voxels closer to the camera. With 5 cm voxels,
    /// max quality and the default [`Policy::switch_scale`], the change is halfway at about 65 m
    /// in a 1080-pixel-high image with a 45° view. Adding a finer size can speed up drawing
    /// at middle distances. It takes about four times the space of the previous finest size.
    pub finest: Option<f32>,
    /// Number of widths to bake, from 1 to 32. Each width is twice the previous one.
    pub levels: Option<usize>,
    /// Samples along each side of a voxel face, from 1 to 32. Doubling this number
    /// quadruples the number of samples per voxel.
    pub samples_per_axis: u32,
    /// Changes the random sample positions. The same seed gives the same bake.
    pub seed: u32,
    /// Maximum texture width and height in pixels. Must be positive. Larger textures are
    /// halved until they fit, which saves memory but can blur fine cutouts.
    pub max_texture: u32,
}

pub(crate) fn voxel_widths(finest: Option<f32>, levels: Option<usize>) -> Result<Vec<f32>> {
    let finest = finest.context("set finest and levels together")?;
    let levels = levels.context("set finest and levels together")?;
    ensure!(
        (1..=MAX_LEVELS).contains(&levels),
        "levels must be 1 to {MAX_LEVELS}"
    );
    let widths: Vec<_> = (0..levels).map(|i| finest * (1u32 << i) as f32).collect();
    ensure!(
        finest > 0. && widths[levels - 1].is_finite(),
        "finest must be positive and give finite widths at all levels"
    );
    Ok(widths)
}

impl VoxletSettings {
    /// Lists widths in model units, or an empty list for absent or invalid settings.
    pub fn widths(&self) -> Vec<f32> {
        voxel_widths(self.finest, self.levels).unwrap_or_default()
    }
}

impl Default for VoxletSettings {
    fn default() -> Self {
        Self {
            finest: None,
            levels: None,
            samples_per_axis: 8,
            seed: 1,
            max_texture: 2048,
        }
    }
}

/// Limits on meshlets, the small groups of triangles drawn or skipped together.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MeshletSettings {
    /// Maximum vertices per meshlet, from 3 to 256.
    pub max_vertices: u32,
    /// Maximum triangles per meshlet, from 1 to 256.
    pub max_triangles: u32,
    /// Number of meshlets to simplify together, from 2 to 64. Larger groups can remove
    /// more triangles but change detail in bigger steps.
    pub group_size: u32,
}

impl Default for MeshletSettings {
    fn default() -> Self {
        Self {
            max_vertices: 128,
            max_triangles: 128,
            group_size: 16,
        }
    }
}

/// Settings for one rule. Explicit settings override its [`PartPreset`].
/// Remaining fields use [`ModelConfig::defaults`] and then the values on [`Policy`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PartPolicy {
    /// A starting point for this rule. Choosing a preset replaces any preset on
    /// the defaults, while still inheriting their other settings.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preset: Option<PartPreset>,
    pub lod: Option<Lod>,
    pub switch_scale: Option<f32>,
    pub keep_area: Option<f32>,
    pub grow_to: Option<f32>,
    pub fade_scale: Option<f32>,
    pub split: Option<u32>,
    pub merge: Option<bool>,
    pub density: Option<Density>,
    pub opaque: Option<bool>,
    pub keep_filled: Option<KeepFilled>,
    pub compact: Option<bool>,
    pub normal_weight: Option<f32>,
    pub uv_weight: Option<f32>,
    pub color_weight: Option<f32>,
    pub far_mesh: Option<bool>,
}

/// Complete settings for a part, with every default filled in.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    /// How to draw the part as distance increases. Defaults to triangles only.
    pub lod: Lod,
    /// For [`Use::Both`], scales the voxel width in pixels at which the part's own voxels draw
    /// half the samples. Use 2 to switch at about half the usual distance. Must be positive.
    /// Defaults to 1.
    pub switch_scale: f32,
    /// Minimum fraction of surface area to keep when simplifying triangles, from 0 to 1. Try 0.8
    /// if leaves look sparse before they switch to voxels. Defaults to 0 (no limit).
    pub keep_area: f32,
    /// Enlarges the leaves or needles that remain as triangles simplify, to make up for those
    /// that are gone. This is the share of surface area to aim for, from 0 to 1. Try 0.9 for a
    /// tree that takes many triangles or looks bare at a middle distance. Defaults to 0, which
    /// turns it off. Use a value above [`Self::keep_area`], because simpler triangles that keep
    /// less than that are never drawn.
    ///
    /// Use it only for parts made entirely of small separate pieces. Trunks and branches need a
    /// rule of their own without it, or they can swell too.
    pub grow_to: f32,
    /// Scales the width in pixels at which each placement fades out. Only applies to parts that
    /// stay triangles. Use 2 to fade sooner or 0 to disable fading. Must be nonnegative. Defaults
    /// to 1.
    ///
    /// Width is the side of a square with the same area on screen. A thin twig can fade while it
    /// still looks long.
    pub fade_scale: f32,
    /// Maximum placements per part, at least 1. Larger groups split by position so
    /// nearby placements change detail together. Defaults to `None` (no splitting).
    pub split: Option<u32>,
    /// For split groups using [`Use::Both`], also bake one set of voxels for the whole group.
    /// This speeds up distant views but roughly doubles voxel storage. Defaults to `true`.
    ///
    /// The group must fit in one grid and span at most `1024 / switch_scale` of the finest voxels
    /// along each axis (see [`Self::switch_scale`]). Disable merging if you split the group because
    /// your GPU can't bake it all at once.
    pub merge: bool,
    /// How much of a voxel looks solid. The default, uniform, uses one value for all
    /// views. Use directional for flat sheets that look thin edge-on.
    pub density: Density,
    /// Makes voxels opaque by default to save memory, speed up drawing and reduce flicker.
    /// Distant models may look coarser because the baker randomly drops some voxels, especially
    /// on thin surfaces. It always keeps voxels protected by [`Self::keep_filled`].
    /// Set this to `false` if details smaller than a voxel disappear.
    pub opaque: bool,
    /// Protects opaque voxels from random removal to reduce gaps in solid objects.
    /// When [`Self::opaque`] is `false`, the baker keeps all voxels and ignores this setting.
    ///
    /// A share tells the baker how much of a voxel must look covered from one side to guarantee
    /// it stays. Shares range from 0 to 1, inclusive. Lower shares keep more voxels but can make
    /// leaves look too dense.
    ///
    /// In YAML, use `off` to let the baker drop any voxel at random, one number such as `0.5`
    /// for both shares, or both named shares. The default is `{ one_sided: 0.5, two_sided: 0.9 }`.
    /// One-sided surfaces are visible only from the front, like most rocks and trunks.
    /// Two-sided surfaces are visible from both sides, like most leaves.
    pub keep_filled: KeepFilled,
    /// Whether to save the voxels in a smaller format. They then usually need half to two
    /// thirds of the memory, but their shading and density are rounded a little. Models that
    /// go straight from the GPU to the screen ignore this. Defaults to false.
    pub compact: bool,
    /// Weight for preserving shading as triangles simplify. Must be nonnegative. Defaults to 0.5.
    pub normal_weight: f32,
    /// Weight for preserving texture coordinates. Must be nonnegative. Defaults to 1.
    pub uv_weight: f32,
    /// Higher values give vertex colours more influence when reducing the triangle count.
    /// Must be finite and non-negative. Defaults to 0.5. Ignored without vertex colours.
    pub color_weight: f32,
    /// Include this part's voxels in the group's distant mesh by default. For parts that switch to
    /// shared voxels, only [`SharedVoxels::far_mesh`] applies.
    pub far_mesh: bool,
}

/// Per-material settings, independent of the part containing the material.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MaterialSettings {
    /// Positive multiplier for coverage when selecting a voxel's finish.
    pub priority: f32,
    /// Maximum size of a triangle texture along its longest side.
    pub max_texture: u32,
    /// Compress triangle textures into BC7 and BC5 blocks when baking for desktop.
    pub compress: bool,
}

impl Default for MaterialSettings {
    fn default() -> Self {
        Self {
            priority: 1.,
            max_texture: 16384,
            compress: true,
        }
    }
}

/// Every setting for baking a model. Load one from YAML with [`ModelConfig::for_model`],
/// or fill it in directly for geometry already on the GPU.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModelConfig {
    pub voxlets: VoxletSettings,
    pub meshlets: MeshletSettings,
    /// Named sets of voxels for distant views. End each participating rule's [`Policy::lod`] with
    /// the set name. Names must be nonblank and cannot be `meshlets` or `voxlets`.
    pub shared_voxlets: BTreeMap<String, SharedVoxels>,
    /// Used where a rule has no value of its own, and for parts with no rule.
    pub defaults: PartPolicy,
    /// Case-sensitive names and globs in recipe order. Exact matches always win.
    /// Among globs the first match wins. Use `shift_remove` to preserve precedence.
    pub parts: IndexMap<String, PartPolicy>,
    /// Exact material names win over globs. Among globs the first match wins.
    pub materials: IndexMap<String, MaterialSettings>,
    /// Names of materials that the app will replace with ones that need texture coordinates
    /// or tangents, such as a bark shader with its own textures. A mesh normally keeps them
    /// only if its material in the model needs them, because they take up memory. Names that
    /// match nothing are ignored.
    pub keep_uvs: BTreeSet<String>,
}

// IndexMap normally ignores order for equality. Moving a glob can change a bake.
impl PartialEq for ModelConfig {
    fn eq(&self, other: &Self) -> bool {
        let Self {
            voxlets,
            meshlets,
            shared_voxlets,
            defaults,
            parts,
            materials,
            keep_uvs,
        } = self;
        *voxlets == other.voxlets
            && *meshlets == other.meshlets
            && *shared_voxlets == other.shared_voxlets
            && *defaults == other.defaults
            && parts.as_slice() == other.parts.as_slice()
            && materials.as_slice() == other.materials.as_slice()
            && *keep_uvs == other.keep_uvs
    }
}

impl ModelConfig {
    /// Name of a folder's default recipe and suffix for a model's own recipe.
    pub const FILE_NAME: &str = "lodrecipe.yml";

    /// Parses YAML and rejects unknown settings, invalid values and blank rule names.
    #[cfg(feature = "import")]
    pub fn from_yaml(text: &str) -> Result<Self> {
        let config: Self = yaml_serde::from_str(text)?;
        config.validate()?;
        Ok(config)
    }

    /// For `pine.glb`, looks beside the model for `pine.lodrecipe.yml`, then `lodrecipe.yml`.
    /// Returns `None` if neither file is found.
    #[cfg(feature = "import")]
    pub fn find(model: &Path) -> Option<PathBuf> {
        [
            model.with_extension(Self::FILE_NAME),
            model.with_file_name(Self::FILE_NAME),
        ]
        .into_iter()
        .find(|path| path.is_file())
    }

    /// Returns the settings and their path, or the defaults and `None` if no file is found.
    /// Returns an error if the selected file is unreadable or invalid.
    #[cfg(feature = "import")]
    pub fn for_model(model: &Path) -> Result<(Self, Option<PathBuf>)> {
        let Some(path) = Self::find(model) else {
            return Ok((Self::default(), None));
        };
        let text =
            fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let config = Self::from_yaml(&text)
            .with_context(|| format!("invalid settings in {}", path.display()))?;
        Ok((config, Some(path)))
    }

    /// Finds the exact material name or the first matching pattern in recipe order.
    /// Unnamed materials match `*`.
    pub fn material_rule(&self, name: Option<&str>) -> Option<(&str, &MaterialSettings)> {
        let name = name.unwrap_or_default();
        self.materials
            .get_key_value(name)
            .or_else(|| {
                self.materials.iter().find(|(key, _)| {
                    key.contains(['*', '?', '['])
                        && glob::Pattern::new(key).is_ok_and(|g| g.matches(name))
                })
            })
            .map(|(k, v)| (k.as_str(), v))
    }

    /// Fills in missing settings for a rule. An exact key overrides any matching globs.
    /// Both `None` and names without a matching rule use the defaults.
    pub fn policy(&self, rule: Option<&str>) -> Policy {
        let mut own = rule
            .and_then(|name| {
                self.parts.get(name).or_else(|| {
                    let key = self.rules().matching(name)?;
                    self.parts.get(key)
                })
            })
            .cloned()
            .unwrap_or_default();
        // Use just one preset. For example, a rock in a model with foliage
        // defaults should not pick up the foliage split or switch.
        let mut base = self.defaults.clone();
        if let Some(preset) = own.preset {
            preset.fill(&mut own, base.lod.as_ref());
        } else if let Some(preset) = base.preset {
            preset.fill(&mut base, None);
        }
        Policy {
            lod: own.lod.or(base.lod).unwrap_or_default(),
            switch_scale: own.switch_scale.or(base.switch_scale).unwrap_or(1.),
            keep_area: own.keep_area.or(base.keep_area).unwrap_or(0.),
            grow_to: own.grow_to.or(base.grow_to).unwrap_or(0.),
            fade_scale: own.fade_scale.or(base.fade_scale).unwrap_or(1.),
            split: own.split.or(base.split),
            merge: own.merge.or(base.merge).unwrap_or(true),
            density: own.density.or(base.density).unwrap_or(Density::Uniform),
            opaque: own.opaque.or(base.opaque).unwrap_or(true),
            keep_filled: own.keep_filled.or(base.keep_filled).unwrap_or_default(),
            compact: own.compact.or(base.compact).unwrap_or(false),
            normal_weight: own.normal_weight.or(base.normal_weight).unwrap_or(0.5),
            uv_weight: own.uv_weight.or(base.uv_weight).unwrap_or(1.),
            color_weight: own.color_weight.or(base.color_weight).unwrap_or(0.5),
            far_mesh: own.far_mesh.or(base.far_mesh).unwrap_or(true),
        }
    }

    /// Rejects invalid settings and blank rule names. An empty list of voxel sizes is
    /// allowed until a model plan calls for voxels.
    pub fn validate(&self) -> Result<()> {
        let v = &self.voxlets;
        let widths = if v.finest.is_none() && v.levels.is_none() {
            Vec::new()
        } else {
            voxel_widths(v.finest, v.levels)
                .map_err(|e| anyhow::anyhow!("voxlets settings, {e}"))?
        };
        ensure!(
            (1..=32).contains(&v.samples_per_axis),
            "voxlets.samples_per_axis must be 1 to 32"
        );
        ensure!(v.max_texture > 0, "voxlets.max_texture must be positive");

        let m = &self.meshlets;
        ensure!(
            (3..=256).contains(&m.max_vertices),
            "meshlets.max_vertices must be 3 to 256"
        );
        ensure!(
            (1..=256).contains(&m.max_triangles),
            "meshlets.max_triangles must be 1 to 256"
        );
        ensure!(
            (2..=64).contains(&m.group_size),
            "meshlets.group_size must be 2 to 64"
        );

        self.defaults.validate("defaults")?;
        for (name, rule) in &self.materials {
            ensure!(!name.trim().is_empty(), "a material rule has an empty name");
            ensure!(
                (1..=16384).contains(&rule.max_texture),
                "materials.{name}.max_texture must be 1 to 16384"
            );
            ensure!(
                crate::voxels::bake::Vote::valid_priority(rule.priority),
                "materials.{name}.priority must be positive and in range for a coverage vote"
            );
        }
        for (name, policy) in &self.parts {
            ensure!(!name.trim().is_empty(), "a rule has an empty name");
            policy.validate(&format!("parts.{name}"))?;
        }

        for (name, set) in &self.shared_voxlets {
            let place = format!("shared_voxlets.{name}");
            ensure!(
                !name.trim().is_empty() && ![MESHLETS, VOXLETS].contains(&name.as_str()),
                "{place} needs a name other than meshlets and voxlets"
            );
            ensure!(
                widths.contains(&set.finest),
                "{place}.finest must be one of the widths from voxlets.finest and voxlets.levels"
            );
            set.policy().validate(&place)?;
        }
        self.validate_lod("defaults", &self.policy(None))?;
        for name in self.parts.keys() {
            self.validate_lod(&format!("parts.{name}"), &self.policy(Some(name)))?;
        }
        Ok(())
    }

    /// Rejects unknown sets and switches to shared voxels that start too soon.
    fn validate_lod(&self, place: &str, policy: &Policy) -> Result<()> {
        let Some(name) = &policy.lod.shared else {
            return Ok(());
        };
        let set = self.shared_voxlets.get(name);
        let set = set.with_context(|| {
            format!("{place}.lod ends in \"{name}\", which isn't listed under shared_voxlets")
        })?;

        // A factor of two keeps the two switches from overlapping.
        let own = self
            .voxlets
            .finest
            .context("set voxlets.finest and voxlets.levels")?
            / policy.switch_scale;
        ensure!(
            policy.lod.own != Use::Both || set.finest / set.switch_scale >= 2. * own,
            "{place}.lod changes to \"{name}\" too soon after voxlets. Divided by its switch_scale, \
             shared_voxlets.{name}.finest must be at least twice the part's finest voxel size"
        );
        Ok(())
    }

    /// Lists voxel widths from smallest to largest, starting at the set's `finest` width. Returns
    /// all widths for a missing or unknown set.
    pub fn widths(&self, set: Option<&str>) -> Vec<f32> {
        let mut edges = self.voxlets.widths();
        let finest = set.and_then(|name| self.shared_voxlets.get(name));
        let first = finest.map_or(0, |set| edges.partition_point(|&edge| edge < set.finest));
        edges.drain(..first);
        edges
    }
}

impl Policy {
    /// Returns an error if any value is out of range.
    pub fn validate(&self, place: &str) -> Result<()> {
        PartPolicy {
            preset: None,
            lod: Some(self.lod.clone()),
            switch_scale: Some(self.switch_scale),
            keep_area: Some(self.keep_area),
            grow_to: Some(self.grow_to),
            fade_scale: Some(self.fade_scale),
            split: self.split,
            merge: Some(self.merge),
            density: Some(self.density),
            opaque: Some(self.opaque),
            keep_filled: Some(self.keep_filled),
            compact: Some(self.compact),
            normal_weight: Some(self.normal_weight),
            uv_weight: Some(self.uv_weight),
            color_weight: Some(self.color_weight),
            far_mesh: Some(self.far_mesh),
        }
        .validate(place)
    }
}

impl PartPolicy {
    fn validate(&self, place: &str) -> Result<()> {
        ensure!(
            self.switch_scale.is_none_or(|x| x.is_finite() && x > 0.),
            "{place}.switch_scale must be more than zero"
        );
        for (name, value) in [("keep_area", self.keep_area), ("grow_to", self.grow_to)] {
            ensure!(
                value.is_none_or(|x| (0. ..=1.).contains(&x)),
                "{place}.{name} must be 0 to 1"
            );
        }
        ensure!(
            self.keep_filled.is_none_or(KeepFilled::is_valid),
            "{place}.keep_filled must be off or 0 to 1"
        );
        ensure!(self.split != Some(0), "{place}.split must be at least 1");
        for (name, value) in [
            ("fade_scale", self.fade_scale),
            ("normal_weight", self.normal_weight),
            ("uv_weight", self.uv_weight),
            ("color_weight", self.color_weight),
        ] {
            ensure!(
                value.is_none_or(|x| x.is_finite() && x >= 0.),
                "{place}.{name} must be zero or more"
            );
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "import"))]
mod tests {
    use super::*;

    const PINE: &str = "
voxlets:
  finest: 0.05
  levels: 3
meshlets: { group_size: 8 }
shared_voxlets:
  tree: { finest: 0.10, switch_scale: 0.8 }
defaults: { lod: [meshlets, tree], uv_weight: 2, grow_to: 0.5 }
parts:
  Wood: {}
  Foliage: { lod: [meshlets, voxlets, tree], split: 256, switch_scale: 1.5, uv_weight: 0, grow_to: 0.9 }
  Moss: { lod: [voxlets], density: directional, opaque: false, compact: true, far_mesh: false }
  Petals: { lod: [meshlets], color_weight: 4 }
";

    fn lod(own: Use, shared: Option<&str>) -> Lod {
        let shared = shared.map(str::to_owned);
        Lod { own, shared }
    }

    #[test]
    fn tags_override_defaults() {
        let config = ModelConfig::from_yaml(PINE).unwrap();
        assert_eq!(config.voxlets.widths(), [0.05, 0.1, 0.2]);
        assert_eq!(config.voxlets.samples_per_axis, 8);
        assert_eq!(config.meshlets.group_size, 8);
        assert_eq!(config.meshlets.max_triangles, 128);

        let foliage = config.policy(Some("Foliage"));
        assert_eq!(foliage.lod, lod(Use::Both, Some("tree")));
        assert_eq!(foliage.switch_scale, 1.5);
        assert_eq!((foliage.keep_area, foliage.uv_weight), (0., 0.));
        assert_eq!((foliage.split, foliage.grow_to), (Some(256), 0.9));

        let wood = config.policy(Some("Wood"));
        assert_eq!(wood.lod, lod(Use::Meshlets, Some("tree")));
        assert_eq!(
            (wood.keep_area, wood.grow_to, wood.uv_weight),
            (0., 0.5, 2.)
        );
        assert_eq!(wood, config.policy(None));
        let petals = config.policy(Some("Petals"));
        assert_eq!((petals.color_weight, wood.color_weight), (4., 0.5));
        assert_eq!(petals.lod, Use::Meshlets.into());
        assert_eq!(ModelConfig::default().policy(None).lod, petals.lod);

        let moss = config.policy(Some("Moss"));
        assert_eq!(moss.lod, Use::Voxlets.into());
        assert_eq!((moss.density, moss.far_mesh), (Density::Directional, false));
        assert_eq!((moss.compact, wood.compact), (true, false));
        assert_eq!((moss.opaque, wood.opaque), (false, true));
        assert_eq!(moss.switch_scale, 1.);

        let tree = config.shared_voxlets["tree"];
        assert_eq!(
            (tree.switch_scale, tree.opaque, tree.far_mesh),
            (0.8, true, true)
        );
        assert_eq!(config.widths(Some("tree")), [0.1, 0.2]);
        assert_eq!(config.widths(None), [0.05, 0.1, 0.2]);
    }

    #[test]
    fn shared_voxels_must_follow_a_parts_own_voxels() {
        let config = |finest: f32, switches: [f32; 2], own: &str| {
            let [part, shared] = switches;
            ModelConfig::from_yaml(&format!(
                "voxlets: {{ finest: 0.1, levels: 3 }}
shared_voxlets: {{ tree: {{ finest: {finest}, switch_scale: {shared} }} }}
parts: {{ Leaf: {{ lod: [{own}, tree], switch_scale: {part} }} }}"
            ))
        };
        let both = "meshlets, voxlets";
        config(0.2, [1.; 2], both).unwrap();
        config(0.2, [1.5, 1.4], both).unwrap();
        config(0.4, [1., 2.], both).unwrap();
        for (finest, switches) in [(0.1, [1.; 2]), (0.2, [1., 1.5]), (0.2, [0.5, 1.])] {
            let error = config(finest, switches, both).unwrap_err().to_string();
            assert!(error.contains("parts.Leaf.lod"), "{finest}: {error}");
            // With no earlier switch to finish, the set can use any configured width.
            config(finest, switches, "meshlets").unwrap();
            config(finest, switches, "voxlets").unwrap();
        }
    }

    #[test]
    fn filled_voxels_can_be_kept_in_three_ways() {
        let config = ModelConfig::from_yaml(
            "
voxlets: { finest: 1, levels: 1 }
shared_voxlets:
  tree: { finest: 1, keep_filled: off }
  bush: { finest: 1 }
defaults: { keep_filled: 0.5 }
parts:
  Wood: {}
  Leaf: { keep_filled: { one_sided: 0.25, two_sided: 1 } }
  Moss: { keep_filled: off }
",
        )
        .unwrap();
        let shares = |one_sided, two_sided| KeepFilled::Shares {
            one_sided,
            two_sided,
        };
        let rule = |name| config.policy(Some(name)).keep_filled;
        assert_eq!(rule("Wood"), shares(0.5, 0.5));
        assert_eq!(rule("Leaf"), shares(0.25, 1.));
        assert_eq!(rule("Moss"), KeepFilled::Off);

        // The tree uses its own setting. The bush uses the built-in shares even though
        // `defaults` sets both shares to 0.5.
        assert_eq!(
            config.shared_voxlets["tree"].policy().keep_filled,
            KeepFilled::Off
        );
        assert_eq!(
            config.shared_voxlets["bush"].policy().keep_filled,
            shares(0.5, 0.9)
        );

        let text = yaml_serde::to_string(&config).unwrap();
        assert_eq!(ModelConfig::from_yaml(&text).unwrap(), config);
    }

    #[test]
    fn documented_recipes_are_complete() {
        let tree = ModelConfig::from_yaml(include_str!("../../../docs/recipes/tree.yml")).unwrap();
        assert_eq!(tree.widths(Some("tree")), [0.16, 0.32, 0.64, 1.28, 2.56]);
        assert_eq!(tree.policy(Some("Leaf.001")).split, Some(256));
        let yard = ModelConfig::from_yaml(include_str!("../../../docs/recipes/yard.yml")).unwrap();
        assert_eq!(yard.policy(Some("Garden_sign")).uv_weight, 4.);
        let reference = include_str!("../../../docs/recipes/reference.yml");
        let recipe = ModelConfig::from_yaml(reference).unwrap();
        let base = ModelConfig::default();
        assert_eq!(recipe.meshlets, base.meshlets);
        assert_eq!(
            recipe.voxlets,
            VoxletSettings {
                finest: Some(0.05),
                levels: Some(4),
                ..base.voxlets.clone()
            }
        );
        assert_eq!(recipe.shared_voxlets["whole"], SharedVoxels::new(0.2));
        assert_eq!(recipe.policy(None), base.policy(None));
        assert_eq!(recipe.keep_uvs, base.keep_uvs);

        // Check the written keys too. Omitting one must fail even if it has a default.
        let with_options = reference
            .replace("# preset: solid", "preset: solid")
            .replace("# split: 1024", "split: 1024");
        let all = ModelConfig::from_yaml(&with_options).unwrap();
        let written: yaml_serde::Value = yaml_serde::from_str(&with_options).unwrap();
        let schema = yaml_serde::to_value(&all).unwrap();
        for (a, b) in [
            (&written, &schema),
            (&written["voxlets"], &schema["voxlets"]),
            (&written["meshlets"], &schema["meshlets"]),
            (&written["defaults"], &schema["defaults"]),
            (
                &written["materials"]["Window_Glow"],
                &schema["materials"]["Window_Glow"],
            ),
            (
                &written["shared_voxlets"]["whole"],
                &schema["shared_voxlets"]["whole"],
            ),
        ] {
            for key in b.as_mapping().unwrap().keys() {
                assert!(a.get(key).is_some(), "missing {key:?} in {a:?}");
            }
        }
    }

    #[test]
    fn material_names_have_ordered_precedence_and_priorities_are_positive() {
        let mut config = ModelConfig::from_yaml(
            r#"materials:
  "*_Trim": {priority: 4}
  "Lamp*": {priority: 10}
  Lamp_Trim: {priority: 20}
  Unused: {}
"#,
        )
        .unwrap();
        let value = |cfg: &ModelConfig, key| cfg.material_rule(key).map(|(_, r)| r.priority);
        assert_eq!(value(&config, Some("Lamp_Trim")), Some(20.));
        assert_eq!(value(&config, Some("Lamp2_Trim")), Some(4.));
        assert_eq!(value(&config, Some("Unused")), Some(1.));
        assert_eq!(value(&config, None), None);
        assert_eq!(value(&config, Some("Other")), None);
        let before = config.clone();
        config.materials.move_index(1, 0);
        assert_ne!(config, before);
        assert_ne!(
            config.fingerprint(b"a").unwrap(),
            before.fingerprint(b"a").unwrap()
        );
        assert_eq!(value(&config, Some("Lamp2_Trim")), Some(10.));
        for value in [0., -1., f32::INFINITY, f32::NAN] {
            config.materials["Unused"].priority = value;
            assert!(
                config
                    .validate()
                    .unwrap_err()
                    .to_string()
                    .contains("Unused.priority")
            );
        }
    }

    #[test]
    fn old_setting_errors_name_the_setting() {
        for (key, text) in [
            ("tags", "tags: {}"),
            ("shared", "shared: {}"),
            ("edges", "voxlets: { edges: [1, 2] }"),
            ("scalar", "defaults: { density: scalar }"),
            ("foiliage", "defaults: { preset: foiliage }"),
        ] {
            let error = ModelConfig::from_yaml(text).unwrap_err().to_string();
            assert!(error.contains(key), "{text} gave {error}");
        }
        for key in ["switch", "fade_out", "grow", "fit", "solid", "far"] {
            for text in [
                format!("parts: {{ Leaf: {{ {key}: 1 }} }}"),
                format!("defaults: {{ {key}: 1 }}"),
                format!("shared_voxlets: {{ all: {{ finest: 1, {key}: 1 }} }}"),
            ] {
                let error = ModelConfig::from_yaml(&text).unwrap_err().to_string();
                assert!(error.contains(key), "{text} gave {error}");
            }
        }
    }

    #[test]
    fn mistakes_are_errors() {
        for (text, expected) in [
            ("voxlet: {}", "voxlet"),
            ("parts: { Wood: { use: both } }", "use"),
            ("defaults: { lod: [mesh] }", "mesh"),
            ("defaults: { lod: [] }", "lod must start"),
            ("defaults: { lod: [voxlets, meshlets] }", "at most one"),
            ("defaults: { lod: [meshlets, a, b] }", "at most one"),
            (
                "parts: { Wood: { lod: [meshlets, tree] } }",
                "parts.Wood.lod",
            ),
            ("shared_voxlets: { tree: {} }", "finest"),
            (
                "shared_voxlets: { tree: { finest: 0.1 } }",
                "shared_voxlets.tree.finest",
            ),
            (
                "{ voxlets: { finest: 1, levels: 1 }, shared_voxlets: { voxlets: { finest: 1 } } }",
                "shared_voxlets.voxlets",
            ),
            (
                "{ voxlets: { finest: 1, levels: 1 }, shared_voxlets: { a: { finest: 1, switch_scale: 0 } } }",
                "shared_voxlets.a.switch_scale",
            ),
            ("defaults: { switch_scale: soon }", "soon"),
            ("defaults: { switch_scale: 0 }", "defaults.switch_scale"),
            ("parts: { Wood: { split: 0 } }", "parts.Wood.split"),
            (
                "parts: { Wood: { keep_area: 1.1 } }",
                "parts.Wood.keep_area",
            ),
            ("parts: { Leaf: { grow_to: -0.1 } }", "parts.Leaf.grow_to"),
            (
                "parts: { Leaf: { keep_filled: 1.1 } }",
                "parts.Leaf.keep_filled",
            ),
            (
                "defaults: { keep_filled: never }",
                "keep_filled must be off",
            ),
            (
                "defaults: { keep_filled: { one_sided: 0.5 } }",
                "keep_filled must be off",
            ),
            ("defaults: { color_weight: -1 }", "defaults.color_weight"),
            ("parts: { '': {} }", "empty name"),
            ("voxlets: { finest: 0.1 }", "levels"),
            ("voxlets: { levels: 2 }", "finest"),
            ("voxlets: { finest: 0, levels: 2 }", "finest"),
            ("voxlets: { finest: .inf, levels: 1 }", "finest"),
            ("voxlets: { finest: 3e38, levels: 2 }", "finest"),
            ("voxlets: { finest: 0.1, levels: 0 }", "levels"),
            ("voxlets: { samples_per_axis: 33 }", "samples_per_axis"),
            ("meshlets: { max_vertices: 2 }", "max_vertices"),
            ("meshlets: { group_size: 65 }", "group_size"),
        ] {
            let error = format!("{:#}", ModelConfig::from_yaml(text).unwrap_err());
            assert!(error.contains(expected), "{text}: {error}");
        }

        let mut config = ModelConfig::default();
        config.voxlets.finest = Some(2f32.powi(-20));
        config.voxlets.levels = Some(33);
        assert!(config.validate().is_err());
        config.voxlets.levels = Some(32);
        config.validate().unwrap();
    }

    #[test]
    fn a_saved_config_reads_back_unchanged() {
        let config = ModelConfig::from_yaml(PINE).unwrap();
        let text = yaml_serde::to_string(&config).unwrap();
        assert_eq!(ModelConfig::from_yaml(&text).unwrap(), config);
    }

    #[test]
    fn the_nearest_settings_file_wins() {
        let dir = std::env::temp_dir().join(format!("lodlets-config-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let model = dir.join("old.pine.glb");
        let size = |path: &Path| ModelConfig::for_model(path).unwrap().0.meshlets.group_size;

        assert_eq!(ModelConfig::for_model(&model).unwrap().1, None);
        fs::write(dir.join("lodrecipe.yml"), "meshlets: { group_size: 4 }").unwrap();
        assert_eq!(size(&model), 4);
        fs::write(
            dir.join("old.pine.lodrecipe.yml"),
            "meshlets: { group_size: 6 }",
        )
        .unwrap();
        assert_eq!(size(&model), 6);
        assert_eq!(size(&dir.join("rock.glb")), 4);
        fs::remove_dir_all(&dir).unwrap();
    }
}
