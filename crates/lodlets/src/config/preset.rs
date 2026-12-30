//! Starting points for part settings. Bakes retain the recipe and resolve policies for drawing.
use super::{Fit, Lod, TagPolicy, Use};
use serde::{Deserialize, Serialize};

/// How a part should simplify and switch representation. Presets leave the
/// source material, voxel sizes and shared sets up to the model.
///
/// ```
/// use lodlets::{MaterialPreset, TagPolicy};
///
/// let leaves = TagPolicy {
///     preset: Some(MaterialPreset::Foliage),
///     split: Some(256),
///     ..Default::default()
/// };
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaterialPreset {
    /// Separate leaves and needles. Enlarge the survivors as triangles simplify.
    #[serde(alias = "foiliage")]
    Foliage,
    /// Thin branches and stems. Switch with the leaves without enlarging them.
    Twigs,
    /// Trunks and thick branches. Protect their area as triangles simplify.
    Wood,
    /// Patches of grass or small shrubs that switch independently.
    Grass,
    /// Flat cutouts such as fences, with different coverage seen edge-on.
    Cards,
    /// Rocks and boulders. Currently the same settings as [`Self::Solid`].
    Stone,
    /// Ordinary solid objects that stay triangles.
    Solid,
    /// Terrain that must never fade out.
    Ground,
}

// The same list of fields drives both resolving a recipe and applying a
// preset in an editor. Leave unrelated overrides (e.g. UV weight) alone.
enum Fields {
    FillMissing,
    ClearOverrides,
}

impl Fields {
    fn set<T>(&self, field: &mut Option<T>, value: T) {
        match self {
            Self::FillMissing => {
                field.get_or_insert(value);
            }
            Self::ClearOverrides => *field = None,
        }
    }
}

impl MaterialPreset {
    fn own(self) -> Use {
        match self {
            Self::Foliage | Self::Twigs | Self::Grass | Self::Cards => Use::Both,
            Self::Wood | Self::Stone | Self::Solid | Self::Ground => Use::Meshlets,
        }
    }

    /// Select this preset and clear the overrides it supplies. Preserve an
    /// explicit LOD list's shared set, including an explicit opt-out.
    /// To keep all overrides instead, just assign [`TagPolicy::preset`].
    pub fn apply(self, tag: &mut TagPolicy) {
        tag.preset = Some(self);
        if let Some(lod) = &mut tag.lod {
            lod.own = self.own();
        }
        self.fields(tag, Fields::ClearOverrides);
    }

    /// Fill only the settings this preset supplies. Keep an inherited shared
    /// set unless the rule spells out its own LOD list.
    pub(super) fn fill(self, tag: &mut TagPolicy, inherited: Option<&Lod>) {
        tag.lod.get_or_insert_with(|| Lod {
            own: self.own(),
            shared: inherited.and_then(|lod| lod.shared.clone()),
        });
        self.fields(tag, Fields::FillMissing);
    }

    fn fields(self, tag: &mut TagPolicy, fields: Fields) {
        fields.set(&mut tag.grow, if self == Self::Foliage { 0.9 } else { 0. });
        match self {
            Self::Foliage | Self::Twigs | Self::Wood => {
                // Procgena's leaves, twigs and trunks. The trunk skips the
                // first voxel stage and can join the whole plant later.
                fields.set(&mut tag.keep_area, 0.8);
                fields.set(&mut tag.split, 1024);
                fields.set(&mut tag.switch, 2.);
                fields.set(&mut tag.solid, true);
            }
            Self::Grass => {
                // Ridge places a whole patch at a time.
                fields.set(&mut tag.keep_area, 0.8);
                fields.set(&mut tag.split, 1);
                fields.set(&mut tag.solid, true);
                fields.set(&mut tag.compact, true);
            }
            Self::Cards => {
                // Opaque voxels would discard the difference between views.
                fields.set(&mut tag.fit, Fit::Directional);
                fields.set(&mut tag.solid, false);
            }
            Self::Stone | Self::Solid => {}
            Self::Ground => {
                fields.set(&mut tag.fade_out, 0.);
            }
        }
    }
}

#[cfg(all(test, feature = "import"))]
mod tests {
    use super::*;
    use crate::ModelConfig;

    #[test]
    fn plant_parts_follow_the_procgena_recipe() {
        let recipe = ModelConfig::from_yaml(
            "
voxlets: { edges: [0.025, 0.05, 0.1] }
shared: { Plant: { finest: 0.1 } }
defaults: { lod: [meshlets, Plant] }
tags:
  Leaf.*: { preset: foliage }
  Twig: { preset: twigs }
  Trunk: { preset: wood }
  Rock: { preset: stone, lod: [meshlets] }
",
        )
        .unwrap();
        let mut plant = ModelConfig::default().policy(None);
        plant.lod.shared = Some("Plant".into());
        plant.keep_area = 0.8;
        plant.switch = 2.;
        plant.split = Some(1024);
        assert_eq!(recipe.policy(Some("Trunk")), plant);
        plant.lod.own = Use::Both;
        assert_eq!(recipe.policy(Some("Twig")), plant);
        plant.grow = 0.9;
        assert_eq!(recipe.policy(Some("Leaf.023")), plant);
        assert_eq!(
            recipe.policy(Some("Rock")),
            ModelConfig::default().policy(None)
        );
    }

    #[test]
    fn a_rule_uses_one_preset_and_keeps_explicit_settings() {
        let recipe = ModelConfig::from_yaml(
            "
defaults: { preset: foliage, grow: 0.95, uv_weight: 2 }
tags:
  Leaf: { split: 256 }
  Log: { preset: solid }
  Rock: { preset: stone }
  Patch: { preset: grass, compact: false }
  Fence: { preset: cards }
  Floor: { preset: ground }
",
        )
        .unwrap();
        let policy = |key| recipe.policy(Some(key));
        assert_eq!(recipe.policy(None).grow, 0.95);
        assert_eq!(policy("Leaf").grow, 0.95);
        assert_eq!(policy("Leaf").split, Some(256));
        let rock = policy("Rock");
        assert_eq!(rock, policy("Log"));
        assert_eq!(rock.lod, Use::Meshlets.into());
        assert_eq!((rock.grow, rock.split, rock.uv_weight), (0., None, 2.));
        let patch = policy("Patch");
        assert_eq!(
            (patch.split, patch.keep_area, patch.grow),
            (Some(1), 0.8, 0.)
        );
        assert!(!patch.compact && patch.solid);
        let fence = policy("Fence");
        assert_eq!(fence.lod, Use::Both.into());
        assert_eq!((fence.fit, fence.solid), (Fit::Directional, false));
        assert_eq!(policy("Floor").fade_out, 0.);
    }

    #[test]
    fn preset_names_are_optional_and_checked() {
        let mut config = ModelConfig::default();
        let original = config.fingerprint(b"model").unwrap();
        assert!(!serde_json::to_string(&config).unwrap().contains("preset"));
        config.defaults.preset = Some(MaterialPreset::Foliage);
        assert_ne!(config.fingerprint(b"model").unwrap(), original);
        assert_eq!(
            ModelConfig::from_yaml("defaults: { preset: foiliage }").unwrap(),
            config
        );
        assert!(ModelConfig::from_yaml("defaults: { preset: unknown }").is_err());
    }
}
