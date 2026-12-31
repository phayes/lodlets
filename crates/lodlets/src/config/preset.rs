//! Starting points for part settings. Bakes retain the recipe and resolve policies for drawing.
use super::{Density, Lod, PartPolicy, Use};
use serde::{Deserialize, Serialize};

/// How a part should simplify and switch representation. Presets leave the
/// source material, voxel sizes and shared sets up to the model.
///
/// ```
/// use lodlets::{PartPreset, PartPolicy};
///
/// let leaves = PartPolicy {
///     preset: Some(PartPreset::Foliage),
///     split: Some(256),
///     ..Default::default()
/// };
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PartPreset {
    /// Separate leaves and needles. Enlarge the survivors as triangles simplify.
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

impl PartPreset {
    fn own(self) -> Use {
        match self {
            Self::Foliage | Self::Twigs | Self::Grass | Self::Cards => Use::Both,
            Self::Wood | Self::Stone | Self::Solid | Self::Ground => Use::Meshlets,
        }
    }

    /// Select this preset and clear the overrides it supplies. Preserve an
    /// explicit LOD list's shared set, including an explicit opt-out.
    /// To keep all overrides instead, just assign [`PartPolicy::preset`].
    pub fn apply(self, rule: &mut PartPolicy) {
        rule.preset = Some(self);
        if let Some(lod) = &mut rule.lod {
            lod.own = self.own();
        }
        self.fields(rule, Fields::ClearOverrides);
    }

    /// Fill only the settings this preset supplies. Keep an inherited shared
    /// set unless the rule spells out its own LOD list.
    pub(super) fn fill(self, rule: &mut PartPolicy, inherited: Option<&Lod>) {
        rule.lod.get_or_insert_with(|| Lod {
            own: self.own(),
            shared: inherited.and_then(|lod| lod.shared.clone()),
        });
        self.fields(rule, Fields::FillMissing);
    }

    fn fields(self, rule: &mut PartPolicy, fields: Fields) {
        fields.set(
            &mut rule.grow_to,
            if self == Self::Foliage { 0.9 } else { 0. },
        );
        match self {
            Self::Foliage | Self::Twigs | Self::Wood => {
                // Procgena's leaves, twigs and trunks. The trunk skips the
                // first voxel stage and can join the whole plant later.
                fields.set(&mut rule.keep_area, 0.8);
                fields.set(&mut rule.split, 1024);
                fields.set(&mut rule.switch_scale, 2.);
                fields.set(&mut rule.opaque, true);
            }
            Self::Grass => {
                // Ridge places a whole patch at a time.
                fields.set(&mut rule.keep_area, 0.8);
                fields.set(&mut rule.split, 1);
                fields.set(&mut rule.opaque, true);
                fields.set(&mut rule.compact, true);
            }
            Self::Cards => {
                // Opaque voxels would discard the difference between views.
                fields.set(&mut rule.density, Density::Directional);
                fields.set(&mut rule.opaque, false);
            }
            Self::Stone | Self::Solid => {}
            Self::Ground => {
                fields.set(&mut rule.fade_scale, 0.);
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
voxlets: { finest: 0.025, levels: 3 }
shared_voxlets: { Plant: { finest: 0.1 } }
defaults: { lod: [meshlets, Plant] }
parts:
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
        plant.switch_scale = 2.;
        plant.split = Some(1024);
        assert_eq!(recipe.policy(Some("Trunk")), plant);
        plant.lod.own = Use::Both;
        assert_eq!(recipe.policy(Some("Twig")), plant);
        plant.grow_to = 0.9;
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
defaults: { preset: foliage, grow_to: 0.95, uv_weight: 2 }
parts:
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
        assert_eq!(recipe.policy(None).grow_to, 0.95);
        assert_eq!(policy("Leaf").grow_to, 0.95);
        assert_eq!(policy("Leaf").split, Some(256));
        let rock = policy("Rock");
        assert_eq!(rock, policy("Log"));
        assert_eq!(rock.lod, Use::Meshlets.into());
        assert_eq!((rock.grow_to, rock.split, rock.uv_weight), (0., None, 2.));
        let patch = policy("Patch");
        assert_eq!(
            (patch.split, patch.keep_area, patch.grow_to),
            (Some(1), 0.8, 0.)
        );
        assert!(!patch.compact && patch.opaque);
        let fence = policy("Fence");
        assert_eq!(fence.lod, Use::Both.into());
        assert_eq!((fence.density, fence.opaque), (Density::Directional, false));
        assert_eq!(policy("Floor").fade_scale, 0.);
    }

    #[test]
    fn preset_names_are_optional_and_checked() {
        let mut config = ModelConfig::default();
        let original = config.fingerprint(b"model").unwrap();
        assert!(!serde_json::to_string(&config).unwrap().contains("preset"));
        config.defaults.preset = Some(PartPreset::Foliage);
        assert_ne!(config.fingerprint(b"model").unwrap(), original);
        assert!(
            ModelConfig::from_yaml("defaults: { preset: foiliage }")
                .unwrap_err()
                .to_string()
                .contains("foiliage")
        );
        assert!(ModelConfig::from_yaml("defaults: { preset: unknown }").is_err());
    }
}
