//! Authoring policies. Only the selected geometry and resolved fits reach the bakers.
use super::*;
use std::collections::BTreeMap;

/// Project-defined names, keyed by index in the source. A mesh (one primitive)
/// may override its material's rule. These bindings never use Bevy's MeshTag.
#[derive(Clone, Debug, Default)]
pub struct BakeParts {
    pub materials: BTreeMap<usize, String>,
    pub meshes: BTreeMap<usize, String>,
}

/// Unspecified fields inherit the asset defaults. The base policy is to
/// include all supplied geometry and fit uniform extinction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PartOptions {
    pub include: Option<bool>,
    pub density: Option<Density>,
}

/// One grid per level, shared by every included primitive.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BakeOptions {
    /// Width of the finest voxel in source units.
    pub finest: Option<f32>,
    /// Number of levels, from 1 to 32. Each level doubles the width.
    pub levels: Option<usize>,
    /// A square grid of strata per axis, for 3 × samples_per_axis² samples per cell.
    pub samples_per_axis: u32,
    pub seed: u32,
    /// Make every voxel opaque and leave out some of the thin ones. See [`Settings::opaque`].
    pub opaque: bool,
    /// Sets how much of a voxel must be covered to guarantee the baker keeps it.
    /// Applies only when [`Self::opaque`] is true. See [`Settings::keep_filled`].
    pub keep_filled: KeepFilled,
    pub defaults: PartOptions,
    pub parts: BTreeMap<String, PartOptions>,
}

impl Default for BakeOptions {
    fn default() -> Self {
        let settings = Settings::default();
        Self {
            finest: None,
            levels: None,
            samples_per_axis: settings.samples,
            seed: settings.seed,
            opaque: settings.opaque,
            keep_filled: settings.keep_filled,
            defaults: PartOptions::default(),
            parts: BTreeMap::new(),
        }
    }
}

/// A resolved recipe and its immutable acceleration structure. Reuse this
/// value for CPU and GPU comparisons without resolving names or rebuilding.
pub struct BakePlan {
    prepared: Prepared,
    edges: Vec<f32>,
    settings: Settings,
    mixed: bool,
}

impl BakeOptions {
    /// All widths in order. Reject missing sizes, nonpositive widths and overflow.
    pub fn widths(&self) -> Result<Vec<f32>> {
        crate::config::voxel_widths(self.finest, self.levels)
    }

    /// Return the selected fit, or None when this rule is excluded.
    pub fn resolve(&self, rule: Option<&str>) -> Option<Density> {
        let local = rule
            .and_then(|name| self.parts.get(name))
            .copied()
            .unwrap_or_default();
        local
            .include
            .or(self.defaults.include)
            .unwrap_or(true)
            .then_some(
                local
                    .density
                    .or(self.defaults.density)
                    .unwrap_or(Density::Uniform),
            )
    }

    /// A mesh rule replaces its material rule. Missing parts use the defaults.
    /// Unused rules are allowed so one recipe can serve multiple specimens.
    pub fn prepare(&self, source: &Source, parts: &BakeParts) -> Result<BakePlan> {
        let edges = self.widths()?;
        ensure!(
            (1..=32).contains(&self.samples_per_axis),
            "samples_per_axis must be in 1..=32"
        );
        ensure!(
            parts.materials.keys().all(|&i| i < source.materials.len()),
            "unknown material index in BakeParts"
        );
        ensure!(
            parts.meshes.keys().all(|&i| i < source.meshes.len()),
            "unknown mesh index in BakeParts"
        );
        ensure!(
            self.parts
                .keys()
                .chain(parts.meshes.values())
                .chain(parts.materials.values())
                .all(|s| !s.trim().is_empty()),
            "empty part rule"
        );

        let mut placed = vec![false; source.meshes.len()];
        for p in &source.placements {
            ensure!(p.mesh < placed.len(), "missing mesh");
            placed[p.mesh] = true;
        }
        let fits: Vec<_> = source
            .meshes
            .iter()
            .enumerate()
            .map(|(i, mesh)| {
                if !placed[i] {
                    return None;
                }
                let rule = parts
                    .meshes
                    .get(&i)
                    .or_else(|| parts.materials.get(&mesh.material));
                self.resolve(rule.map(String::as_str))
            })
            .collect();
        let directional = fits.contains(&Some(Density::Directional));
        let uniform = fits.contains(&Some(Density::Uniform));
        ensure!(uniform || directional, "no included placements");
        let settings = Settings {
            density: if directional {
                Density::Directional
            } else {
                Density::Uniform
            },
            samples: self.samples_per_axis,
            seed: self.seed,
            opaque: self.opaque,
            keep_filled: self.keep_filled,
        };
        let prepared = Prepared::build(source, Some((&fits, settings.density)))?;
        let plan = BakePlan {
            prepared,
            edges,
            settings,
            mixed: directional && uniform,
        };
        for &edge in &plan.edges {
            plan.validate(plan.prepared.grid(edge)?)?;
        }
        Ok(plan)
    }
}

impl BakePlan {
    fn validate(&self, grid: Grid) -> Result<()> {
        self.settings.validate(grid)?;
        if self.mixed {
            // Replicated uniform rates use all three sets of rays and can
            // exceed the peak of an individually fitted half-precision axis.
            let n = self.settings.samples;
            let peak = (6. * (n * n) as f32).ln() / grid.edge;
            ensure!(
                peak <= 65504.,
                "mixed extinction would overflow half precision"
            );
        }
        Ok(())
    }

    /// Mixed assets use the directional layout. Uniform cells have three equal rates.
    pub fn density(&self) -> Density {
        self.settings.density
    }
    pub fn bake(&self) -> Result<Voxels> {
        self.prepared.bake(&self.edges, self.settings)
    }
    pub fn cpu_level(&self, grid: Grid) -> Result<Level> {
        self.validate(grid)?;
        self.prepared.cpu_level(grid, self.settings)
    }
    /// Validated input and settings for a GPU baker.
    pub fn inputs(&self) -> (&Prepared, &[f32], Settings) {
        (&self.prepared, &self.edges, self.settings)
    }
}
