//! Keep the imported geometry, working recipe and last completed bake independent.
use super::parts::{Grouping, Index};
use anyhow::{Context, Result, ensure};
use bevy::prelude::Vec3;
use bevy_lodlets::LodModelAsset;
use lodlets::cpu::CpuBaker;
use lodlets::{
    ModelConfig, ModelFile, ModelPlan, ModelScene, PartPolicy, Policy, SourceModel, Use,
    file_identity,
};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
};

/// Preview-only properties, keyed by imported material index. Neither names nor
/// glTF indices are reliable here, since names can repeat and unused materials drop out.
pub struct Glass {
    pub transmission: f32,
    pub ior: f32,
    pub thickness: f32,
    pub attenuation_distance: f32,
    pub attenuation_color: [f32; 3],
    textured: bool,
}

impl Glass {
    fn read(material: &gltf::Material) -> Option<Self> {
        let transmission = material.transmission()?;
        if transmission.transmission_factor() <= 0. {
            return None;
        }
        let volume = material.volume();
        let volume = volume.as_ref();
        Some(Self {
            transmission: transmission.transmission_factor(),
            ior: material.ior().unwrap_or(1.5),
            thickness: volume.map_or(0., |v| v.thickness_factor()),
            attenuation_distance: volume.map_or(f32::INFINITY, |v| v.attenuation_distance()),
            attenuation_color: volume.map_or([1.; 3], |v| v.attenuation_color()),
            textured: transmission.transmission_texture().is_some()
                || volume.is_some_and(|v| v.thickness_texture().is_some()),
        })
    }
}

pub struct Original {
    pub path: PathBuf,
    pub model: SourceModel,
    pub glass: HashMap<usize, Glass>,
    identity: [u8; 16],
    imported_with: ModelConfig,
}

impl Original {
    fn read(path: PathBuf, config: &ModelConfig) -> Result<Self> {
        ensure!(crate::is_model(&path), "Choose a .glb or .gltf source");
        let identity = file_identity(&path)?;
        let mut glass = HashMap::new();
        let model = SourceModel::load_with_materials(&path, config, |index, material| {
            if let Some(properties) = Glass::read(material) {
                glass.insert(index, properties);
            }
        })?;
        Ok(Self {
            path,
            model,
            glass,
            identity,
            imported_with: config.clone(),
        })
    }

    pub fn bake(&self, config: &ModelConfig) -> Result<Baked> {
        let fingerprint = config.fingerprint(&self.identity)?;
        // keep_uvs changes which attributes the importer reads.
        let reimported;
        let model = if config.keep_uvs != self.imported_with.keep_uvs {
            ensure!(
                file_identity(&self.path)? == self.identity,
                "The source changed on disk. Reopen it before changing keep_uvs."
            );
            reimported = SourceModel::load(&self.path, config)?;
            &reimported
        } else {
            &self.model
        };
        let plan = ModelPlan::new(&model.scene, config)?;
        let file = CpuBaker::default().bake(model, &plan, config, fingerprint)?;
        Ok(Baked::new(file))
    }
}

pub struct Baked {
    pub asset: LodModelAsset,
    pub meshlets: usize,
    pub voxels: u64,
    pub can_switch: bool,
    pub can_fade: bool,
}

impl Baked {
    pub fn new(file: ModelFile) -> Self {
        let meshlets = file.lods().iter().map(|level| level.table.len()).sum();
        let voxels = file
            .voxels()
            .iter()
            .flatten()
            .flat_map(|set| set.levels())
            .map(|level| u64::from(level.entry.occupied))
            .sum();
        // Only the completed bake determines which runtime controls apply.
        // Shared voxel sets can also take over from meshlet-only parts.
        let parts = &file.layout().parts;
        let can_switch = parts
            .iter()
            .any(|part| part.policy.lod.own == Use::Both || part.set.is_some());
        let can_fade = parts.iter().any(|part| {
            let p = &part.policy;
            p.lod.own == Use::Meshlets && p.lod.shared.is_none() && p.fade_scale > 0.
        });
        Self {
            asset: file.into(),
            meshlets,
            voxels,
            can_switch,
            can_fade,
        }
    }

    pub fn file(&self) -> &ModelFile {
        self.asset
            .file()
            .expect("Studio always previews a complete file")
    }
}

pub struct Document {
    pub path: PathBuf,
    pub source: Option<Arc<Original>>,
    pub baked: Option<Baked>,
    pub recipe: ModelConfig,
    pub recipe_path: Option<PathBuf>,
    pub notes: Vec<String>,
    pub plan: Result<ModelPlan, String>,
    pub warnings: Vec<String>,
    pub parts: Index,
    pub bounds: (Vec3, Vec3),
    pub stale: bool,
    pub unexported: bool,
    saved: ModelConfig,
    undo: Vec<ModelConfig>,
    redo: Vec<ModelConfig>,
}

pub fn is_bake(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("lodlets"))
}

impl Document {
    pub fn open(path: PathBuf, linked: Option<PathBuf>) -> Result<Self> {
        let from_bake = is_bake(&path);
        ensure!(
            from_bake || crate::is_model(&path),
            "Open a .glb, .gltf or .lodlets file"
        );
        let mut notes = vec![];
        let beside = |ext| path.with_extension(ext);
        let cache = if from_bake {
            path.clone()
        } else {
            beside("lodlets")
        };
        let baked = if from_bake || cache.is_file() {
            match ModelFile::read(&cache) {
                Ok(file) => Some(Baked::new(file)),
                Err(e) if from_bake => return Err(e),
                Err(e) => {
                    notes.push(format!("Ignoring {}. {e:#}", cache.display()));
                    None
                }
            }
        } else {
            None
        };
        let source_path = if !from_bake {
            Some(path.clone())
        } else {
            linked.or_else(|| {
                ["glb", "gltf", "GLB", "GLTF"]
                    .map(beside)
                    .into_iter()
                    .find(|p| p.is_file())
            })
        };
        // Opening a bake restores its exact recipe, even if a nearby YAML file
        // changed. Opening the source gives the external recipe priority.
        let (mut recipe, mut recipe_path) = match &baked {
            Some(b) => (b.file().recipe().clone(), Some(cache)),
            None => (ModelConfig::default(), None),
        };
        let mut source = None;
        if let Some(model) = source_path {
            if !from_bake {
                match ModelConfig::for_model(&model) {
                    Ok((config, Some(file))) => (recipe, recipe_path) = (config, Some(file)),
                    Ok((_, None)) => {}
                    Err(e) => {
                        let fallback = if baked.is_some() {
                            "embedded recipe"
                        } else {
                            "defaults"
                        };
                        notes.push(format!("Using {fallback}. {e:#}"));
                    }
                }
            }
            match Original::read(model, &recipe) {
                Ok(original) => source = Some(Arc::new(original)),
                Err(e) if from_bake => notes.push(format!("Original unavailable. {e:#}")),
                Err(e) => return Err(e),
            }
        }
        if let Some(original) = &source {
            if original.glass.values().any(|g| g.textured) {
                notes.push(
                    "Original uses the glass factors and ignores transmission and thickness maps."
                        .into(),
                );
            }
            notes.extend(original.model.warnings.iter().cloned());
        }
        let bounds = source
            .as_ref()
            .and_then(|s| super::parts::bounds(&s.model.scene, |_| true))
            .or_else(|| baked.as_ref()?.file().bounds())
            .context("The model is empty")?;
        let mut doc = Self {
            path,
            source,
            baked,
            saved: recipe.clone(),
            recipe,
            recipe_path,
            notes,
            bounds,
            stale: false,
            unexported: false,
            plan: Err(String::new()),
            warnings: vec![],
            parts: Index::default(),
            undo: vec![],
            redo: vec![],
        };
        doc.recompute();
        Ok(doc)
    }

    pub fn scene(&self) -> &ModelScene {
        match &self.source {
            Some(src) => &src.model.scene,
            None => &self.baked.as_ref().unwrap().asset.layout().scene,
        }
    }

    pub fn regroup(&mut self, by: Grouping) {
        self.parts = Index::build(self.scene(), &self.recipe, by);
    }

    pub fn recompute(&mut self) {
        let Some(source) = &self.source else { return };
        let scene = &source.model.scene;
        self.plan = ModelPlan::new(scene, &self.recipe).map_err(|e| format!("{e:#}"));
        self.warnings = self
            .plan
            .as_ref()
            .map(|plan| plan.warnings(scene))
            .unwrap_or_default();
        self.stale = self.baked.as_ref().is_some_and(|b| {
            self.recipe.fingerprint(&source.identity).ok() != Some(b.file().fingerprint())
        });
        self.regroup(self.parts.by);
    }

    pub fn can_export(&self) -> bool {
        self.baked.is_some() && !self.stale
    }

    pub fn dirty(&self) -> bool {
        self.saved != self.recipe
    }

    pub fn saved(&mut self, path: PathBuf) {
        self.saved = self.recipe.clone();
        self.recipe_path = Some(path);
    }

    pub fn exported(&mut self, path: PathBuf) {
        self.unexported = false;
        // Export persists the embedded recipe, but leaves a separate YAML file untouched.
        if self.recipe_path.as_deref().is_none_or(is_bake)
            && let Some(baked) = &self.baked
        {
            self.saved = baked.file().recipe().clone();
            self.recipe_path = Some(path);
        }
    }

    pub fn change(&mut self, next: ModelConfig, continuing_drag: bool) {
        if self.recipe == next {
            return;
        }
        let old = std::mem::replace(&mut self.recipe, next);
        if !continuing_drag || self.undo.is_empty() {
            self.undo.push(old);
            if self.undo.len() > 64 {
                self.undo.remove(0);
            }
        }
        self.redo.clear();
        self.recompute();
    }

    pub fn history(&mut self, redo: bool) {
        let (from, to) = if redo {
            (&mut self.redo, &mut self.undo)
        } else {
            (&mut self.undo, &mut self.redo)
        };
        if let Some(other) = from.pop() {
            to.push(std::mem::replace(&mut self.recipe, other));
            self.recompute();
        }
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }
    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }
}

/// Show every setting, including effective values for fields the recipe omits.
/// Keep the parsed result so a large recipe is only parsed when the text changes.
pub struct YamlEdit {
    pub text: String,
    pub parsed: Result<ModelConfig, String>,
}

impl YamlEdit {
    pub fn new(recipe: &ModelConfig) -> Result<Self> {
        let mut full = recipe.clone();
        // Get the effective fields from the baker, but keep the preset on
        // the rule where it was chosen. Baked policies have no preset name.
        let fill = |key, rule: &mut PartPolicy| -> Result<()> {
            let preset = rule.preset;
            *rule = yaml_serde::from_value(yaml_serde::to_value(recipe.policy(key))?)?;
            rule.preset = preset;
            Ok(())
        };
        fill(None, &mut full.defaults)?;
        for (key, policy) in &mut full.parts {
            fill(Some(key), policy)?;
        }
        let text = yaml_serde::to_string(&full)?;
        let parsed = recipe
            .validate()
            .map(|_| recipe.clone())
            .map_err(|e| format!("{e:#}"));
        Ok(Self { text, parsed })
    }

    pub fn reparse(&mut self, original: &ModelConfig) {
        self.parsed = self.parse(original).map_err(|e| format!("{e:#}"));
    }

    fn parse(&self, original: &ModelConfig) -> Result<ModelConfig> {
        let mut next: ModelConfig = yaml_serde::from_str(&self.text)?;
        // Values supplied just for display must not become overrides when
        // another field changes. Preserve explicit settings, even if equal
        // to the inherited value, and leave newly added rules as written.
        fn restore(edited: &mut PartPolicy, before: &PartPolicy, shown: Policy) -> Result<()> {
            let before = yaml_serde::to_value(before)?;
            let shown = yaml_serde::to_value(shown)?;
            let mut fields = yaml_serde::to_value(&*edited)?;
            fields
                .as_mapping_mut()
                .unwrap()
                .retain(|key, value| !before[key].is_null() || shown[key] != *value);
            *edited = yaml_serde::from_value(fields)?;
            Ok(())
        }
        restore(
            &mut next.defaults,
            &original.defaults,
            original.policy(None),
        )?;
        for (key, policy) in &mut next.parts {
            if let Some(before) = original.parts.get(key) {
                restore(policy, before, original.policy(Some(key)))?;
            }
        }
        next.validate()?;
        Ok(next)
    }
}

/// Keep saved YAML compact without changing the library's serialization or bake fingerprint.
pub fn saved_yaml(recipe: &ModelConfig) -> Result<String> {
    use yaml_serde::Value;
    let value = |r| yaml_serde::from_str::<Value>(&yaml_serde::to_string(r)?);
    let mut root = value(recipe)?;
    let base = value(&ModelConfig::default())?;
    let trim = |v: &mut Value| {
        if let Some(map) = v.as_mapping_mut() {
            map.retain(|_, field| !field.is_null());
        }
    };
    root.as_mapping_mut()
        .unwrap()
        .retain(|key, val| base.get(key) != Some(val));
    if let Some(v) = root.get_mut("voxlets") {
        trim(v);
    }
    if let Some(v) = root.get_mut("defaults") {
        trim(v);
    }
    if let Some(parts) = root.get_mut("parts").and_then(Value::as_mapping_mut) {
        for policy in parts.values_mut() {
            trim(policy);
        }
    }
    Ok(yaml_serde::to_string(&root)?)
}
