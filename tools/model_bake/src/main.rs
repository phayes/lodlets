//! Use `lodlets bake` to turn glTF models into `.lodlets` files.
#[cfg(feature = "studio")]
mod studio;

use anyhow::{Context, Result, bail, ensure};
use clap::Parser;
use lodlets::cpu::CpuBaker;
use lodlets::{ModelConfig, ModelFile, ModelPlan, SourceModel, file_identity};
#[cfg(feature = "gpu")]
mod gpu;
#[cfg(all(test, feature = "studio"))]
mod skills;
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    process::ExitCode,
    time::Instant,
};

#[derive(Parser)]
#[command(name = "lodlets", about = "Prepare models for LODlets")]
enum Command {
    /// Inspect a model, edit its recipe and export a .lodlets file.
    #[cfg(feature = "studio")]
    Studio {
        /// Open one .glb, .gltf or .lodlets file, or choose one in Studio.
        file: Option<PathBuf>,
    },
    /// Bake glTF models into .lodlets files with meshlets, voxels or both for each part.
    ///
    /// For pine.glb, look for pine.lodrecipe.yml first, then lodrecipe.yml in the same folder.
    /// Use defaults if neither exists. Skip models whose output is up to date.
    Bake(Bake),
}

#[derive(Clone, Copy, clap::ValueEnum, PartialEq, Eq)]
enum Backend {
    /// Rasterise triangles and build meshlets in Rust.
    Cpu,
    /// Build meshlets in bounded parallel batches and rasterise triangles on the CPU.
    CpuParallel,
    /// Use the native meshoptimizer library for meshlets.
    #[cfg(feature = "native-meshopt")]
    Native,
    /// Build CPU meshlets while baking GPU voxel fields.
    #[cfg(feature = "gpu")]
    Hybrid,
    /// Finish CPU meshlets before starting GPU voxel fields to reduce peak memory.
    #[cfg(feature = "gpu")]
    HybridSequential,
    /// Use the GPU for voxel fields and for spatial clustering on large, disordered surfaces.
    #[cfg(feature = "gpu")]
    HybridSpatial,
    /// Use the device baker for both meshlets and voxels.
    #[cfg(feature = "gpu")]
    Gpu,
}

#[derive(Default)]
struct Batch {
    #[cfg(feature = "gpu")]
    device: Option<gpu::Device>,
}

#[derive(clap::Args)]
struct Bake {
    /// Pass .glb or .gltf files or folders containing them. Subfolders are skipped.
    #[arg(required = true)]
    models: Vec<PathBuf>,
    /// Choose a .lodlets path for one model or an output folder for all models.
    /// By default each file goes beside its source.
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Override per-model settings with one YAML file for all inputs.
    #[arg(short, long)]
    config: Option<PathBuf>,
    /// Show the model's size and which rules match its object, mesh and material names.
    /// Preview the parts and output path without baking or writing files.
    #[arg(long)]
    dry_run: bool,
    /// Rebuild even up-to-date models.
    #[arg(long)]
    force: bool,
    /// Choose the baker. Defaults to cpu-parallel. Use --force to compare current outputs.
    #[arg(long, value_enum)]
    backend: Option<Backend>,
    /// Select the GPU baker with compute shaders for ray tracing.
    #[cfg(feature = "gpu")]
    #[arg(long)]
    no_ray_tracing: bool,
}

/// Source model and destination file for one bake.
#[derive(Debug, PartialEq)]
struct Job {
    model: PathBuf,
    output: PathBuf,
}

fn main() -> ExitCode {
    let result = match Command::parse() {
        Command::Bake(args) => run(&args),
        #[cfg(feature = "studio")]
        Command::Studio { file } => studio::run(file),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error:#}");
            ExitCode::FAILURE
        }
    }
}

/// After setup, continue past individual failures and return an error if any model failed.
fn run(args: &Bake) -> Result<()> {
    let jobs = jobs(&args.models, args.output.as_deref())?;
    let shared = args.config.as_deref().map(settings).transpose()?;
    #[cfg(feature = "gpu")]
    ensure!(
        !args.no_ray_tracing
            || args.backend.is_none_or(|b| matches!(
                b,
                Backend::Gpu | Backend::Hybrid | Backend::HybridSequential | Backend::HybridSpatial
            )),
        "--no-ray-tracing requires the GPU baker"
    );
    let mut baker = Batch::default();
    let mut failed = 0;
    for job in &jobs {
        println!("{}", job.model.display());
        if let Err(error) = bake(args, job, shared.as_ref(), &mut baker) {
            eprintln!("  error: {error:#}");
            failed += 1;
        }
    }
    ensure!(failed == 0, "{failed} of {} models failed", jobs.len());
    Ok(())
}

/// Expand each folder in sorted order and reject jobs that share an output path.
fn jobs(inputs: &[PathBuf], output: Option<&Path>) -> Result<Vec<Job>> {
    let mut models = vec![];
    for input in inputs {
        if input.is_dir() {
            let context = || format!("reading {}", input.display());
            let files = fs::read_dir(input).with_context(context)?;
            let files = files.map(|file| Ok(file?.path()));
            let mut files = files.collect::<Result<Vec<_>>>().with_context(context)?;
            files.retain(|path| is_model(path) && path.is_file());
            ensure!(
                !files.is_empty(),
                "{} has no .glb or .gltf models",
                input.display()
            );
            files.sort();
            models.extend(files);
        } else {
            ensure!(
                is_model(input),
                "{} isn't a .glb or .gltf model",
                input.display()
            );
            ensure!(input.is_file(), "{} doesn't exist", input.display());
            models.push(input.clone());
        }
    }

    let is_output = |path: &Path| path.extension().is_some_and(|e| e == "lodlets");
    let single = output.filter(|path| is_output(path));
    ensure!(
        single.is_none() || models.len() == 1,
        "choose a folder for the output, because there are {} models",
        models.len()
    );
    let mut makers = HashMap::new();
    let mut jobs = vec![];
    for model in models {
        let beside = model.with_extension("lodlets");
        let output = match (single, output) {
            (Some(file), _) => file.to_owned(),
            (None, Some(folder)) => folder.join(beside.file_name().unwrap()),
            (None, None) => beside,
        };
        if let Some(other) = makers.insert(output.clone(), model.clone()) {
            bail!(
                "{} and {} would both become {}",
                other.display(),
                model.display(),
                output.display()
            );
        }
        jobs.push(Job { model, output });
    }
    Ok(jobs)
}

fn is_model(path: &Path) -> bool {
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("glb") || e.eq_ignore_ascii_case("gltf"))
}

fn settings(path: &Path) -> Result<ModelConfig> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    ModelConfig::from_yaml(&text).with_context(|| format!("invalid settings in {}", path.display()))
}

fn bake(args: &Bake, job: &Job, shared: Option<&ModelConfig>, _batch: &mut Batch) -> Result<()> {
    let (config, from) = match shared {
        Some(config) => (config.clone(), args.config.clone()),
        None => ModelConfig::for_model(&job.model)?,
    };
    match from {
        Some(path) => println!("  settings: {}", path.display()),
        None => println!("  settings: defaults"),
    }

    // Fingerprint before loading so a change during loading makes the output stale.
    let fingerprint = config.fingerprint(&file_identity(&job.model)?)?;
    let current = job.output.exists() && is_current(&job.output, fingerprint);
    if current && !args.force && !args.dry_run {
        println!("  {} is up to date", job.output.display());
        return Ok(());
    }

    let model = SourceModel::load(&job.model, &config)?;
    if args.dry_run {
        print!("{}", config.rules().describe(&model.scene));
    }
    let warn = |warnings: &[String]| {
        for warning in warnings {
            eprintln!("  warning: {warning}");
        }
    };
    warn(&model.warnings);
    let plan = ModelPlan::new(&model.scene, &config)?;
    warn(&plan.warnings(&model.scene));
    if args.dry_run {
        print!("{}", plan.describe(&model.scene));
        let state = if current { ", which is up to date" } else { "" };
        println!("  output: {}{state}", job.output.display());
        return Ok(());
    }

    let backend = args.backend.unwrap_or(Backend::CpuParallel);
    #[cfg(feature = "gpu")]
    let backend = if args.no_ray_tracing && args.backend.is_none() {
        Backend::Gpu
    } else {
        backend
    };
    #[cfg(feature = "gpu")]
    if matches!(
        backend,
        Backend::Gpu | Backend::Hybrid | Backend::HybridSequential | Backend::HybridSpatial
    ) && _batch.device.is_none()
    {
        _batch.device = Some(gpu::open(!args.no_ray_tracing, backend == Backend::Gpu)?);
    }
    let start = Instant::now();
    let bake = |baker: CpuBaker| baker.bake(&model, &plan, &config, fingerprint);
    let file = match backend {
        Backend::Cpu => bake(CpuBaker::Rust),
        Backend::CpuParallel => bake(CpuBaker::RustParallel),
        #[cfg(feature = "native-meshopt")]
        Backend::Native => bake(CpuBaker::Native),
        #[cfg(feature = "gpu")]
        Backend::Hybrid | Backend::HybridSequential | Backend::HybridSpatial => gpu::hybrid(
            _batch.device.as_ref().unwrap(),
            &model,
            &plan,
            &config,
            fingerprint,
            if backend != Backend::HybridSequential {
                lodlets::cpu::VoxelSchedule::Overlap
            } else {
                lodlets::cpu::VoxelSchedule::Sequential
            },
            backend == Backend::HybridSpatial,
        ),
        #[cfg(feature = "gpu")]
        Backend::Gpu => gpu::bake(
            _batch.device.as_ref().unwrap(),
            &model,
            &plan,
            &config,
            fingerprint,
        ),
    }?;
    let time = start.elapsed().as_secs_f32();

    if let Some(folder) = job.output.parent() {
        fs::create_dir_all(folder).with_context(|| format!("creating {}", folder.display()))?;
    }
    file.save(&job.output)?;
    let meshlets = file.lods().iter();
    let meshlets: usize = meshlets.map(|l| l.table.len()).sum();
    println!(
        "  {}: {} parts, {meshlets} meshlets, {} voxel fields, {:.1} MB, baked in {time:.2} s",
        job.output.display(),
        file.layout().parts.len(),
        file.voxels().iter().flatten().count(),
        fs::metadata(&job.output)?.len() as f32 / 1e6,
    );
    Ok(())
}

/// Only a readable, valid model file with a matching fingerprint counts as current.
fn is_current(output: &Path, fingerprint: [u8; 16]) -> bool {
    match ModelFile::read(output) {
        Ok(file) => file.fingerprint() == fingerprint,
        Err(error) => {
            eprintln!("  warning: ignoring {}: {error:#}", output.display());
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Temporary folder containing the requested empty files. Dropping it removes the folder.
    pub(super) struct Folder(PathBuf);

    impl Folder {
        pub(super) fn new(name: &str, files: &[&str]) -> Self {
            let id = std::process::id();
            let path = std::env::temp_dir().join(format!("lodlets-cli-{name}-{id}"));
            fs::create_dir_all(&path).unwrap();
            for file in files {
                fs::write(path.join(file), "").unwrap();
            }
            Self(path)
        }

        pub(super) fn at(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn folders_and_outputs_become_jobs() {
        let files = ["b.glb", "a.GLTF", "a.bin", "lodrecipe.yml", "old.lodlets"];
        let dir = Folder::new("jobs", &files);
        let job = |model: &str, output: PathBuf| Job {
            model: dir.at(model),
            output,
        };
        let all = jobs(slice(&dir.0), None).unwrap();
        let expected = [
            job("a.GLTF", dir.at("a.lodlets")),
            job("b.glb", dir.at("b.lodlets")),
        ];
        assert_eq!(all, expected);

        let out = Path::new("out");
        let all = jobs(slice(&dir.0), Some(out)).unwrap();
        assert_eq!(all[1], job("b.glb", out.join("b.lodlets")));
        let one = Path::new("tree.lodlets");
        let all = jobs(&[dir.at("b.glb")], Some(one)).unwrap();
        assert_eq!(all, [job("b.glb", one.into())]);
    }

    fn slice(path: &PathBuf) -> &[PathBuf] {
        std::slice::from_ref(path)
    }

    #[test]
    fn unclear_requests_are_errors() {
        let dir = Folder::new("unclear", &["a.glb", "a.gltf", "b.glb", "notes.txt"]);
        let empty = Folder::new("empty", &["notes.txt"]);
        let [a, b] = ["a.glb", "b.glb"].map(|name| dir.at(name));
        let one = Some(Path::new("all.lodlets"));
        let error = |inputs: &[PathBuf], output| jobs(inputs, output).unwrap_err().to_string();
        assert!(error(slice(&dir.0), None).contains("would both become"));
        assert!(error(&[a.clone(), a.clone()], None).contains("would both become"));
        assert!(error(&[a, b], one).contains("choose a folder"));
        assert!(error(&[dir.at("notes.txt")], None).contains("isn't a .glb"));
        assert!(error(&[dir.at("missing.glb")], None).contains("doesn't exist"));
        assert!(error(slice(&empty.0), None).contains("has no"));
    }
}
