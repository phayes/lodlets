//! Reuse one loaded model and balance positions and neighbours in the bake order.
#[cfg(feature = "gpu")]
#[path = "../model_bake/src/gpu.rs"]
mod gpu;

use anyhow::{Result, ensure};
use clap::Parser;
use lodlets::{ModelConfig, ModelFile, ModelPlan, SourceModel, cpu::CpuBaker, file_identity};
use std::{fs, io::Write, path::PathBuf, time::Instant};

#[derive(Parser)]
struct Args {
    model: PathBuf,
    /// Use an explicit recipe for each workload.
    #[arg(long)]
    config: PathBuf,
    /// New directory for raw measurements and one file per backend.
    #[arg(long)]
    output: PathBuf,
    /// Warm runs. The default balances order with at least six passes.
    #[arg(long)]
    runs: Option<usize>,
    /// Also run the device baker with the requested ray mode.
    #[cfg(feature = "gpu")]
    #[arg(long, value_enum)]
    gpu: Option<RayMode>,
    /// Compare prepared level rasterisation and the CPU ray reference separately.
    #[arg(long)]
    voxel_reference: bool,
    /// Restrict jobs, e.g. --only rust-parallel for a thread profile.
    #[arg(long, value_delimiter = ',')]
    only: Vec<String>,
}

#[cfg(feature = "gpu")]
#[derive(clap::ValueEnum, Clone, Copy, PartialEq, Eq)]
enum RayMode {
    Hardware,
    Compute,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(args.runs != Some(0), "expected a positive number of runs");
    let recipe = fs::read_to_string(&args.config)?;
    let config = ModelConfig::from_yaml(&recipe)?;
    let identity = file_identity(&args.model)?;
    let fingerprint = config.fingerprint(&identity)?;
    let model = SourceModel::load(&args.model, &config)?;
    let plan = ModelPlan::new(&model.scene, &config)?;
    fs::create_dir(&args.output)?;
    fs::write(args.output.join("recipe.yaml"), recipe)?;
    fs::write(
        args.output.join("Cargo.lock"),
        include_bytes!("../../Cargo.lock"),
    )?;
    let mut meta = fs::File::create(args.output.join("input.txt"))?;
    writeln!(
        meta,
        "input {:?}\nidentity {identity:?}\nfingerprint {fingerprint:?}\nthreads {:?}\nseed {}",
        args.model,
        std::env::var("RAYON_NUM_THREADS"),
        config.voxlets.seed
    )?;
    writeln!(
        meta,
        "target {} {}\nlogical CPUs {:?}",
        std::env::consts::OS,
        std::env::consts::ARCH,
        std::thread::available_parallelism()
    )?;
    for command in [
        &["git", "rev-parse", "HEAD"][..],
        &["git", "status", "--short"],
        &["rustc", "-Vv"],
    ] {
        let out = std::process::Command::new(command[0])
            .args(&command[1..])
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .output()?;
        meta.write_all(&out.stdout)?;
    }
    writeln!(meta, "{}", plan.describe(&model.scene))?;
    let mut raw = fs::File::create(args.output.join("runs.csv"))?;
    writeln!(
        raw,
        "iteration,backend,bake_ns,save_ns,file_bytes,meshlets,voxel_fields"
    )?;
    let cpu = |baker: CpuBaker| baker.bake(&model, &plan, &config, fingerprint);
    let rust = || cpu(CpuBaker::Rust);
    let parallel = || cpu(CpuBaker::RustParallel);
    let native = || cpu(CpuBaker::Native);
    let mut jobs: Vec<(&str, &dyn Fn() -> Result<ModelFile>)> = vec![("rust", &rust)];
    if plan.parts.iter().any(|p| p.policy.lod.own.meshlets()) {
        jobs.extend_from_slice(&[("native", &native), ("rust-parallel", &parallel)]);
    }
    #[cfg(feature = "gpu")]
    let device;
    #[cfg(feature = "gpu")]
    let gpu;
    #[cfg(feature = "gpu")]
    let hybrid;
    #[cfg(feature = "gpu")]
    let sequential;
    #[cfg(feature = "gpu")]
    let spatial;
    #[cfg(feature = "gpu")]
    if let Some(mode) = args.gpu {
        let hardware = mode == RayMode::Hardware;
        device = gpu::open(
            hardware,
            args.only.is_empty() || args.only.iter().any(|b| b.starts_with("gpu-")),
        )?;
        ensure!(
            device.uses_ray_tracing() == hardware,
            "requested ray mode unavailable"
        );
        gpu = || gpu::bake(&device, &model, &plan, &config, fingerprint);
        if plan.parts.iter().any(|p| p.policy.lod.own.voxlets()) {
            use lodlets::cpu::VoxelSchedule;
            hybrid = || {
                gpu::hybrid(
                    &device,
                    &model,
                    &plan,
                    &config,
                    fingerprint,
                    VoxelSchedule::Overlap,
                    false,
                )
            };
            sequential = || {
                gpu::hybrid(
                    &device,
                    &model,
                    &plan,
                    &config,
                    fingerprint,
                    VoxelSchedule::Sequential,
                    false,
                )
            };
            jobs.push(("hybrid", &hybrid));
            jobs.push(("hybrid-sequential", &sequential));
        }
        if plan.parts.iter().any(|p| p.policy.lod.own.meshlets()) {
            spatial = || {
                gpu::hybrid(
                    &device,
                    &model,
                    &plan,
                    &config,
                    fingerprint,
                    lodlets::cpu::VoxelSchedule::Overlap,
                    true,
                )
            };
            jobs.push(("hybrid-spatial", &spatial));
        }
        jobs.push((if hardware { "gpu-rt" } else { "gpu-compute" }, &gpu));
    }
    if !args.only.is_empty() {
        jobs.retain(|(name, _)| args.only.iter().any(|s| s == name));
        ensure!(
            jobs.len() == args.only.len(),
            "unknown, unavailable or duplicate backend"
        );
    }
    let period = jobs.len() * if jobs.len() % 2 == 1 { 2 } else { 1 };
    let runs = args
        .runs
        .unwrap_or_else(|| 6usize.div_ceil(period) * period);
    if !runs.is_multiple_of(period) {
        eprintln!("For balanced ordering use a multiple of {period} runs");
    }
    // Iteration zero warms up each implementation. Read and check each output
    // outside the measured intervals. Keep disk usage independent of run count.
    for iteration in 0..=runs {
        // Williams design. Each backend visits every slot and follows every
        // other backend equally often in N rounds (2N for odd N).
        let n = jobs.len();
        let round = iteration.saturating_sub(1);
        for slot in 0..n {
            let slot = if n % 2 == 1 && round / n % 2 == 1 {
                n - 1 - slot
            } else {
                slot
            };
            let offset = if slot % 2 == 0 {
                n - slot / 2
            } else {
                slot.div_ceil(2)
            };
            let (name, build) = jobs[(round + offset) % n];
            let path = args.output.join(format!("{name}.lodlets"));
            let start = Instant::now();
            let file = build()?;
            let baked = start.elapsed().as_nanos();
            let start = Instant::now();
            file.save(&path)?;
            let saved = start.elapsed().as_nanos();
            let size = path.metadata()?.len();
            let meshlets: usize = file.lods().iter().map(|l| l.table.len()).sum();
            let fields = file.voxels().iter().flatten().count();
            let read = ModelFile::read(&path)?;
            ensure!(read == file, "{name} changed after saving");
            writeln!(
                raw,
                "{iteration},{name},{baked},{saved},{size},{meshlets},{fields}"
            )?;
            raw.flush()?;
        }
    }
    if args.voxel_reference {
        let mut levels = fs::File::create(args.output.join("levels.csv"))?;
        writeln!(levels, "iteration,part,edge,backend,level_ns,occupied")?;
        for (i, part) in plan
            .parts
            .iter()
            .enumerate()
            .filter(|(_, p)| p.policy.lod.own.voxlets())
        {
            let prepared = part.source(&model, &config)?.prepare()?;
            let edges = config.widths(part.set.as_deref());
            let settings = lodlets::bake::Settings {
                samples: config.voxlets.samples_per_axis,
                seed: config.voxlets.seed,
                density: part.policy.density,
                opaque: part.policy.opaque,
                keep_filled: part.policy.keep_filled,
            };
            for grid in lodlets::bake::aligned_grids(prepared.view().placed.bounds, &edges)? {
                for iteration in 0..=runs {
                    let first = iteration % 2 == 0;
                    for reference in [first, !first] {
                        let name = if reference { "rays" } else { "triangles" };
                        let start = Instant::now();
                        let level = if reference {
                            prepared.ray_level(grid, settings)?
                        } else {
                            prepared.cpu_level(grid, settings)?
                        };
                        let elapsed = start.elapsed().as_nanos();
                        writeln!(
                            levels,
                            "{iteration},{i},{},{name},{elapsed},{}",
                            grid.edge,
                            level.occupied()
                        )?;
                    }
                }
            }
        }
    }
    Ok(())
}
