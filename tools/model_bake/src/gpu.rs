//! Open one GPU baker per batch and read back completed models.
use anyhow::{Context, Result};
use lodlets::{ModelConfig, ModelFile, ModelPlan, SourceModel, cpu::VoxelSchedule};
use lodlets_wgpu::{ModelBaker, bake::GpuBaker};

pub struct Device {
    full: Option<ModelBaker>,
    fields: GpuBaker,
    spatial: meshoptimizer_rs::clusterlod::BatchBuilder,
}

impl Device {
    pub fn uses_ray_tracing(&self) -> bool {
        self.fields.uses_ray_tracing()
    }
}

pub fn bake(
    device: &Device,
    model: &SourceModel,
    plan: &ModelPlan,
    config: &ModelConfig,
    fingerprint: [u8; 16],
) -> Result<ModelFile> {
    let baker = device
        .full
        .as_ref()
        .context("GPU meshlet baker was not initialized")?;
    let uploaded = baker.importer().upload(model)?.finish()?;
    let gpu = baker.bake(&uploaded, plan, config)?;
    baker.read_for_storage(&gpu, fingerprint)
}

/// Bake GPU fields alongside the CPU hierarchy. With `spatial` the hierarchy
/// builder also uses this device to group large surfaces.
pub fn hybrid(
    device: &Device,
    model: &SourceModel,
    plan: &ModelPlan,
    config: &ModelConfig,
    fingerprint: [u8; 16],
    schedule: VoxelSchedule,
    spatial: bool,
) -> Result<ModelFile> {
    let gpu = &device.fields;
    let cpu = if spatial {
        lodlets::cpu::CpuBaker::Batched(&device.spatial)
    } else {
        lodlets::cpu::CpuBaker::default()
    };
    let result = cpu.bake_with_voxels(
        model,
        plan,
        config,
        fingerprint,
        schedule,
        |prepared, edges, settings| {
            let scene = gpu.upload(prepared)?;
            gpu.start(&scene, edges, settings)?
                .finish()?
                .read(gpu, fingerprint)
        },
    );
    if spatial && !device.spatial.gpu_available() {
        eprintln!(
            "  warning: GPU meshlet grouping failed. Using CPU grouping for the rest of this batch."
        );
    }
    result
}

pub fn open(ray_tracing: bool, full: bool) -> Result<Device> {
    #[cfg(feature = "profile-meshlets")]
    let before = std::time::Instant::now();
    let options = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
    let instance = wgpu::Instance::new(options);
    #[cfg(feature = "profile-meshlets")]
    let setup = before.elapsed();
    let adapter = instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    });
    let adapter = pollster::block_on(adapter).context("no suitable GPU")?;
    #[cfg(feature = "profile-meshlets")]
    let discovery = before.elapsed();
    let options = GpuBaker::device_options(&adapter, ray_tracing);
    let (device, queue) = pollster::block_on(adapter.request_device(&options))?;
    #[cfg(feature = "profile-meshlets")]
    let requested = before.elapsed();
    let full = full.then(|| ModelBaker::new(&device, &queue)).transpose()?;
    let fields = match &full {
        Some(baker) => baker.voxel_baker().clone(),
        None => GpuBaker::new(&device, &queue)?,
    };
    let spatial = meshoptimizer_rs::clusterlod::BatchBuilder::with_gpu(&device, &queue);
    let baker = Device {
        full,
        fields,
        spatial,
    };
    #[cfg(feature = "profile-meshlets")]
    if std::env::var_os("MESHOPT_PROFILE").is_some() {
        eprintln!(
            "Instance {:?} adapter {:?} device {:?} pipelines {:?}",
            setup,
            discovery - setup,
            requested - discovery,
            before.elapsed() - requested
        );
    }
    let rays = if baker.uses_ray_tracing() {
        "on"
    } else {
        "off"
    };
    println!("  GPU: {}, ray tracing {rays}", adapter.get_info().name);
    Ok(baker)
}
