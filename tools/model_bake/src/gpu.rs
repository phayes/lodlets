//! Open one GPU baker per batch and read back completed models.
use anyhow::{Context, Result};
use lodlets::{ModelConfig, ModelFile, ModelPlan, SourceModel, cpu::VoxelSchedule};
use lodlets_wgpu::{ModelBaker, bake::GpuBaker};

pub fn bake(
    baker: &ModelBaker,
    model: &SourceModel,
    plan: &ModelPlan,
    config: &ModelConfig,
    fingerprint: [u8; 16],
) -> Result<ModelFile> {
    let uploaded = baker.importer().upload(model)?.finish()?;
    let gpu = baker.bake(&uploaded, plan, config)?;
    baker.read_for_storage(&gpu, fingerprint)
}

/// Keep the original mesh data on the CPU. Send only the parts using voxels to the GPU.
pub fn hybrid(
    baker: &ModelBaker,
    model: &SourceModel,
    plan: &ModelPlan,
    config: &ModelConfig,
    fingerprint: [u8; 16],
    schedule: VoxelSchedule,
) -> Result<ModelFile> {
    let gpu = baker.voxel_baker();
    lodlets::cpu::CpuBaker::default().bake_with_voxels(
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
    )
}

pub fn open(ray_tracing: bool) -> Result<ModelBaker> {
    let options = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
    let adapter = wgpu::Instance::new(options).request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    });
    let adapter = pollster::block_on(adapter).context("no suitable GPU")?;
    let options = GpuBaker::device_options(&adapter, ray_tracing);
    let (device, queue) = pollster::block_on(adapter.request_device(&options))?;
    let baker = ModelBaker::new(&device, &queue)?;
    let rays = if baker.uses_ray_tracing() {
        "on"
    } else {
        "off"
    };
    println!("  GPU: {}, ray tracing {rays}", adapter.get_info().name);
    Ok(baker)
}
