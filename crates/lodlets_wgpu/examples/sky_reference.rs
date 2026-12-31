//! Compare GPU visibility with exact triangle hits for two isolated RAMI trees.
use anyhow::Result;
use glam::{Mat4, Vec3};
use lodlets::{ModelConfig, SourceModel, lighting::LightCopy};
use lodlets_wgpu::{
    lighting::{LightGrid, LightScene, trace},
    readback,
};
use std::{path::PathBuf, sync::Arc};
use voxlets_reference::{ray::Ray, tree};
use wgpu as w;

fn main() -> Result<()> {
    let root = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .unwrap_or_else(|| "assets/local/rami".into()),
    );
    let instance = w::Instance::new(w::InstanceDescriptor::new_without_display_handle_from_env());
    let a = pollster::block_on(w::util::initialize_adapter_from_env_or_default(
        &instance, None,
    ))?;
    let (d, q) = pollster::block_on(a.request_device(&Default::default()))?;
    const N: usize = 1024;
    for file in ["TICO5.glb", "PISY5.glb"] {
        let path = root.join(file);
        let exact = tree::load(&std::fs::read(&path)?, true)?;
        let b = exact.bounds().unwrap();
        let config = ModelConfig::default();
        let model = SourceModel::load(&path, &config)?;
        let mut scene = LightScene::default();
        scene.add(
            Arc::new(LightCopy::bake(&model, &config, 0.25, 3)?),
            [Mat4::IDENTITY],
        )?;
        let mut rays = vec![];
        let mut truth = vec![];
        let center = ((b.min + b.max) * 0.5).as_vec3();
        let radius = (b.max.x - b.min.x) as f32 * 0.5;
        for i in 0..24 {
            let angle = 2.3999631 * i as f32;
            let offset =
                Vec3::new(angle.cos(), 0., angle.sin()) * (radius * ((i % 6) as f32 + 1.) / 5.);
            let o = Vec3::new(center.x, b.min.y as f32 + 1., center.z) + offset;
            let mut visible = 0;
            for j in 0..N {
                let y = (j as f32 + 0.5) / N as f32;
                let r = (1. - y * y).sqrt();
                let a = 2.3999631 * j as f32;
                let dir = Vec3::new(a.cos() * r, y, a.sin() * r);
                let ray = Ray {
                    origin: o.as_dvec3(),
                    direction: dir.as_dvec3(),
                    far: 64.,
                };
                visible += usize::from(exact.first_hit(ray, |_, _| true).is_none());
                rays.push([o.x, o.y, o.z, 64., dir.x, dir.y, dir.z, 0.]);
            }
            truth.push(visible as f32 / N as f32);
        }
        for h in [0.25, 0.5, 1.] {
            let mut grid = LightGrid::new(&d, &scene, h)?;
            let mut enc = d.create_command_encoder(&Default::default());
            grid.update(&d, &mut enc, center);
            let r = trace(&d, &mut enc, &grid, &rays)?;
            let id = q.submit([enc.finish()]).unwrap();
            readback::wait_for(&d, &id)?;
            let data = r.wait::<[f32; 2]>()?;
            let values: Vec<_> = data
                .as_chunks::<N>()
                .0
                .iter()
                .map(|row| row.iter().map(|p| p[0]).sum::<f32>() / N as f32)
                .collect();
            let avg = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
            let error = values
                .iter()
                .zip(&truth)
                .map(|(a, b)| (a - b).abs())
                .collect::<Vec<_>>();
            println!(
                "{file} edge {h} exact {:.4} grid {:.4} MAE {:.4} max {:.4}",
                avg(&truth),
                avg(&values),
                avg(&error),
                error.iter().copied().fold(0f32, f32::max)
            );
        }
    }
    Ok(())
}
