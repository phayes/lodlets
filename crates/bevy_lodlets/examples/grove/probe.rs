//! Read the visible cell hashes without post-processing or blending neighbouring pixels.
use super::*;
use bevy::{
    core_pipeline::{Core3d, Core3dSystems, prepass::ViewPrepassTextures},
    render::renderer::{RenderContext, ViewQuery},
};
use wgpu as w;
#[derive(Resource)]
pub struct Keys {
    pipeline: w::ComputePipeline,
    output: w::Buffer,
    read: w::Buffer,
}
impl Keys {
    pub fn install(app: &mut App, d: &w::Device) {
        let label = Some("Grove ray study");
        let buffer = |usage| {
            d.create_buffer(&w::BufferDescriptor {
                label,
                usage,
                size: u64::from(WIDTH * HEIGHT) * 8,
                mapped_at_creation: false,
            })
        };
        let module = d.create_shader_module(w::ShaderModuleDescriptor {
            label,
            source: w::ShaderSource::Wgsl(
                r#"
                @group(0) @binding(0) var surface:texture_2d<u32>;
                @group(0) @binding(1) var<storage,read_write> keys:array<vec2u>;
                @group(0) @binding(2) var motion:texture_2d<f32>;
                @compute @workgroup_size(8,8)
                fn main(@builtin(global_invocation_id) id:vec3u) {
                    let size=textureDimensions(surface);
                    if any(id.xy>=size) {return;}
                    let v=textureLoad(motion,vec2i(id.xy),0).xy;
                    let old=vec2i(id.xy)-vec2i(round(v*vec2f(size)));
                    let ok=all(old>=vec2i(0)) && all(old<vec2i(size));
                    let src=select(0xffffffffu,u32(old.y)*size.x+u32(old.x),ok);
                    keys[id.y*size.x+id.x]=vec2u(textureLoad(surface,vec2i(id.xy),0).x,src);
                }"#
                .into(),
            ),
        });
        let pipeline = d.create_compute_pipeline(&w::ComputePipelineDescriptor {
            label,
            layout: None,
            module: &module,
            entry_point: None,
            compilation_options: default(),
            cache: None,
        });
        let output = buffer(w::BufferUsages::STORAGE | w::BufferUsages::COPY_SRC);
        let read = buffer(w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ);
        app.sub_app_mut(RenderApp)
            .insert_resource(Self {
                pipeline,
                output,
                read,
            })
            .add_systems(Core3d, record.after(Core3dSystems::MainPass));
    }
    pub fn read(app: &App, d: &w::Device) -> Result<Vec<u32>> {
        let keys = app.sub_app(RenderApp).world().resource::<Keys>();
        let bytes = measure::read(d, &keys.read)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_ne_bytes)
            .collect())
    }
}
fn record(
    keys: Res<Keys>,
    view: ViewQuery<&ViewPrepassTextures>,
    device: Res<RenderDevice>,
    mut context: RenderContext,
) {
    let view = view.into_inner();
    let (Some(source), Some(motion)) = (view.deferred_view(), view.motion_vectors_view()) else {
        return;
    };
    let group = device
        .wgpu_device()
        .create_bind_group(&w::BindGroupDescriptor {
            label: None,
            layout: &keys.pipeline.get_bind_group_layout(0),
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: w::BindingResource::TextureView(source),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: keys.output.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 2,
                    resource: w::BindingResource::TextureView(motion),
                },
            ],
        });
    let encoder = context.command_encoder();
    let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor::default());
    pass.set_pipeline(&keys.pipeline);
    pass.set_bind_group(0, &group, &[]);
    pass.dispatch_workgroups(WIDTH.div_ceil(8), HEIGHT.div_ceil(8), 1);
    drop(pass);
    encoder.copy_buffer_to_buffer(&keys.output, 0, &keys.read, 0, keys.read.size());
}

pub fn compare(app: &mut App, camera: Entity, d: &w::Device) -> Result<()> {
    wait_for_models(app)?;
    Keys::install(app, d);
    for (label, dx, angle) in [
        ("stationary", 0., 0.),
        ("walk", 0.025, 0.),
        ("turn", 0., 0.006),
    ] {
        let mut matched = 0_u64;
        let mut corrected = 0_u64;
        let mut hits = 0_u64;
        let mut last: Vec<u32> = vec![];
        for i in 0..17 {
            let t = i as f32;
            app.world_mut().entity_mut(camera).insert(
                Transform::from_xyz(dx * t, 0., 0.).with_rotation(Quat::from_rotation_y(angle * t)),
            );
            app.update();
            let keys = Keys::read(app, d)?;
            for (&[now, src], &[old, _]) in
                keys.as_chunks::<2>().0.iter().zip(last.as_chunks::<2>().0)
            {
                if now != 0 {
                    hits += 1;
                    matched += u64::from(now == old);
                    corrected +=
                        u64::from(src != u32::MAX && last.get(src as usize * 2) == Some(&now));
                }
            }
            last = keys;
        }
        ensure!(hits > 0, "no hits in {label}");
        println!(
            "{label}: {matched}/{hits} matching cells ({:.2}%), {corrected} after reprojection ({:.2}%)",
            100. * matched as f64 / hits as f64,
            100. * corrected as f64 / hits as f64
        );
    }
    Ok(())
}
