//! Static lighting geometry and a camera-relative GPU density grid.
//! No geometry here depends on meshlet selection, visibility or model residency.
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use lodlets::{lighting::LightCopy, voxels::Grid};
use std::sync::Arc;
use wgpu::{self as w, BufferUsages as U, util::DeviceExt};

pub use lodlets_wesl::LIGHT_GRID;
const SIDE: u32 = 96;
const COUNT: u32 = SIDE * SIDE * SIDE;

/// Static placements, including casters outside the camera's frustum.
/// Make a new scene when placements change.
#[derive(Default)]
pub struct LightScene(Vec<(Arc<LightCopy>, Vec<Pose>)>);

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Pose {
    world: Mat4,
    size: [f32; 4],
}
impl LightScene {
    /// Add a set of orthogonally scaled instances, in world units. Mirroring is supported.
    pub fn add(
        &mut self,
        copy: Arc<LightCopy>,
        worlds: impl IntoIterator<Item = Mat4>,
    ) -> Result<()> {
        let mut poses = Vec::new();
        for world in worlds {
            let [x, y, z] = [world.x_axis, world.y_axis, world.z_axis].map(|v| v.truncate());
            let s = Vec3::new(x.length(), y.length(), z.length());
            let area = (s.x * s.y + s.y * s.z + s.x * s.z) / 3.;
            ensure!(
                world.is_finite()
                    && world.row(3) == glam::Vec4::W
                    && s.min_element() > 0.
                    && area.is_finite()
                    && x.normalize().dot(y.normalize()).abs() < 0.0001
                    && y.normalize().dot(z.normalize()).abs() < 0.0001
                    && z.normalize().dot(x.normalize()).abs() < 0.0001,
                "light placement needs translation, rotation and nonzero scale"
            );
            poses.push(Pose {
                world,
                size: s.extend(area).to_array(),
            });
        }
        self.0.push((copy, poses));
        Ok(())
    }
}
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Source {
    lower: [f32; 3],
    width: f32,
    dims: [u32; 3],
    count: u32,
    corner: [f32; 3],
    edge: f32,
    side: u32,
    start: u32,
    groups: u32,
    level: u32,
}

struct Upload {
    grid: Grid,
    cells: Option<w::Buffer>,
    count: u32,
}
struct Object {
    fields: Vec<Upload>,
    poses: Vec<Pose>,
}

/// Four 96³ grids with cell widths from `edge` through `8 * edge`.
/// Allocate one per independently moving view. Record updates before sampling.
pub struct LightGrid {
    edge: f32,
    origin: Option<[[f32; 4]; 4]>,
    boxes: w::Buffer,
    density: w::Buffer,
    objects: Vec<Object>,
    merge: w::ComputePipeline,
}

fn upload(d: &w::Device, contents: &[u8], usage: U) -> w::Buffer {
    d.create_buffer_init(&w::util::BufferInitDescriptor {
        label: Some("LODlets light data"),
        contents,
        usage,
    })
}

impl LightGrid {
    /// Upload immutable copies once. The smallest level of each model should be no
    /// coarser than a world cell after scaling. Subdivision is limited to 4 per axis.
    pub fn new(d: &w::Device, scene: &LightScene, edge: f32) -> Result<Self> {
        ensure!(
            edge.is_finite() && (0.00001..=10000.).contains(&edge),
            "invalid light cell width"
        );
        let bytes = u64::from(COUNT) * 16;
        crate::buffer::check(d, bytes)?;
        let mut objects = vec![];
        for (copy, poses) in &scene.0 {
            let mut fields = vec![];
            for f in copy.fields() {
                let data = bytemuck::cast_slice(f.samples());
                if !data.is_empty() {
                    crate::buffer::check(d, data.len() as u64)?;
                }
                fields.push(Upload {
                    grid: f.grid(),
                    count: f.samples().len() as u32,
                    cells: (!data.is_empty()).then(|| upload(d, data, U::STORAGE)),
                });
            }
            objects.push(Object {
                fields,
                poses: poses.clone(),
            });
        }
        let label = Some("LODlets light grid");
        let density = d.create_buffer(&w::BufferDescriptor {
            label,
            size: bytes,
            usage: U::STORAGE | U::COPY_DST,
            mapped_at_creation: false,
        });
        let boxes = d.create_buffer(&w::BufferDescriptor {
            label,
            size: 80,
            usage: U::UNIFORM | U::COPY_DST,
            mapped_at_creation: false,
        });
        let module = d.create_shader_module(w::ShaderModuleDescriptor {
            label,
            source: w::ShaderSource::Wgsl(include_str!("lighting/merge.wgsl").into()),
        });
        let merge = d.create_compute_pipeline(&w::ComputePipelineDescriptor {
            label,
            layout: None,
            module: &module,
            entry_point: Some("merge"),
            compilation_options: Default::default(),
            cache: None,
        });
        Ok(Self {
            edge,
            objects,
            boxes,
            density,
            merge,
            origin: None,
        })
    }

    /// GPU bytes used by the scene data this grid reads to calculate how much light is blocked.
    pub fn source_bytes(&self) -> u64 {
        let fields = self.objects.iter().flat_map(|o| &o.fields);
        fields
            .filter_map(|f| f.cells.as_ref())
            .map(w::Buffer::size)
            .sum()
    }

    /// GPU bytes for the four grids and their positions, excluding [`Self::source_bytes`].
    pub fn grid_bytes(&self) -> u64 {
        self.boxes.size() + self.density.size()
    }

    /// Bind these as group 0, bindings 0 (uniform) and 1 (read-only storage)
    /// in a shader prefixed with [`LIGHT_GRID`].
    pub fn bindings(&self) -> [w::BindGroupEntry<'_>; 2] {
        [
            crate::buffer::whole(&(0, &self.boxes)),
            crate::buffer::whole(&(1, &self.density)),
        ]
    }

    /// Rebuild only the cascades that crossed a snap boundary. Returns their count.
    /// Submit this encoder before using another encoder to update the same grid.
    pub fn update(&mut self, d: &w::Device, enc: &mut w::CommandEncoder, eye: Vec3) -> u32 {
        let next = std::array::from_fn(|i| {
            let h = self.edge * (1u32 << i) as f32;
            let min = ((eye / (h * 12.)).round() * 12. - (SIDE / 2) as f32) * h;
            min.extend(h).to_array()
        });
        if self.origin == Some(next) {
            return 0;
        }
        let mut data = [0u32; 20];
        data[..16].copy_from_slice(bytemuck::cast_slice(&next));
        data[16] = SIDE;
        let u = upload(d, bytemuck::cast_slice(&data), U::COPY_SRC);
        enc.copy_buffer_to_buffer(&u, 0, &self.boxes, 0, 80);
        let mut changed = 0;
        for (level, &row) in next.iter().enumerate() {
            if self.origin.is_some_and(|old| old[level] == row) {
                continue;
            }
            changed += 1;
            let bytes = u64::from(COUNT) * 4;
            enc.clear_buffer(&self.density, level as u64 * bytes, Some(bytes));
            let corner = Vec3::from_slice(&row);
            let h = row[3];
            let mut pass = enc.begin_compute_pass(&w::ComputePassDescriptor {
                label: Some("Merge light copies"),
                ..Default::default()
            });
            pass.set_pipeline(&self.merge);
            for obj in &self.objects {
                let mut batches = vec![Vec::new(); obj.fields.len()];
                for pose in &obj.poses {
                    let max = Vec3::from_slice(&pose.size).max_element();
                    let i = obj
                        .fields
                        .iter()
                        .rposition(|f| f.grid.edge * max <= 1.15 * h)
                        .unwrap_or(0);
                    let g = obj.fields[i].grid;
                    let center = pose.world.transform_point3((g.lower + g.upper()) * 0.5);
                    let extent =
                        glam::Mat3::from_mat4(pose.world).abs() * ((g.upper() - g.lower) * 0.5);
                    if (center + extent).cmpge(corner).all()
                        && (center - extent).cmplt(corner + h * SIDE as f32).all()
                    {
                        batches[i].push(*pose);
                    }
                }
                for (field, batch) in obj.fields.iter().zip(batches) {
                    let Some(cells) = &field.cells else { continue };
                    if batch.is_empty() {
                        continue;
                    }
                    let groups = field.count.div_ceil(64);
                    let x = groups.min(65535);
                    let g = field.grid;
                    let src = Source {
                        lower: g.lower.to_array(),
                        width: g.edge,
                        dims: g.dims.to_array(),
                        count: field.count,
                        corner: corner.to_array(),
                        edge: h,
                        side: SIDE,
                        start: 0,
                        groups: x,
                        level: level as u32,
                    };
                    let u = upload(d, bytemuck::bytes_of(&src), U::UNIFORM);
                    for slice in batch.chunks(65535) {
                        let poses = upload(d, bytemuck::cast_slice(slice), U::STORAGE);
                        let group = d.create_bind_group(&w::BindGroupDescriptor {
                            label: None,
                            layout: &self.merge.get_bind_group_layout(0),
                            entries: &[(0, &u), (1, cells), (2, &poses), (3, &self.density)]
                                .map(|entry| crate::buffer::whole(&entry)),
                        });
                        pass.set_bind_group(0, &group, &[]);
                        pass.dispatch_workgroups(x, slice.len() as u32, groups.div_ceil(x));
                    }
                }
            }
        }
        self.origin = Some(next);
        changed
    }
}

/// Trace finite rays in one dispatch. Each input is [origin.xyz, distance,
/// unit direction.xyz, cone spread]. Submit, poll, then read pairs of f32
/// (transmission and distance at half light) with [`crate::readback::Readback::take`].
/// For per-frame use, include [`LIGHT_GRID`] in your own pipeline instead.
pub fn trace(
    d: &w::Device,
    enc: &mut w::CommandEncoder,
    grid: &LightGrid,
    rays: &[[f32; 8]],
) -> Result<crate::readback::Readback> {
    ensure!(
        !rays.is_empty() && rays.len() <= 65535 * 64,
        "invalid light query count"
    );
    let label = Some("LODlets reference rays");
    let src = format!(
        "{LIGHT_GRID}\n{}",
        r#"
        @group(0) @binding(2) var<storage,read> rays:array<vec4f>;
        @group(0) @binding(3) var<storage,read_write> result:array<vec2f>;
        @compute @workgroup_size(64)
        fn query(@builtin(global_invocation_id) id:vec3u){
            if id.x>=arrayLength(&result) {return;}
            let a=rays[id.x*2u];
            let b=rays[id.x*2u+1u];
            let hit=light_path(a.xyz,b.xyz,a.w,b.w);
            result[id.x]=vec2f(hit.transmission,hit.half_distance);
        }"#
    );
    let module = d.create_shader_module(w::ShaderModuleDescriptor {
        label,
        source: w::ShaderSource::Wgsl(src.into()),
    });
    let p = d.create_compute_pipeline(&w::ComputePipelineDescriptor {
        label,
        layout: None,
        module: &module,
        entry_point: Some("query"),
        compilation_options: Default::default(),
        cache: None,
    });
    crate::buffer::check(d, std::mem::size_of_val(rays) as u64)?;
    let buf = upload(d, bytemuck::cast_slice(rays), U::STORAGE);
    let out = d.create_buffer(&w::BufferDescriptor {
        label,
        size: rays.len() as u64 * 8,
        usage: U::STORAGE | U::COPY_SRC,
        mapped_at_creation: false,
    });
    let [a, b] = grid.bindings();
    let g = d.create_bind_group(&w::BindGroupDescriptor {
        label,
        layout: &p.get_bind_group_layout(0),
        entries: &[
            a,
            b,
            crate::buffer::whole(&(2, &buf)),
            crate::buffer::whole(&(3, &out)),
        ],
    });
    let mut pass = enc.begin_compute_pass(&w::ComputePassDescriptor {
        label,
        ..Default::default()
    });
    pass.set_pipeline(&p);
    pass.set_bind_group(0, &g, &[]);
    pass.dispatch_workgroups((rays.len() as u32).div_ceil(64), 1, 1);
    drop(pass);
    Ok(crate::readback::Readback::record(d, enc, &out))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires a GPU"]
    fn moving_light_grid() {
        use lodlets::lighting::{Field, Sample};
        let instance =
            w::Instance::new(w::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(w::util::initialize_adapter_from_env_or_default(
            &instance, None,
        ))
        .unwrap();
        let (d, q) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        let cell = Sample {
            index: 0,
            depth: 2.,
        };
        let grid = Grid {
            lower: Vec3::ZERO,
            edge: 1.,
            dims: glam::UVec3::splat(4),
        };
        let copy = Arc::new(LightCopy::new(vec![Field::new(grid, vec![cell]).unwrap()]).unwrap());
        let mut scene = LightScene::default();
        assert!(scene.add(copy.clone(), [Mat4::ZERO]).is_err());
        scene
            .add(
                copy,
                [Mat4::IDENTITY, Mat4::from_translation(Vec3::X * 1024.)],
            )
            .unwrap();
        let mut grid = LightGrid::new(&d, &scene, 1.).unwrap();
        for (x, n) in [(0., 4), (1., 0), (7., 1), (12., 1), (1024., 4)] {
            let mut enc = d.create_command_encoder(&Default::default());
            assert_eq!(grid.update(&d, &mut enc, Vec3::X * x), n);
            let start = if x > 100. { 1022. } else { -2. };
            let read = trace(
                &d,
                &mut enc,
                &grid,
                &[
                    [start, 0.5, 0.5, 6., 1., 0., 0., 0.],
                    [start, 0.5, 0.5, 1., 1., 0., 0., 0.],
                ],
            )
            .unwrap();
            let id = q.submit([enc.finish()]).unwrap();
            crate::readback::wait_for(&d, &id).unwrap();
            let got = read.wait::<[f32; 2]>().unwrap();
            assert!(
                (got[0][0] - (-2f32).exp()).abs() < 0.001 && got[0][1] == 2.5,
                "{got:?}"
            );
            assert_eq!(got[1], [1., 1.]);
        }
    }
}
