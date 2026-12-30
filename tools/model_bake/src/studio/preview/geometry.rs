//! Convert the baker's glTF input directly, including tints and mirrored instances.
use super::*;
use crate::studio::document::Original;
use bevy::{
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    material::OpaqueRendererMethod,
    mesh::Indices,
};
use lodlets::Wrap;

pub(super) fn spawn(
    original: &Original,
    root: Transform,
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    images: &mut Assets<Image>,
    materials: &mut Assets<StandardMaterial>,
) {
    let model = &original.model;
    let mut geometry = HashMap::new();
    let mut looks = HashMap::new();
    let mut textures = HashMap::new();
    for (id, p) in model.scene.placements.iter().enumerate() {
        let index = model.scene.surfaces[p.surface].material;
        let mat = &model.scene.materials[index];
        let tint = p.color.unwrap_or(Vec3::ONE);
        let handle = looks
            .entry((index, tint.to_array().map(f32::to_bits)))
            .or_insert_with(|| {
                let mut own = bevy_lodlets::surface_material(mat, |i| {
                    let key = (i, mat.wrap.map(|v| v as u32), mat.smooth);
                    textures
                        .entry(key)
                        .or_insert_with(|| images.add(texture(&model.images[i], mat)))
                        .clone()
                });
                let [r, g, b] = (mat.color.truncate() * tint).to_array();
                own.base_color = Color::linear_rgba(r, g, b, mat.color.w);
                if let Some(glass) = original.glass.get(&index) {
                    own.opaque_render_method = OpaqueRendererMethod::Forward;
                    own.specular_transmission = glass.transmission;
                    own.ior = glass.ior;
                    // Bevy scales local thickness with the mesh. Attenuation distance
                    // is in world units, so only apply Studio's uniform scene scale.
                    own.thickness = glass.thickness;
                    own.attenuation_distance = glass.attenuation_distance * root.scale.x;
                    let [r, g, b] = glass.attenuation_color;
                    own.attenuation_color = Color::linear_rgb(r, g, b);
                }
                materials.add(own)
            });
        // Bevy transforms cannot represent shear. Keep the linear part of such
        // instances in the vertex data. Ordinary copies share a single mesh.
        let tr = Transform::from_matrix(p.transform);
        let (tr, basis) =
            if tr.to_matrix().abs_diff_eq(p.transform, 1e-5) && p.transform.determinant() > 0. {
                (tr, Mat3::IDENTITY)
            } else {
                (
                    Transform::from_translation(p.transform.w_axis.truncate()),
                    Mat3::from_mat4(p.transform),
                )
            };
        let key = (p.surface, basis.to_cols_array().map(f32::to_bits));
        let (surface, plain) = geometry.entry(key).or_insert_with(|| {
            let src = &model.meshes[p.surface];
            let mut mesh = triangles(src, basis, mat.has_tangents());
            if src.colors.is_empty() {
                let shared = meshes.add(mesh);
                (shared.clone(), shared)
            } else {
                let full = meshes.add(mesh.clone());
                mesh.remove_attribute(Mesh::ATTRIBUTE_COLOR);
                (full, meshes.add(mesh))
            }
        });
        commands.spawn((
            Piece {
                id,
                original: handle.clone(),
                surface: surface.clone(),
                plain: plain.clone(),
            },
            Mesh3d(surface.clone()),
            MeshMaterial3d(handle.clone()),
            root.mul_transform(tr),
        ));
    }
}

fn triangles(src: &lodlets::Mesh, basis: Mat3, tangents: bool) -> Mesh {
    let mut mesh = Mesh::new(
        wgpu::PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    );
    let reflected = basis.determinant() < 0.;
    let normal = basis.inverse().transpose();
    let positions: Vec<_> = src
        .vertices
        .iter()
        .map(|v| (basis * v.position).to_array())
        .collect();
    let normals: Vec<_> = src
        .vertices
        .iter()
        .map(|v| (normal * v.normal).normalize_or_zero().to_array())
        .collect();
    let uv: Vec<_> = src.vertices.iter().map(|v| v.uv.to_array()).collect();
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uv);
    if tangents {
        let values: Vec<_> = src
            .vertices
            .iter()
            .map(|v| {
                let tangent = (basis * v.tangent.truncate()).normalize_or_zero();
                tangent
                    .extend(if reflected { -v.tangent.w } else { v.tangent.w })
                    .to_array()
            })
            .collect();
        mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, values);
    }
    if !src.colors.is_empty() {
        let colors: Vec<_> = src.colors.iter().map(|c| c.extend(1.).to_array()).collect();
        mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    }
    let mut indices = src.faces.as_flattened().to_vec();
    if reflected {
        for triangle in indices.as_chunks_mut::<3>().0 {
            triangle.swap(0, 2);
        }
    }
    mesh.insert_indices(Indices::U32(indices));
    if src.vertices.iter().any(|v| v.normal == Vec3::ZERO) {
        mesh.duplicate_vertices();
        mesh.compute_flat_normals();
    }
    mesh
}

fn texture(src: &lodlets::Image, mat: &lodlets::Material) -> Image {
    let format = if src.srgb {
        wgpu::TextureFormat::Rgba8UnormSrgb
    } else {
        wgpu::TextureFormat::Rgba8Unorm
    };
    let mut image = Image::new(
        wgpu::Extent3d {
            width: src.width,
            height: src.height,
            depth_or_array_layers: 1,
        },
        wgpu::TextureDimension::D2,
        src.rgba.clone(),
        format,
        RenderAssetUsages::RENDER_WORLD,
    );
    let [u, v] = mat.wrap.map(|wrap| match wrap {
        Wrap::Repeat => ImageAddressMode::Repeat,
        Wrap::Clamp => ImageAddressMode::ClampToEdge,
        Wrap::Mirror => ImageAddressMode::MirrorRepeat,
    });
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: u,
        address_mode_v: v,
        mag_filter: if mat.smooth {
            ImageFilterMode::Linear
        } else {
            ImageFilterMode::Nearest
        },
        min_filter: ImageFilterMode::Linear,
        ..default()
    });
    image
}
