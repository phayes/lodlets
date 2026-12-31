//! Explore the same placements and rules that feed ModelPlan.
use bevy::prelude::*;
use lodlets::{Assignment, ModelConfig, ModelScene, SourceModel};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Grouping {
    #[default]
    Material,
    Object,
    Mesh,
    Part,
    Rule,
}

#[derive(Default)]
pub struct Index {
    pub by: Grouping,
    pub groups: Vec<Group>,
    pub membership: Vec<usize>,
    pub matches: Vec<usize>,
    pub defaults: usize,
    pub missing: usize,
    pub triangles: u64,
}

pub struct Group {
    pub label: String,
    pub ids: Vec<usize>,
    pub triangles: u64,
}

impl Index {
    pub fn build(scene: &ModelScene, recipe: &ModelConfig, by: Grouping) -> Self {
        let rules = recipe.rules();
        let mut index = Self {
            by,
            matches: vec![0; recipe.parts.len()],
            ..default()
        };
        let mut indices = HashMap::new();
        for (id, p) in scene.placements.iter().enumerate() {
            let surface = &scene.surfaces[p.surface];
            let mat = &scene.materials[surface.material];
            let rule = rules.resolve(scene, id);
            match rule {
                Assignment::Rule { key, .. } => {
                    index.matches[recipe.parts.get_index_of(key).unwrap()] += 1
                }
                Assignment::Defaults => index.defaults += 1,
                Assignment::Missing { .. } => index.missing += 1,
            }
            let name = |s: &Option<String>, kind, i| {
                s.clone().unwrap_or_else(|| format!("{kind} {}", i + 1))
            };
            let label = match by {
                Grouping::Material => name(&mat.name, "Material", surface.material),
                Grouping::Object => name(&p.node_name, "Node", p.node),
                Grouping::Mesh => name(&surface.name, "Surface", p.surface),
                Grouping::Part => explicit(scene, id)
                    .cloned()
                    .unwrap_or_else(|| "No bake_part".into()),
                Grouping::Rule => match rule {
                    Assignment::Rule { key, .. } => key.into(),
                    Assignment::Missing { value, .. } => format!("Missing · {value}"),
                    Assignment::Defaults => "Defaults".into(),
                },
            };
            let slot = *indices.entry(label.clone()).or_insert_with(|| {
                index.groups.push(Group {
                    label,
                    ids: vec![],
                    triangles: 0,
                });
                index.groups.len() - 1
            });
            let count = u64::from(surface.triangles);
            index.membership.push(slot);
            index.groups[slot].ids.push(id);
            index.groups[slot].triangles += count;
            index.triangles += count;
        }
        index
    }
}

pub fn explicit(scene: &ModelScene, id: usize) -> Option<&String> {
    let p = &scene.placements[id];
    let mesh = &scene.surfaces[p.surface];
    let mat = &scene.materials[mesh.material];
    [
        &p.node_part,
        &mesh.part_name,
        &mesh.mesh_part,
        &mat.part_name,
    ]
    .into_iter()
    .flatten()
    .next()
}

/// Suggest a rule for numbered copies or a shared suffix.
pub fn suggestions(value: &str) -> Vec<String> {
    let mut names = vec![value.to_owned()];
    if let Some((stem, number)) = value.rsplit_once('.')
        && !number.is_empty()
        && number.bytes().all(|b| b.is_ascii_digit())
    {
        names.push(format!("{stem}.*"));
    }
    if let Some((_, suffix)) = value.rsplit_once('_')
        && !suffix.is_empty()
    {
        names.push(format!("*_{suffix}"));
    }
    names
}

pub fn swatch(group: usize) -> [u8; 3] {
    let hue = (group as f32 * 137.508 + 162.) % 360.;
    let color = Srgba::from(Hsla::new(hue, 0.65, 0.62, 1.));
    color.to_u8_array_no_alpha()
}

pub fn bounds(scene: &ModelScene, include: impl Fn(usize) -> bool) -> Option<(Vec3, Vec3)> {
    let mut lo = Vec3::INFINITY;
    let mut hi = Vec3::NEG_INFINITY;
    for (id, place) in scene.placements.iter().enumerate() {
        if !include(id) {
            continue;
        }
        let (a, b) = scene.surfaces[place.surface].bounds;
        let middle = place.transform.transform_point3((a + b) * 0.5);
        let half = Mat3::from_mat4(place.transform).abs() * ((b - a) * 0.5);
        lo = lo.min(middle - half);
        hi = hi.max(middle + half);
    }
    lo.is_finite().then_some((lo, hi))
}

/// Raycast only on a click. The local ray retains the parameter of the world
/// ray so the closest hit wins even across differently scaled instances.
pub fn pick(
    model: &SourceModel,
    eye: Vec3,
    ray: Vec3,
    plain: bool,
    visible: impl Fn(usize) -> bool,
) -> Option<usize> {
    let mut nearest = f32::INFINITY;
    let mut result = None;
    for (id, p) in model.scene.placements.iter().enumerate() {
        if !visible(id) {
            continue;
        }
        let inv = p.transform.inverse();
        let origin = inv.transform_point3(eye);
        let direction = inv.transform_vector3(ray);
        let surface = &model.scene.surfaces[p.surface];
        let (lo, hi) = surface.bounds;
        let (a, b) = ((lo - origin) / direction, (hi - origin) / direction);
        if a.min(b).max_element().max(0.) > a.max(b).min_element().min(nearest) {
            continue;
        }
        let mat = &model.scene.materials[surface.material];
        let mesh = &model.meshes[p.surface];
        for face in &mesh.faces {
            let [a, b, c] = face.map(|i| &mesh.vertices[i as usize]);
            let (u, v) = (b.position - a.position, c.position - a.position);
            let h = direction.cross(v);
            let det = u.dot(h);
            if det == 0. || (det < 0. && !plain && !mat.double_sided) {
                continue;
            }
            let w = origin - a.position;
            let q = w.cross(u);
            let x = w.dot(h) / det;
            let y = direction.dot(q) / det;
            let t = v.dot(q) / det;
            if !(x >= 0. && y >= 0. && x + y <= 1. && t > 0. && t < nearest) {
                continue;
            }
            if !plain && let Some(cut) = mat.cutoff {
                let mut alpha = mat.color.w;
                if let Some(texture) = mat.color_texture {
                    let image = &model.images[texture];
                    let uv = (1. - x - y) * a.uv + x * b.uv + y * c.uv;
                    let pixel = |i: usize, size: u32| {
                        let px = (uv[i] * size as f32).floor() as i32;
                        mat.wrap[i].index(px, size as i32) as usize
                    };
                    let at = pixel(1, image.height) * image.width as usize + pixel(0, image.width);
                    alpha *= image.rgba[at * 4 + 3] as f32 / 255.;
                }
                if alpha < cut {
                    continue;
                }
            }
            result = Some(id);
            nearest = t;
        }
    }
    result
}
