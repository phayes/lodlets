//! Shows which recipe rules apply to the model and why.
use super::{Assignment, PartOrigin, PartRules};
use crate::ModelScene;
use glam::{BVec3, Vec3};
use indexmap::{IndexMap, IndexSet};
use std::collections::{BTreeMap, BTreeSet};

/// Maximum number of object names to list before summarizing the rest.
const SHOWN: usize = 3;

/// One row groups copies of a surface that share the same rule and reason.
#[derive(Default)]
struct Line<'a> {
    /// Distinct object names in the order they appear in the scene.
    objects: IndexSet<&'a str>,
    /// Number of copies with no object name.
    unnamed: usize,
    /// Values of the `bake_part` property that chose the rule. While a part has this property,
    /// its object, mesh and material names can't select a rule.
    properties: BTreeSet<&'a str>,
    /// Total copies, including those with repeated or missing names.
    placements: usize,
    /// Longest side of any one copy's bounding box in scene coordinates.
    across: f32,
}

impl PartRules<'_> {
    /// Shows the model's size, object names, meshes and materials. Each row explains
    /// which part rule applies or why none does. Unused rules appear at the end.
    ///
    /// Use this to check names even when [`ModelPlan::new`](super::ModelPlan::new) fails,
    /// for example when the recipe omits a required voxel size.
    ///
    /// Numbered copies may appear as a pattern such as `Leaf.*`. Other long lists show
    /// only the first few names. Quotes and special characters in names are escaped.
    ///
    /// Panics if a placement refers to a missing surface or its material is missing.
    pub fn describe(&self, scene: &ModelScene) -> String {
        // Separate copies when one matches by object name and another by material name.
        let mut lines = IndexMap::<_, Line>::new();
        let (mut low, mut high) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        for (id, placement) in scene.placements.iter().enumerate() {
            let rule = self.resolve(scene, id);
            let line = lines.entry((placement.surface, reason(rule))).or_default();
            let (from, to) = bounds(scene, id);
            (low, high) = (low.min(from), high.max(to));
            line.across = line.across.max((to - from).max_element());
            line.placements += 1;
            line.properties.extend(property(rule));
            match placement.node_name.as_deref() {
                Some(name) => _ = line.objects.insert(name),
                None => line.unnamed += 1,
            }
        }

        // Mark names shared by several rows with `None` so a pattern cannot include them.
        let mut owners = BTreeMap::<&str, Option<usize>>::new();
        for (i, ((surface, _), line)) in lines.iter().enumerate() {
            let surface = &scene.surfaces[*surface];
            let material = &scene.materials[surface.material];
            let shared = [surface.name.as_deref(), material.name.as_deref()];
            let names = line.objects.iter().chain(&line.properties).copied();
            for name in names.chain(shared.into_iter().flatten()) {
                let owner = owners.entry(name).or_insert(Some(i));
                if *owner != Some(i) {
                    *owner = None;
                }
            }
        }

        let mut text = String::new();
        if !lines.is_empty() {
            let size = high - low;
            text += &format!(
                "  size from bounding boxes: x {:.3}, y {:.3}, z {:.3}\n",
                size.x, size.y, size.z
            );
        }
        for (i, ((surface, reason), line)) in lines.iter().enumerate() {
            let surface = &scene.surfaces[*surface];
            let material = &scene.materials[surface.material];
            let sides = if material.double_sided { "two" } else { "one" };
            let holes = material.cutoff.map_or("", |_| ", with cutouts");
            let plural = if line.placements == 1 { "" } else { "s" };
            text += &format!(
                "  object {}  mesh {}  material {} ({sides}-sided{holes})  \
                 {} placement{plural} up to {:.3} across  {} triangles  {reason}\n",
                line.names(|name| owners[name] == Some(i), &owners),
                quoted(surface.name.as_deref()),
                quoted(material.name.as_deref()),
                line.placements,
                line.across,
                u64::from(surface.triangles) * line.placements as u64,
            );
        }
        text + &self.unused(scene)
    }

    /// Lists part and material rules that never win, including those overridden by other rules.
    fn unused(&self, scene: &ModelScene) -> String {
        let ids = 0..scene.placements.len();
        let parts: BTreeSet<_> = ids.filter_map(|id| self.resolve(scene, id).key()).collect();
        let materials = scene.materials.iter();
        let materials: BTreeSet<_> = materials
            .filter_map(|m| self.config.material_rule(m.name.as_deref()))
            .map(|(key, _)| key)
            .collect();

        let mut text = String::new();
        for (section, keys, used) in [
            ("parts", self.config.parts.keys().collect::<Vec<_>>(), parts),
            (
                "materials",
                self.config.materials.keys().collect(),
                materials,
            ),
        ] {
            let unused = keys.iter().filter(|key| !used.contains(key.as_str()));
            let unused: Vec<_> = unused.map(|key| format!("{key:?}")).collect();
            if !unused.is_empty() {
                text += &format!(
                    "  rules under {section} that apply to nothing: {}\n",
                    unused.join(", ")
                );
            }
        }
        text
    }
}

impl Line<'_> {
    /// Summarizes object names as a pattern or a short list.
    /// Pass all object, mesh and material names and `bake_part` values in `all`. Use `own` to test whether
    /// a name appears only on this row.
    fn names(&self, own: impl Fn(&str) -> bool, all: &BTreeMap<&str, Option<usize>>) -> String {
        let Some(first) = self.objects.first() else {
            return quoted(None);
        };
        let stem = |name: &str| name.trim_end_matches(|c: char| c.is_ascii_digit()).len();
        let prefix = &first[..stem(first)];
        let numbered = |name: &&str| name.len() > prefix.len() && &name[..stem(name)] == prefix;

        // Try `Tree*` first, then `Tree[0-9]*` if another row has a name like `TreeTop`.
        let named = self.unnamed == 0 && self.properties.is_empty();
        if named && self.objects.len() > 1 && self.objects.iter().all(numbered) {
            let prefix = glob::Pattern::escape(prefix);
            for pattern in [format!("{prefix}*"), format!("{prefix}[0-9]*")] {
                let glob = glob::Pattern::new(&pattern).unwrap();
                // A name can also be spelled exactly like the pattern, which would select it.
                let selects = |name: &str| glob.matches(name) || name == pattern;
                if all.keys().all(|name| !selects(name) || own(name)) {
                    return format!("{pattern:?}");
                }
            }
        }

        let shown = self.objects.iter().take(SHOWN);
        let mut names: Vec<_> = shown.map(|name| format!("{name:?}")).collect();
        match self.objects.len().saturating_sub(SHOWN) {
            0 => {}
            1 => names.push("1 other name".into()),
            more => names.push(format!("{more} other names")),
        }
        if self.unnamed > 0 {
            names.push(format!("{} without a name", self.unnamed));
        }
        names.join(", ")
    }
}

/// Explains what selected the rule, flags an unknown `bake_part`, or reports defaults.
fn reason(rule: Assignment) -> String {
    match rule {
        Assignment::Rule { key, origin, .. } => format!("rule {key:?} from {origin}"),
        Assignment::Missing { value, origin } => {
            format!("no rule for bake_part {value:?} from {origin}")
        }
        Assignment::Defaults => "no rule, so defaults".into(),
    }
}

/// Returns the `bake_part` value that decided the rule, or `None` if a name or the defaults did.
fn property(rule: Assignment<'_>) -> Option<&str> {
    let (Assignment::Rule { value, origin, .. } | Assignment::Missing { value, origin }) = rule
    else {
        return None;
    };
    use PartOrigin::{Material, Mesh, Object, Primitive};
    matches!(origin, Object | Primitive | Mesh | Material).then_some(value)
}

fn quoted(name: Option<&str>) -> String {
    name.map_or("without a name".into(), |name| format!("{name:?}"))
}

/// Returns the lower and upper corners of the box enclosing placement `id` along the scene axes.
fn bounds(scene: &ModelScene, id: usize) -> (Vec3, Vec3) {
    let placement = &scene.placements[id];
    let (from, to) = scene.surfaces[placement.surface].bounds;
    let (mut low, mut high) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    for corner in 0..8 {
        let upper = BVec3::new(corner & 1 != 0, corner & 2 != 0, corner & 4 != 0);
        let point = placement
            .transform
            .transform_point3(Vec3::select(upper, to, from));
        (low, high) = (low.min(point), high.max(point));
    }
    (low, high)
}

#[cfg(all(test, feature = "import"))]
mod tests {
    use crate::{Material, ModelConfig, ModelScene, Placement, Surface};
    use glam::{Mat4, Vec3};

    /// Pass a mesh name, material name and list of object names per mesh. An empty name
    /// stands for an unnamed object.
    fn scene(meshes: &[(&str, &str, &[&str])]) -> ModelScene {
        let mut scene = ModelScene::default();
        for (surface, (mesh, material, objects)) in meshes.iter().enumerate() {
            scene.materials.push(Material {
                name: Some((*material).into()),
                ..Default::default()
            });
            scene.surfaces.push(Surface {
                name: Some((*mesh).into()),
                part_name: None,
                mesh_part: None,
                material: surface,
                vertex_colors: false,
                triangles: 2,
                bounds: (Vec3::ZERO, Vec3::new(1., 2., 0.)),
            });
            for name in *objects {
                let x = scene.placements.len() as f32;
                scene.placements.push(Placement {
                    surface,
                    transform: Mat4::from_translation(Vec3::X * x),
                    color: None,
                    node: 0,
                    node_name: (!name.is_empty()).then(|| (*name).into()),
                    node_part: None,
                });
            }
        }
        scene
    }

    fn describe(scene: &ModelScene, recipe: &str) -> Vec<String> {
        let recipe = ModelConfig::from_yaml(recipe).unwrap();
        let text = recipe.rules().describe(scene);
        text.lines().map(|line| line.trim().into()).collect()
    }

    /// Extracts the object names or pattern from each row for comparison.
    fn objects(scene: &ModelScene, recipe: &str) -> Vec<String> {
        let lines = describe(scene, recipe);
        let names = lines.iter().filter_map(|l| l.strip_prefix("object "));
        names
            .map(|l| l.split("  mesh").next().unwrap().into())
            .collect()
    }

    #[test]
    fn lines_show_sizes_rules_and_unused_rules() {
        let mut model = scene(&[
            ("Leaf", "Green", &["Leaf.001", "Leaf.002"]),
            ("Trunk", "Bark", &[""]),
            ("Stone", "Grey", &["Rock"]),
        ]);
        model.materials[0].double_sided = true;
        model.materials[0].cutoff = Some(0.5);
        model.placements[3].node_part = Some("Pebble".into());
        let recipe = "
parts:
  Leaf.*: {}
  Bark: {}
  Twig: {}
materials:
  Green: { priority: 2 }
  Glass: { priority: 2 }";
        assert_eq!(
            describe(&model, recipe),
            [
                "size from bounding boxes: x 4.000, y 2.000, z 0.000",
                "object \"Leaf.*\"  mesh \"Leaf\"  material \"Green\" (two-sided, with cutouts)  \
                 2 placements up to 2.000 across  4 triangles  rule \"Leaf.*\" from object name",
                "object without a name  mesh \"Trunk\"  material \"Bark\" (one-sided)  \
                 1 placement up to 2.000 across  2 triangles  rule \"Bark\" from material name",
                "object \"Rock\"  mesh \"Stone\"  material \"Grey\" (one-sided)  \
                 1 placement up to 2.000 across  2 triangles  \
                 no rule for bake_part \"Pebble\" from object property",
                "rules under parts that apply to nothing: \"Twig\"",
                "rules under materials that apply to nothing: \"Glass\"",
            ]
        );
        assert!(describe(&ModelScene::default(), "").is_empty());
    }

    #[test]
    fn patterns_avoid_properties_and_exact_names() {
        // `Tree*` would also select the part whose property says `TreeTop`.
        let meshes: [(&str, &str, &[&str]); 2] =
            [("T", "W", &["Tree1", "Tree2"]), ("M", "A", &["B"])];
        let mut model = scene(&meshes);
        model.placements[2].node_part = Some("TreeTop".into());
        assert_eq!(objects(&model, "")[0], "\"Tree[0-9]*\"");
        // An object can be named exactly like the pattern.
        let model = scene(&[("T", "W", &["Tree1", "Tree2"]), ("M", "A", &["Tree[0-9]*"])]);
        assert_eq!(objects(&model, "")[0], "\"Tree1\", \"Tree2\"");
        // A name can't select a part that has the property, so no pattern is offered.
        let mut model = scene(&meshes);
        model.materials[0].part_name = Some("Oak".into());
        assert_eq!(objects(&model, "")[0], "\"Tree1\", \"Tree2\"");
    }

    #[test]
    fn patterns_match_only_their_own_line() {
        // Requiring a digit after `Tree` excludes unrelated object, mesh and material names.
        for other in [
            ("M", "A", "TreeLeaves"),
            ("TreeM", "A", "B"),
            ("M", "TreeA", "B"),
        ] {
            let objects_of_other = [other.2];
            let model = scene(&[
                ("T", "W", &["Tree1", "Tree2"]),
                (other.0, other.1, &objects_of_other),
            ]);
            assert_eq!(objects(&model, "")[0], "\"Tree[0-9]*\"");
        }
        // Both patterns would include `Tree3` on another row, so list the names individually.
        let model = scene(&[("T", "W", &["Tree1", "Tree2"]), ("M", "A", &["Tree3"])]);
        assert_eq!(objects(&model, ""), ["\"Tree1\", \"Tree2\"", "\"Tree3\""]);
        let model = scene(&[("T", "W", &["1", "2"]), ("M", "A", &["B"])]);
        assert_eq!(objects(&model, "")[0], "\"[0-9]*\"");
        // Sharing a material name must not combine separate meshes.
        let model = scene(&[("A", "W", &["Object_4"]), ("B", "W", &["Object_5"])]);
        assert_eq!(objects(&model, ""), ["\"Object_4\"", "\"Object_5\""]);
    }

    #[test]
    fn copies_with_different_rules_or_names_stay_apart() {
        let model = scene(&[("T", "W", &["Tree1", "Tree2", "Tree3"])]);
        assert_eq!(objects(&model, ""), ["\"Tree*\""]);
        let split = objects(&model, "parts: { Tree2: {} }");
        assert_eq!(split, ["\"Tree1\", \"Tree3\"", "\"Tree2\""]);
        let model = scene(&[("T", "W", &["Oak", "Ash", "Elm", "Fir", "Yew", ""])]);
        let names = "\"Oak\", \"Ash\", \"Elm\", 2 other names, 1 without a name";
        assert_eq!(objects(&model, ""), [names]);
    }

    #[test]
    fn names_cannot_break_the_listing() {
        let model = scene(&[("a\"b\\c", "\u{1b}[2J", &["line\nbreak"])]);
        let lines = describe(&model, "");
        assert_eq!(lines.len(), 2);
        assert!(lines[1].contains(r#"object "line\nbreak"  mesh "a\"b\\c"  material "\u{1b}[2J""#));
        // Escape brackets so the pattern matches the literal text `[a]`.
        let model = scene(&[("M", "A", &["T[a]1", "T[a]2"])]);
        assert_eq!(objects(&model, ""), ["\"T[[]a[]]*\""]);
    }
}
