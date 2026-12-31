use super::*;
use parts::Grouping;

pub(super) fn parts(ui: &mut Ui, doc: &mut Document, view: &mut View, edit: &mut Editor) {
    let mut by = doc.parts.by;
    ui.horizontal(|ui| {
        ui.strong("Parts");
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ComboBox::from_id_salt("grouping")
                .selected_text(format!("By {by:?}"))
                .width(122.)
                .show_ui(ui, |ui| {
                    for kind in [
                        Grouping::Material,
                        Grouping::Mesh,
                        Grouping::Object,
                        Grouping::Part,
                        Grouping::Rule,
                    ] {
                        ui.selectable_value(&mut by, kind, format!("By {kind:?}"));
                    }
                });
        });
    });
    if by != doc.parts.by {
        doc.regroup(by);
        edit.filter.clear();
        edit.reveal = true;
    }
    if doc.parts.groups.len() > 6 {
        ui.add(
            TextEdit::singleline(&mut edit.filter)
                .hint_text("Filter names…")
                .desired_width(f32::INFINITY),
        );
    }
    let filter = edit.filter.to_lowercase();
    let selected = view.group(doc);
    let rows: Vec<_> = doc
        .parts
        .groups
        .iter()
        .enumerate()
        .filter(|(_, group)| filter.is_empty() || group.label.to_lowercase().contains(&filter))
        .collect();
    let mut area = ScrollArea::vertical()
        .id_salt("parts")
        .max_height(213.)
        .auto_shrink([false, true]);
    if edit.reveal
        && let Some(index) = rows.iter().position(|(g, _)| Some(*g) == selected)
    {
        area = area.vertical_scroll_offset((index.saturating_sub(2) as f32) * 33.);
    }
    edit.reveal = false;
    area.show_rows(ui, 26., rows.len(), |ui, range| {
        for row in range {
            let (index, group) = rows[row];
            let [r, g, b] = parts::swatch(index);
            let button = Button::selectable(Some(index) == selected, &group.label)
                .left_text(RichText::new("■").color(Color32::from_rgb(r, g, b)))
                .right_text(RichText::new(group.ids.len().to_string()).weak())
                .truncate();
            if ui
                .add_sized([ui.available_width(), 26.], button)
                .on_hover_text(format!("{} · {} triangles", group.label, group.triangles))
                .clicked()
            {
                view.baked = false;
                view.mode = Mode::Parts;
                view.selected = Some(group.ids[0]);
                edit.follow(doc, view);
            }
        }
    });
    let Some(id) = view.selected else {
        ui.weak("Select a group or click the original to inspect its part rule.");
        return;
    };
    let group = &doc.parts.groups[doc.parts.membership[id]];
    ui.horizontal_wrapped(|ui| {
        if ui
            .add_enabled(!view.baked, Button::selectable(view.isolate, "Isolate"))
            .on_hover_text("I")
            .clicked()
        {
            view.isolate ^= true;
        }
        if ui.button("Frame").clicked() {
            view.fit(doc, true);
        }
        if ui.button("Clear").clicked() {
            view.selected = None;
            view.isolate = false;
        }
    });
    if view.selected.is_none() {
        return;
    }
    if group.ids.len() > 1 {
        let mut index = group.ids.binary_search(&id).unwrap() + 1;
        ui.horizontal(|ui| {
            ui.weak("Placement");
            if ui
                .add(DragValue::new(&mut index).range(1..=group.ids.len()))
                .changed()
            {
                view.selected = Some(group.ids[index - 1]);
                edit.follow(doc, view);
            }
            ui.label(format!("of {}", group.ids.len()));
        });
    }
    let id = view.selected.unwrap();
    ui.separator();
    let scene = doc.scene();
    let names = metadata(ui, scene, id);
    let rules = doc.recipe.rules();
    let assignment = rules.resolve(scene, id);
    match assignment {
        Assignment::Missing { value, origin } => {
            ui.colored_label(GOLD, format!("Missing rule for {origin} “{value}”"));
        }
        Assignment::Defaults => {
            ui.weak("No matching rule. Uses defaults.");
        }
        Assignment::Rule { key, value, origin } => {
            ui.colored_label(MINT, format!("{origin} “{value}” uses {key}"));
        }
    }
    if !matches!(assignment, Assignment::Missing { .. }) {
        let policy = doc.recipe.policy(assignment.key());
        if ui
            .button(format!("Edit {}", assignment.key().unwrap_or("defaults")))
            .clicked()
        {
            edit.follow(doc, view);
        }
        ui.weak(policy.lod.to_string());
    }
    // An explicit bake_part suppresses every name, even an exact one.
    let property = parts::explicit(scene, id);
    let values: Vec<_> = match property {
        Some(value) => vec![value],
        None => names.into_iter().flatten().collect(),
    };
    let mut proposed = Vec::new();
    for value in values {
        for name in parts::suggestions(value) {
            if !doc.recipe.parts.contains_key(&name) && !proposed.contains(&name) {
                proposed.push(name);
            }
        }
    }
    if !proposed.is_empty() {
        ui.weak("Use a name as a rule");
        ui.horizontal_wrapped(|ui| {
            for name in proposed {
                if ui
                    .add(Button::new(&name).truncate())
                    .on_hover_text("Fill in the rule field in Bake settings")
                    .clicked()
                {
                    edit.name = name;
                }
            }
        });
    }
}

pub(super) fn metadata<'a>(
    ui: &mut Ui,
    scene: &'a lodlets::ModelScene,
    id: usize,
) -> [&'a Option<String>; 3] {
    section(ui, "Mesh metadata");
    let placement = &scene.placements[id];
    let mesh = &scene.surfaces[placement.surface];
    let mat = &scene.materials[mesh.material];
    let names = [
        ("Object", &placement.node_name),
        ("Mesh", &mesh.name),
        ("Material", &mat.name),
    ];
    Grid::new(ui.id().with("metadata"))
        .num_columns(2)
        .max_col_width((ui.available_width() - 78.).max(90.))
        .show(ui, |ui| {
            for (label, value) in names {
                ui.weak(label);
                let value = value.as_deref().unwrap_or("Unnamed");
                ui.add(Label::new(value).truncate()).on_hover_text(value);
                ui.end_row();
            }
            for (name, value) in [
                ("Object part", &placement.node_part),
                ("Primitive part", &mesh.part_name),
                ("Mesh part", &mesh.mesh_part),
                ("Material part", &mat.part_name),
            ] {
                if let Some(rule) = value {
                    ui.weak(name).on_hover_text("bake_part");
                    ui.add(Label::new(rule).truncate()).on_hover_text(rule);
                    ui.end_row();
                }
            }
            ui.weak("Triangles");
            ui.label(mesh.triangles.to_string());
            ui.end_row();
            if let Some(color) = placement.color {
                ui.weak("bake_color");
                ui.label(format!("{:.2}  {:.2}  {:.2}", color.x, color.y, color.z));
                ui.end_row();
            }
        });
    let mut traits = vec![if mat.double_sided {
        "Two sided"
    } else {
        "One sided"
    }];
    if mat.cutoff.is_some() {
        traits.push("Cutout");
    }
    if mesh.vertex_colors {
        traits.push("Vertex colors");
    }
    if mat.color_texture.is_some() {
        traits.push("Textured");
    }
    if mat.normal_texture.is_some() {
        traits.push("Normal map");
    }
    ui.weak(traits.join(" · "));
    names.map(|(_, name)| name)
}
