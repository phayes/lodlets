//! Edit overrides while displaying the effective values used by ModelPlan.
use super::*;
use lodlets::{Fit, MaterialPreset, TagPolicy, Use};

pub(super) fn panel(ui: &mut Ui, studio: &mut Studio) {
    let doc = studio.doc.as_deref_mut().unwrap();
    let edit = &mut studio.editor;
    ui.spacing_mut().slider_width = (ui.available_width() - 205.).clamp(65., 134.);
    if studio.job.is_some() {
        ui.disable();
    }
    if doc.source.is_none() {
        ui.heading("Baked model");
        ui.weak("View or save the embedded recipe. Link the original glTF to edit and rebake.");
        if ui.button("View YAML").clicked() {
            match document::YamlEdit::new(&doc.recipe) {
                Ok(draft) => edit.yaml = Some(draft),
                Err(e) => studio.error = Some(e.to_string()),
            }
        }
        if ui.add(primary("Locate original…")).clicked() {
            studio.action = Some(Action::Locate);
        }
        for note in &doc.notes {
            ui.colored_label(GOLD, note);
        }
        ui.separator();
        baked_parts(ui, doc, edit);
        return;
    }

    ui.horizontal(|ui| {
        ui.heading("Bake settings");
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            for (label, possible, redo) in [
                ("Redo", doc.can_redo(), true),
                ("Undo", doc.can_undo(), false),
            ] {
                if ui
                    .add_enabled(possible, Button::new(label).small())
                    .clicked()
                {
                    doc.history(redo);
                    studio.groups_id += 1;
                }
            }
        });
    });
    ui.horizontal_wrapped(|ui| {
        if ui
            .button("Load…")
            .on_hover_text("Load a YAML recipe")
            .clicked()
        {
            studio.action = Some(Action::ReadRecipe);
        }
        if ui
            .button("Edit YAML")
            .on_hover_text("Edit every field, including shared sets")
            .clicked()
        {
            match document::YamlEdit::new(&doc.recipe) {
                Ok(draft) => edit.yaml = Some(draft),
                Err(e) => studio.error = Some(e.to_string()),
            }
        }
        let path = doc.recipe_path.as_deref();
        let name = match path {
            Some(p) if document::is_bake(p) => "Embedded recipe",
            Some(p) => p.file_name().and_then(|s| s.to_str()).unwrap_or("Recipe"),
            None => "New recipe",
        };
        let text = if doc.dirty() {
            format!("{name} *")
        } else {
            name.to_owned()
        };
        ui.add(Label::new(RichText::new(text).weak()).truncate())
            .on_hover_text(path.map_or("", |p| p.to_str().unwrap_or("")));
    });
    if let Err(error) = &doc.plan {
        ui.colored_label(GOLD, error);
    }
    if doc.source.as_ref().is_some_and(|src| !src.glass.is_empty()) {
        ui.colored_label(
            GOLD,
            "Only Original shows glass. Baking removes transmission.",
        );
    }
    if !doc.notes.is_empty() || !doc.warnings.is_empty() {
        ui.collapsing(
            RichText::new(format!("{} notes", doc.notes.len() + doc.warnings.len())).color(GOLD),
            |ui| {
                for warning in doc.notes.iter().chain(&doc.warnings) {
                    ui.label(warning);
                }
            },
        );
    }
    ui.separator();
    let mut next = doc.recipe.clone();
    rules(ui, doc, edit, &mut next);
    ui.separator();
    let key = edit.rule.as_deref();
    let active = rule(&mut next, key);
    let count = key.map_or(doc.parts.defaults, |name| {
        doc.recipe
            .tags
            .get_index_of(name)
            .map_or(0, |i| doc.parts.matches[i])
    });
    let mut show = false;
    ui.horizontal(|ui| {
        ui.add(
            Label::new(
                RichText::new(key.unwrap_or("Defaults"))
                    .strong()
                    .color(MINT),
            )
            .truncate(),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if ui
                .add_enabled(
                    *active != TagPolicy::default(),
                    Button::new("Reset").small(),
                )
                .on_hover_text("Clear the preset and all overrides in this rule")
                .clicked()
            {
                *active = TagPolicy::default();
            }
            show = ui
                .add_enabled(count > 0, Button::new("Show").small())
                .on_hover_text("Highlight matches on the original")
                .clicked();
        });
    });
    if show {
        let rules = doc.recipe.rules();
        let id = (0..doc.scene().placements.len()).find(|&id| {
            let rule = rules.resolve(doc.scene(), id);
            !matches!(rule, Assignment::Missing { .. }) && rule.key() == key
        });
        doc.regroup(parts::Grouping::Rule);
        studio.groups_id += 1;
        studio.view.selected = id;
        studio.view.baked = false;
        studio.view.mode = Mode::Parts;
        edit.filter.clear();
        edit.reveal = true;
    }
    if count == 0 && key.is_some() {
        ui.colored_label(GOLD, "No placements use this rule.");
    }
    let span = (doc.bounds.1 - doc.bounds.0).max_element();
    let width = (span / 128.).max(1e-7);
    presets(ui, &mut next, key, width);
    let mut policy = next.policy(key);
    settings(ui, rule(&mut next, key), &mut policy);
    ui.separator();
    section(ui, "Whole model");
    let needed = policy.lod.own.voxlets() || policy.lod.shared.is_some();
    voxels(ui, &mut next, width, needed);
    ui.collapsing("Meshlets", |ui| {
        let m = &mut next.meshlets;
        ui.add(Slider::new(&mut m.max_vertices, 3..=256).text("Vertices"));
        ui.add(Slider::new(&mut m.max_triangles, 1..=256).text("Triangles"));
        ui.add(Slider::new(&mut m.group_size, 2..=64).text("Group size"));
    });
    if let Ok(plan) = &doc.plan {
        ui.weak(format!(
            "{} placements  ·  {} planned parts",
            doc.scene().placements.len(),
            plan.parts.len()
        ));
    }
    if doc.baked.is_some() {
        ui.collapsing("Last bake", |ui| baked_parts(ui, doc, edit));
    }
    let drag = ui.ctx().dragged_id();
    if next != doc.recipe {
        doc.change(next, drag.is_some() && edit.dragging == drag);
        studio.groups_id += 1;
        edit.dragging = drag;
    } else if drag.is_none() {
        edit.dragging = None;
    }
}

fn rule<'a>(recipe: &'a mut ModelConfig, key: Option<&str>) -> &'a mut TagPolicy {
    match key {
        Some(name) => recipe.tags.get_mut(name).unwrap(),
        None => &mut recipe.defaults,
    }
}

fn presets(ui: &mut Ui, recipe: &mut ModelConfig, key: Option<&str>, width: f32) {
    use MaterialPreset::*;
    let selected = rule(recipe, key).preset;
    let inherit = match key.and(recipe.defaults.preset) {
        Some(preset) => format!("Inherit ({preset:?})"),
        None if key.is_some() => "Inherit".into(),
        None => "None".into(),
    };
    ui.horizontal(|ui| {
        ui.label("Material preset");
        ComboBox::from_id_salt("material preset")
            .width(ui.available_width())
            .height(320.)
            .selected_text(selected.map_or_else(|| inherit.clone(), |p| format!("{p:?}")))
            .show_ui(ui, |ui| {
                if ui.selectable_label(selected.is_none(), inherit).clicked() {
                    rule(recipe, key).preset = None;
                }
                for (preset, help) in [
                    (Foliage, "Enlarge remaining leaves and needles, then switch to voxels."),
                    (Twigs, "Switch thin branches with the leaves without enlarging them."),
                    (Wood, "Keep trunks and thick branches as triangles and protect their area."),
                    (Grass, "Switch each patch of grass or shrubs separately. Use one placement per patch."),
                    (Cards, "Use directional coverage for flat cutouts such as fences."),
                    (Stone, "Keep rocks as triangles. Uses the same settings as Solid."),
                    (Solid, "Keep ordinary solid objects as triangles."),
                    (Ground, "Keep terrain as triangles and never fade it out."),
                ] {
                    if ui.selectable_label(selected == Some(preset), format!("{preset:?}"))
                        .on_hover_text(help)
                        .clicked()
                    {
                        apply_preset(recipe, key, preset, width);
                    }
                }
            })
            .response
            .on_hover_text("Replace the settings supplied by a preset. Other overrides stay in place.");
    });
}

fn apply_preset(recipe: &mut ModelConfig, key: Option<&str>, preset: MaterialPreset, width: f32) {
    // Drop a redundant LOD override, but keep explicit membership of a
    // shared set (or an opt-out from one in the defaults).
    let inherits_set = key
        .and(recipe.defaults.lod.as_ref())
        .is_some_and(|lod| lod.shared.is_some());
    let tag = rule(recipe, key);
    if !inherits_set && tag.lod.as_ref().is_some_and(|lod| lod.shared.is_none()) {
        tag.lod = None;
    }
    preset.apply(tag);
    if recipe.voxlets.edges.is_empty() && recipe.policy(key).lod.own.voxlets() {
        recipe.voxlets.edges = widths(width, 4);
    }
}

fn rules(ui: &mut Ui, doc: &Document, edit: &mut Editor, next: &mut ModelConfig) {
    section(ui, "Tag rules");
    ui.weak("Exact names first, then globs from top to bottom.");
    if edit
        .rule
        .as_ref()
        .is_some_and(|k| !next.tags.contains_key(k))
    {
        edit.rule = None;
    }
    let row = |ui: &mut Ui, name: &str, count, selected| {
        let color = if count == 0 { SUB } else { MINT };
        let button = Button::selectable(selected, name)
            .right_text(RichText::new(format!("{count}")).color(color))
            .truncate();
        ui.add_sized([ui.available_width(), 26.], button)
            .on_hover_text(format!("{name}  ·  {count} placements"))
            .clicked()
    };
    if row(ui, "Defaults", doc.parts.defaults, edit.rule.is_none()) {
        edit.rule = None;
    }
    let index = edit.rule.as_ref().and_then(|k| next.tags.get_index_of(k));
    let len = next.tags.len();
    if len > 0 {
        let mut list = ScrollArea::vertical()
            .id_salt("rules")
            .max_height(160.)
            .auto_shrink([false, true]);
        if edit.reveal_rule
            && let Some(i) = index
        {
            list = list.vertical_scroll_offset(i.saturating_sub(1) as f32 * 33.);
        }
        edit.reveal_rule = false;
        list.show_rows(ui, 26., len, |ui, range| {
            for i in range {
                let (name, _) = next.tags.get_index(i).unwrap();
                if row(ui, name, doc.parts.matches[i], Some(i) == index) {
                    edit.rule = Some(name.clone());
                }
            }
        });
    }
    if let Some(i) = index {
        ui.horizontal(|ui| {
            if ui.add_enabled(i > 0, Button::new("Up").small()).clicked() {
                next.tags.move_index(i, i - 1);
                edit.reveal_rule = true;
            }
            if ui
                .add_enabled(i + 1 < len, Button::new("Down").small())
                .clicked()
            {
                next.tags.move_index(i, i + 1);
                edit.reveal_rule = true;
            }
            if ui.small_button("Remove").clicked() {
                next.tags.shift_remove_index(i);
                edit.rule = None;
            }
        });
    }
    ui.horizontal(|ui| {
        let response = ui.add(
            TextEdit::singleline(&mut edit.name)
                .hint_text("Leaf.* or *_bark")
                .desired_width(ui.available_width() - 64.),
        );
        let valid = !edit.name.trim().is_empty() && !next.tags.contains_key(&edit.name);
        if ui
            .add_enabled(valid, Button::new("Add"))
            .on_hover_text("Add a rule that inherits the defaults")
            .clicked()
            || valid && response.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter))
        {
            let name = std::mem::take(&mut edit.name);
            next.tags.insert(name.clone(), TagPolicy::default());
            edit.rule = Some(name);
            edit.reveal_rule = true;
        }
    });
    if doc.parts.missing > 0 && ui.button("Add missing bake tags").clicked() {
        let matcher = doc.recipe.rules();
        for i in 0..doc.scene().placements.len() {
            if let Assignment::Missing { value, .. } = matcher.resolve(doc.scene(), i) {
                next.tags.entry(value.to_owned()).or_default();
            }
        }
    }
}

/// A displayed value is inherited until edited. Clear removes just this override.
fn field<T: Clone>(
    ui: &mut Ui,
    slot: &mut Option<T>,
    value: &mut T,
    widget: impl FnOnce(&mut Ui, &mut T) -> Response,
) {
    ui.horizontal(|ui| {
        if widget(ui, value).changed() {
            *slot = Some(value.clone());
        }
        if slot.is_some()
            && ui
                .small_button("Clear")
                .on_hover_text("Inherit this setting")
                .clicked()
        {
            *slot = None;
        }
    });
}

fn settings(ui: &mut Ui, tag: &mut TagPolicy, p: &mut lodlets::Policy) {
    ui.horizontal_wrapped(|ui| {
        for (kind, name) in [
            (Use::Meshlets, "Meshlets"),
            (Use::Both, "Both"),
            (Use::Voxlets, "Voxlets"),
        ] {
            if ui.selectable_value(&mut p.lod.own, kind, name).clicked() {
                tag.lod = Some(p.lod.clone());
            }
        }
        if tag.lod.is_some()
            && ui
                .small_button("Clear")
                .on_hover_text("Inherit LOD")
                .clicked()
        {
            tag.lod = None;
        }
    });
    if let Some(set) = &p.lod.shared {
        ui.weak(format!("Then shared set “{set}”"));
    }
    if p.lod.own.meshlets() {
        field(ui, &mut tag.keep_area, &mut p.keep_area, |ui, v| {
            ui.add(Slider::new(v, 0.0..=1.).text("Keep area"))
                .on_hover_text(
                    "Stop simplifying when less than this fraction of surface area remains",
                )
        });
        field(ui, &mut tag.grow, &mut p.grow, |ui, v| {
            ui.add(Slider::new(v, 0.0..=1.).text("Grow"))
                .on_hover_text("Enlarge remaining leaves to retain this share of their area")
        });
    }
    if p.lod.own == Use::Both {
        field(ui, &mut tag.switch, &mut p.switch, |ui, v| {
            ui.add(
                Slider::new(v, 0.1..=8.)
                    .logarithmic(true)
                    .clamping(SliderClamping::Edits)
                    .text("Switch"),
            )
            .on_hover_text("Higher values switch to voxlets closer to the camera")
        });
    }
    ui.collapsing("More part settings", |ui| {
        for (label, slot, value) in [
            ("Fade out", &mut tag.fade_out, &mut p.fade_out),
            ("Normals", &mut tag.normal_weight, &mut p.normal_weight),
            ("UV weight", &mut tag.uv_weight, &mut p.uv_weight),
            ("Color weight", &mut tag.color_weight, &mut p.color_weight),
        ] {
            field(ui, slot, value, |ui, v| {
                ui.add(
                    Slider::new(v, 0.0..=4.)
                        .clamping(SliderClamping::Edits)
                        .text(label),
                )
            });
        }
        ui.horizontal(|ui| {
            let mut split = tag.split.is_some();
            if ui.checkbox(&mut split, "Split every").changed() {
                tag.split = split.then_some(p.split.unwrap_or(32));
            }
            if let Some(n) = &mut tag.split {
                ui.add(DragValue::new(n).range(1..=u32::MAX));
            } else if let Some(n) = p.split {
                ui.weak(format!("Inherit {n}"));
            }
        });
        if p.lod.own.voxlets() {
            let mut directional = p.fit == Fit::Directional;
            ui.horizontal(|ui| {
                if ui.checkbox(&mut directional, "Directional fit").changed() {
                    tag.fit = Some(if directional {
                        Fit::Directional
                    } else {
                        Fit::Scalar
                    });
                }
                if tag.fit.is_some() && ui.small_button("Clear").clicked() {
                    tag.fit = None;
                }
            });
            for (name, slot, value) in [
                ("Solid voxels", &mut tag.solid, &mut p.solid),
                ("Compact storage", &mut tag.compact, &mut p.compact),
                ("Merge split parts", &mut tag.merge, &mut p.merge),
                ("Include in far mesh", &mut tag.far, &mut p.far),
            ] {
                field(ui, slot, value, |ui, v| ui.checkbox(v, name));
            }
        }
    });
}

fn widths(finest: f32, levels: usize) -> Vec<f32> {
    (0..levels).map(|i| finest * (1u32 << i) as f32).collect()
}

fn voxels(ui: &mut Ui, next: &mut ModelConfig, width: f32, needed: bool) {
    let v = &mut next.voxlets;
    let missing = needed && v.edges.is_empty();
    if missing && ui.button("Set 4 voxel sizes from model bounds").clicked() {
        v.edges = widths(width, 4);
    }
    let label = if v.edges.is_empty() {
        "Voxlets".into()
    } else {
        format!("Voxlets   ·   {} levels", v.edges.len())
    };
    CollapsingHeader::new(label)
        .id_salt("voxlets")
        .show(ui, |ui| {
            let mut finest = v.edges.first().copied().unwrap_or(width);
            let mut levels = v.edges.len();
            let mut generate = false;
            ui.horizontal_wrapped(|ui| {
                ui.label("Finest");
                generate |= ui
                    .add(
                        DragValue::new(&mut finest)
                            .speed(width * 0.01)
                            .range(f32::MIN_POSITIVE..=f32::MAX)
                            .max_decimals(9),
                    )
                    .changed();
                ui.label("Levels");
                generate |= ui.add(DragValue::new(&mut levels).range(0..=32)).changed();
            });
            if generate {
                if finest != v.edges.first().copied().unwrap_or(width) {
                    levels = levels.max(1);
                }
                v.edges = widths(finest, levels);
            }
            if !v.edges.is_empty() {
                ui.weak(format!("Widths in model units  {:?}", v.edges));
            }
            ui.add(Slider::new(&mut v.samples_per_axis, 1..=32).text("Samples / axis"));
            ui.horizontal(|ui| {
                ui.label("Texture limit");
                ui.add(
                    DragValue::new(&mut v.max_texture)
                        .range(1..=u32::MAX)
                        .suffix(" px"),
                );
            });
        });
}

fn baked_parts(ui: &mut Ui, doc: &Document, edit: &mut Editor) {
    let baked = doc.baked.as_ref().unwrap();
    let layout = baked.asset.layout();
    let parts = &layout.parts;
    section(ui, &format!("{} baked parts", parts.len()));
    if parts.is_empty() {
        return;
    }
    edit.baked_part = edit.baked_part.min(parts.len() - 1);
    if ComboBox::from_id_salt("baked part")
        .width(ui.available_width())
        .show_index(ui, &mut edit.baked_part, parts.len(), |i| {
            let part = &parts[i];
            let name = part
                .set
                .as_deref()
                .or(part.tag.as_deref())
                .unwrap_or("Defaults");
            format!("{}   {name}", i + 1)
        })
        .changed()
    {
        edit.placement = 0;
    }
    let part = &parts[edit.baked_part];
    ui.colored_label(MINT, part.policy.lod.to_string());
    ui.label(format!(
        "Keep area {}  ·  Grow {}  ·  Switch {}",
        part.policy.keep_area, part.policy.grow, part.policy.switch
    ));
    if let Some(set) = &baked.file().voxels()[edit.baked_part] {
        ui.collapsing(format!("{} voxel levels", set.levels().len()), |ui| {
            for level in set.levels() {
                ui.weak(format!(
                    "Width {}   ·   {} voxels",
                    level.entry.grid.edge, level.entry.occupied
                ));
            }
        });
    }
    if !part.placements.is_empty() {
        let count = part.placements.len();
        let mut index = (edit.placement + 1).min(count);
        ui.horizontal(|ui| {
            ui.label("Placement");
            ui.add(DragValue::new(&mut index).range(1..=count));
            ui.weak(format!("of {count}"));
        });
        edit.placement = index - 1;
        ui.separator();
        inspect::metadata(ui, &layout.scene, part.placements[edit.placement]);
    }
}

pub(super) fn modal(ctx: &Context, studio: &mut Studio) {
    let Some(draft) = &mut studio.editor.yaml else {
        return;
    };
    let doc = studio.doc.as_mut().unwrap();
    let read_only = doc.source.is_none();
    let mut close = false;
    let response = Modal::new("recipe_yaml".into()).show(ctx, |ui| {
        ui.set_width(570.);
        if read_only {
            ui.heading("Embedded recipe");
            ui.weak("Showing all settings. Save recipe writes the original rules and overrides.");
        } else {
            ui.heading("Bake recipe");
            ui.weak("Inherited values follow the defaults until you edit them. Use null to clear an override.");
        }
        ScrollArea::vertical()
            .max_height(ctx.content_rect().height() * 0.65)
            .show(ui, |ui| {
                let mut text;
                let buffer: &mut dyn TextBuffer = if read_only {
                    text = draft.text.as_str();
                    &mut text
                } else {
                    &mut draft.text
                };
                let editor = TextEdit::multiline(buffer)
                    .code_editor()
                    .desired_width(f32::INFINITY)
                    .desired_rows(14);
                if ui.add(editor).changed() {
                    draft.reparse(&doc.recipe);
                }
            });
        if read_only {
            close = ui.button("Close").clicked();
            return;
        }
        if let Err(error) = &draft.parsed {
            ui.colored_label(GOLD, error);
        }
        ui.horizontal(|ui| {
            if ui.button("Cancel").clicked() {
                close = true;
            }
            if ui.add_enabled(draft.parsed.is_ok(), primary("Apply")).clicked()
                && let Ok(next) = &draft.parsed
            {
                if *next != doc.recipe {
                    doc.change(next.clone(), false);
                    studio.groups_id += 1;
                    studio.editor.rule = None;
                }
                close = true;
            }
        });
    });
    if close || response.should_close() {
        studio.editor.yaml = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_undo_restores_both_the_rule_and_the_voxel_sizes() {
        let folder = crate::studio::tests::bush("preset-menu");
        let mut doc = Document::open(folder.at("bush.glb"), None).unwrap();
        let initial = ModelConfig::from_yaml("tags: { Wood: {}, Leaf: {}, Rock: {} }").unwrap();
        doc.change(initial.clone(), false);
        let mut studio = Studio::default();
        studio.doc = Some(Box::new(doc));
        studio.editor.rule = Some("Leaf".into());
        let ctx = Context::default();
        theme(&ctx);

        // Click by label so this also exercises the menu in a narrow panel.
        let click = |studio: &mut Studio, label: &str| {
            let mut frame = |events| {
                let input = RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(290., 780.))),
                    events,
                    ..Default::default()
                };
                let out = ctx.run_ui(input, |ui| panel(ui, studio));
                let pos = out.shapes.iter().find_map(|s| match &s.shape {
                    Shape::Text(t) if t.galley.text() == label => {
                        Some(t.visual_bounding_rect().center())
                    }
                    _ => None,
                });
                out.drop_without_applying_deltas();
                pos
            };
            frame(vec![]);
            let pos = frame(vec![]).unwrap_or_else(|| panic!("missing {label}"));
            for pressed in [true, false] {
                frame(vec![
                    Event::PointerMoved(pos),
                    Event::PointerButton {
                        pos,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    },
                ]);
            }
        };
        click(&mut studio, "Inherit");
        click(&mut studio, "Foliage");
        let doc = studio.doc.as_ref().unwrap();
        assert_eq!(
            doc.recipe.tags["Leaf"].preset,
            Some(MaterialPreset::Foliage)
        );
        assert!(doc.plan.is_ok() && doc.recipe.voxlets.edges.len() == 4);
        click(&mut studio, "Undo");
        assert_eq!(studio.doc.as_ref().unwrap().recipe, initial);
    }

    #[test]
    fn selecting_a_preset_replaces_its_fields_and_only_seeds_missing_widths() {
        let mut recipe = ModelConfig::from_yaml(
            "tags: { Leaf: { lod: [meshlets], grow: 0.5, split: 16, uv_weight: 2 }, Bark: {} }",
        )
        .unwrap();
        apply_preset(&mut recipe, None, MaterialPreset::Solid, 0.01);
        assert!(recipe.voxlets.edges.is_empty());
        apply_preset(&mut recipe, Some("Leaf"), MaterialPreset::Foliage, 0.01);
        let leaf = recipe.policy(Some("Leaf"));
        assert_eq!(leaf.lod.own, Use::Both);
        assert_eq!(
            (leaf.grow, leaf.split, leaf.uv_weight),
            (0.9, Some(1024), 2.)
        );
        assert!(recipe.tags["Leaf"].lod.is_none());
        assert_eq!(recipe.tags["Bark"], TagPolicy::default());
        assert_eq!(recipe.voxlets.edges, [0.01, 0.02, 0.04, 0.08]);
        apply_preset(&mut recipe, Some("Leaf"), MaterialPreset::Twigs, 1.);
        assert_eq!(recipe.policy(Some("Leaf")).grow, 0.);
        assert_eq!(recipe.voxlets.edges, [0.01, 0.02, 0.04, 0.08]);
    }

    #[test]
    fn selecting_a_preset_preserves_shared_sets_and_opt_outs() {
        let mut recipe = ModelConfig::from_yaml(
            "
voxlets: { edges: [1, 2, 4] }
shared: { tree: { finest: 4 } }
tags:
  Leaf: { lod: [meshlets, tree] }
  Stone: { lod: [meshlets] }
",
        )
        .unwrap();
        apply_preset(&mut recipe, Some("Leaf"), MaterialPreset::Foliage, 0.1);
        let leaf = recipe.policy(Some("Leaf"));
        assert_eq!(leaf.lod.own, Use::Both);
        assert_eq!(leaf.lod.shared.as_deref(), Some("tree"));
        recipe.defaults.lod = Some(leaf.lod);
        apply_preset(&mut recipe, Some("Stone"), MaterialPreset::Stone, 0.1);
        assert_eq!(recipe.policy(Some("Stone")).lod, Use::Meshlets.into());
        recipe.validate().unwrap();
    }
}
