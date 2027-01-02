//! The view controls and recipe stay visible while switching render modes.
mod inspect;
mod recipe;
mod timings;

use super::timings::Timings;
use super::{
    Action, Studio,
    document::{self, Document},
    parts,
    preview::{
        Canvas, Mode, View,
        crowd::{self, Crowd},
    },
};
use bevy::prelude::{Assets, Image as BevyImage, Local, Res, ResMut, Single, Time, With};
use bevy_egui::{EguiContext, PrimaryEguiContext, egui::*};
use lodlets::{Assignment, HandoffMode, ModelConfig, ViewQuality};

const BASE: Color32 = Color32::from_rgb(17, 23, 26);
const PANEL: Color32 = Color32::from_rgb(27, 34, 37);
const EDGE: Color32 = Color32::from_rgb(51, 63, 66);
const INK: Color32 = Color32::from_rgb(230, 238, 234);
const SUB: Color32 = Color32::from_rgb(154, 174, 174);
const MINT: Color32 = Color32::from_rgb(159, 231, 176);
const HIGHLIGHT: Color32 = Color32::from_rgb(46, 75, 65);
const GOLD: Color32 = Color32::from_rgb(247, 191, 111);

/// Quality choices shown in the preview and used to label saved timings.
const PRESETS: [(&str, ViewQuality); 4] = [
    ("Max", ViewQuality::MAX),
    ("High", ViewQuality::HIGH),
    ("Medium", ViewQuality::MEDIUM),
    ("Low", ViewQuality::LOW),
];

#[derive(Default)]
pub struct Editor {
    pub rule: Option<String>,
    pub yaml: Option<document::YamlEdit>,
    name: String,
    material_name: String,
    filter: String,
    reveal: bool,
    reveal_rule: bool,
    dragging: Option<Id>,
    focus: bool,
    baked_part: usize,
    placement: usize,
}

impl Editor {
    pub(super) fn follow(&mut self, doc: &Document, view: &View) {
        self.rule = view.selected.and_then(|id| {
            doc.recipe
                .rules()
                .resolve(doc.scene(), id)
                .key()
                .map(str::to_owned)
        });
        self.reveal = true;
        self.reveal_rule = true;
    }
}

fn theme(ctx: &Context) {
    ctx.set_theme(Theme::Dark);
    ctx.global_style_mut(|s| {
        s.spacing.item_spacing = vec2(7., 7.);
        s.spacing.button_padding = vec2(9., 5.);
        s.spacing.interact_size.y = 26.;
        s.spacing.slider_width = 110.;
        for style in [TextStyle::Button, TextStyle::Body] {
            s.text_styles.insert(style, FontId::proportional(14.));
        }
        let v = &mut s.visuals;
        v.panel_fill = PANEL;
        v.window_fill = PANEL;
        v.extreme_bg_color = BASE;
        v.override_text_color = Some(INK);
        v.weak_text_color = Some(SUB);
        v.selection.bg_fill = HIGHLIGHT;
        v.selection.stroke = Stroke::new(1.5, MINT);
        v.widgets.noninteractive.bg_stroke = Stroke::new(1., EDGE);
        v.widgets.inactive.weak_bg_fill = EDGE;
        v.widgets.inactive.bg_fill = EDGE;
        v.widgets.inactive.fg_stroke = Stroke::new(1.5, MINT);
        v.widgets.hovered.weak_bg_fill = HIGHLIGHT;
        v.widgets.hovered.bg_stroke = Stroke::new(1., MINT);
        v.widgets.active.bg_fill = HIGHLIGHT;
        v.widgets.active.fg_stroke = Stroke::new(1.5, MINT);
        v.slider_trailing_fill = true;
    });
}

fn primary(text: &str) -> Button<'_> {
    Button::new(RichText::new(text).strong().color(BASE))
        .fill(MINT)
        .min_size(vec2(78., 30.))
}

fn section(ui: &mut Ui, name: &str) {
    ui.label(
        RichText::new(name.to_uppercase())
            .size(11.5)
            .strong()
            .color(SUB),
    );
}

fn top(ui: &mut Ui, studio: &mut Studio, icon: TextureId) {
    let idle = studio.job.is_none();
    let doc = studio.doc.as_deref();
    let source = doc.is_some_and(|d| d.source.is_some());
    let can_bake = idle && source && doc.is_some_and(|d| d.plan.is_ok());
    let can_export = idle && doc.is_some_and(Document::can_export);
    ui.horizontal_centered(|ui| {
        ui.image((icon, Vec2::splat(38.)));
        ui.label(RichText::new("LODlets").size(19.).strong());
        ui.label(RichText::new("Studio").size(19.).color(MINT));
        ui.add_space(9.);
        if ui
            .add_enabled(idle, Button::new("Open…"))
            .on_hover_text("Open one model  ·  Ctrl/Cmd O")
            .clicked()
        {
            studio.action = Some(Action::Browse);
        }
        if let Some(doc) = doc {
            let w = (ui.available_width() - 375.).max(60.);
            let name = doc.path.file_name().unwrap_or_default().to_string_lossy();
            ui.add_sized(
                [w, 28.],
                Label::new(RichText::new(name).color(SUB)).truncate(),
            )
            .on_hover_text(doc.path.display().to_string());
        }
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if ui
                .add_enabled(can_export, primary("Export .lodlets…"))
                .on_disabled_hover_text("Bake the current settings before exporting")
                .on_hover_text("Write the last completed bake")
                .clicked()
            {
                studio.action = Some(Action::Export);
            }
            if ui
                .add_enabled(
                    can_bake,
                    Button::new("Bake preview").min_size(vec2(106., 30.)),
                )
                .on_disabled_hover_text("Open an original and resolve any recipe errors")
                .on_hover_text("Bake in memory and show the result  ·  Ctrl/Cmd B")
                .clicked()
            {
                studio.action = Some(Action::Bake);
            }
            let dirty = doc.is_some_and(Document::dirty);
            if ui
                .add_enabled(
                    idle && doc.is_some(),
                    Button::new(if dirty {
                        "Save recipe *"
                    } else {
                        "Save recipe…"
                    }),
                )
                .on_hover_text("Write a .lodrecipe.yml file. Replacing a file removes comments.")
                .clicked()
            {
                studio.action = Some(Action::SaveRecipe);
            }
        });
    });
}

fn bottom(ui: &mut Ui, studio: &mut Studio, stats: &bevy_lodlets::LodModelStats) {
    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
        if studio.view.baked && stats.ready > 0 && stats.waiting == 0 && stats.failed == 0 {
            let parts = if stats.camera_voxels == 1 {
                "voxel part"
            } else {
                "voxel parts"
            };
            ui.label(format!(
                "{} meshlets  ·  {} triangles  ·  {} {parts}  ·  {} voxlets",
                stats.camera_meshlets,
                stats.camera_triangles,
                stats.camera_voxels,
                stats.camera_cells,
            ))
            .on_hover_text(
                "Camera draws at the current detail levels, excluding shadows. \
                 Voxlets count occupied cells in the drawn parts, including hidden cells. \
                 GPU counts can lag a few frames.",
            );
            let stream = stats.streaming;
            if stream.pages_loaded + stream.pages_missing > 0 {
                ui.weak(format!(
                    "{} pages · {} wanted · {} missing",
                    stream.pages_loaded, stream.pages_wanted, stream.pages_missing
                ))
                .on_hover_text(format!(
                    "{:.2} MiB of resident triangles and selection tables across all copies",
                    stream.triangle_bytes as f64 / 1048576.
                ));
            }
            ui.strong("In view");
            ui.add_space(8.);
        }
        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
            status(ui, studio, stats)
        });
    });
}

fn status(ui: &mut Ui, studio: &mut Studio, stats: &bevy_lodlets::LodModelStats) {
    if ui
        .small_button(if studio.editor.focus {
            "Show panels"
        } else {
            "Hide panels"
        })
        .clicked()
    {
        studio.editor.focus ^= true;
    }
    ui.separator();
    if let Some(job) = &studio.job {
        ui.spinner();
        ui.colored_label(
            MINT,
            format!(
                "{}  {:.1} s",
                job.label,
                job.started.elapsed().as_secs_f32()
            ),
        );
    }
    if let Some(doc) = studio.doc.as_ref() {
        let totals = |ui: &mut Ui| {
            if doc.source.is_some() {
                ui.label(format!("{} triangles", doc.parts.triangles));
            }
            if let Some(b) = &doc.baked {
                let prefix = if doc.source.is_some() { "·   " } else { "" };
                ui.weak(format!(
                    "{prefix}{} meshlets   ·   {} voxels   ·   {:.2} MiB textures",
                    b.meshlets,
                    b.voxels,
                    b.file()
                        .images()
                        .iter()
                        .flatten()
                        .map(|t| t.gpu_bytes(0))
                        .sum::<u64>() as f64
                        / 1048576.
                ))
                .on_hover_text("Stored totals across all baked levels");
            }
        };
        if ui.available_width() < 480. && doc.baked.is_some() {
            ui.weak("Model totals").on_hover_ui(|ui| {
                ui.horizontal(totals);
            });
        } else {
            totals(ui);
        }
        if doc.baked.is_some() {
            if doc.stale {
                ui.colored_label(GOLD, "Bake out of date");
            } else if doc.unexported {
                ui.colored_label(MINT, "Preview only");
            } else if doc.source.is_some() {
                ui.colored_label(MINT, "Up to date");
            }
        }
    }
    if studio.view.baked && stats.failed > 0 {
        ui.colored_label(GOLD, "GPU preparation failed. See terminal for details.");
    } else if studio.view.baked && (stats.ready == 0 || stats.waiting > 0) {
        ui.spinner();
        ui.label("Preparing preview…");
    } else if !studio.status.is_empty() {
        ui.add(Label::new(RichText::new(&studio.status).weak()).truncate())
            .on_hover_text(&studio.status);
    }
}

fn controls(ui: &mut Ui, view: &mut View, doc: &Document) {
    let two_rows = ui.available_width() < 520.;
    ui.horizontal_wrapped(|ui| {
        if ui
            .add_enabled(
                doc.source.is_some(),
                Button::selectable(!view.baked, "Original"),
            )
            .on_disabled_hover_text("Locate the original glTF file to compare")
            .clicked()
        {
            view.baked = false;
        }
        if ui
            .add_enabled(doc.baked.is_some(), Button::selectable(view.baked, "Baked"))
            .on_disabled_hover_text("Use Bake preview first")
            .clicked()
        {
            view.baked = true;
            view.isolate = false;
            if view.mode == Mode::Parts {
                view.mode = Mode::Default;
            }
        }
        if two_rows {
            lighting_button(ui, view);
            ui.end_row();
        } else {
            ui.separator();
        }
        for (mode, label, tip) in [
            (
                Mode::Default,
                "Default",
                "Daylight, sky and contact shading",
            ),
            (
                Mode::Reference,
                "Reference",
                "White light on a plain backdrop",
            ),
            (
                Mode::Parts,
                "Parts",
                "Inspect groups on the original geometry",
            ),
            (
                Mode::Wire,
                "Wire",
                "See the current triangles or voxel cells",
            ),
        ] {
            if ui
                .add_enabled(
                    mode != Mode::Parts || doc.source.is_some(),
                    Button::selectable(view.mode == mode, label),
                )
                .on_hover_text(tip)
                .on_disabled_hover_text("Requires the original glTF geometry")
                .clicked()
            {
                view.mode = mode;
                if mode == Mode::Parts {
                    view.baked = false;
                }
            }
        }
        if !two_rows {
            lighting_button(ui, view);
        }
    });
}

fn canvas(
    ui: &mut Ui,
    studio: &mut Studio,
    canvas: &Canvas,
    images: &mut Assets<BevyImage>,
    icon: TextureId,
    timings: &mut Timings,
) {
    let Some(doc) = studio.doc.as_deref() else {
        ui.add_space((ui.available_height() * 0.44 - 115.).max(0.));
        ui.vertical_centered(|ui| {
            ui.image((icon, Vec2::splat(112.)));
            ui.add_space(10.);
            ui.heading("Open a model to get started");
            ui.weak("Drop a .glb, .gltf or .lodlets file here");
            ui.add_space(10.);
            if ui
                .add_enabled(studio.job.is_none(), primary("Choose file…"))
                .clicked()
            {
                studio.action = Some(Action::Browse);
            }
        });
        return;
    };
    let view = &mut studio.view;
    controls(ui, view, doc);
    let size = vec2(ui.available_width(), (ui.available_height() - 36.).max(20.));
    let pixels = size * ui.ctx().pixels_per_point();
    let (width, height) = (pixels.x.round() as u32, pixels.y.round() as u32);
    if images
        .get(&canvas.image)
        .is_some_and(|i| i.width() != width || i.height() != height)
    {
        images
            .get_mut(&canvas.image)
            .unwrap()
            .resize(wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            });
    }
    let response = ui
        .add(Image::new((canvas.texture, size)).sense(Sense::click_and_drag()))
        .on_hover_cursor(CursorIcon::Grab);
    if view.navigate(&response, doc) {
        studio.editor.filter.clear();
        studio.editor.follow(doc, view);
        if view.selected.is_some() {
            view.mode = Mode::Parts;
        }
    }
    ui.horizontal(|ui| {
        if ui
            .button("Fit")
            .on_hover_text("Frame everything in view  ·  F")
            .clicked()
        {
            view.fit(doc, false);
        }
        ui.toggle_value(&mut view.spin, "Turntable")
            .on_hover_text("Space");
        ui.toggle_value(&mut timings.shown, "Timings")
            .on_hover_text("Show how long each frame takes");
        if ui.available_width() > 380. {
            ui.weak("Drag to orbit   ·   Right drag to pan   ·   Scroll to zoom");
        }
        if ui.available_width() > 85. {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.weak(format!(
                    "{:.2} units",
                    view.radius / super::preview::placement(doc).scale.x
                ));
            });
        }
    });
}

fn lighting_button(ui: &mut Ui, view: &mut View) {
    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
        let button = ui.button("Lighting  ⏷");
        Popup::from_toggle_button_response(&button)
            .align(RectAlign::BOTTOM_END)
            .close_behavior(PopupCloseBehavior::CloseOnClickOutside)
            .gap(4.)
            .show(|ui| lighting(ui, view));
    });
}

fn lighting(ui: &mut Ui, v: &mut View) {
    ui.set_width(244.);
    ui.add(
        Slider::new(&mut v.azimuth, -180.0..=180.0)
            .suffix("°")
            .text("Sun"),
    );
    ui.add(Slider::new(&mut v.light, 0.1..=2.).text("Intensity"));
    if v.mode == Mode::Default {
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut v.ground, "Ground");
            ui.checkbox(&mut v.shadows, "Shadows");
        });
    } else {
        ui.checkbox(&mut v.paper, "Light background");
    }
}

fn runtime_shader(ui: &mut Ui, view: &mut View, baked: &document::Baked) {
    if ui.ctx().content_rect().height() < 680. {
        let spacing = ui.spacing_mut();
        spacing.item_spacing.y = 3.;
        spacing.interact_size.y = 22.;
        spacing.button_padding.y = 3.;
    }
    section(ui, "Runtime Shader");
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().button_padding.x = 5.;
        for (name, preset) in PRESETS {
            ui.selectable_value(&mut view.quality, preset, name);
        }
    });
    ui.add_enabled_ui(baked.can_switch, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut view.handoff, HandoffMode::Auto, "Auto")
                .on_hover_text(
                    "Switch from meshlets to voxlets as the model gets smaller on screen",
                );
            ui.selectable_value(&mut view.handoff, HandoffMode::Mesh, "Meshlets")
                .on_hover_text("Keep triangles wherever the bake allows switching");
            ui.selectable_value(&mut view.handoff, HandoffMode::Voxels, "Voxlets")
                .on_hover_text("Use voxels wherever the bake allows switching");
        });
    });
    if !baked.can_switch {
        ui.weak(if baked.voxels == 0 {
            "Meshlets only. Bake a part with Both to compare."
        } else if baked.meshlets == 0 {
            "Voxlets only. Bake a part with Both to compare."
        } else {
            "Each part has one representation. Bake a part with Both to compare."
        });
    }
    ui.add(
        Slider::new(&mut view.detail, 1.0..=256.0)
            .logarithmic(true)
            .suffix("×")
            .text("LOD bias"),
    )
    .on_hover_text("Multiply the camera thresholds to see coarser detail without zooming out");
    ui.add_enabled(
        view.mode != Mode::Wire,
        Checkbox::new(&mut view.paint, "Color by representation"),
    )
    .on_hover_text("Orange meshlets and blue voxlets");
    ui.separator();
    section(ui, "Pixel thresholds");
    pixel_thresholds(ui, view, baked);
}

fn pixel_thresholds(ui: &mut Ui, view: &mut View, baked: &document::Baked) {
    fn threshold(ui: &mut Ui, value: &mut f32, label: &str, enabled: bool) -> Response {
        ui.add_enabled(enabled, Slider::new(value, 0.0..=20.).text(label))
    }

    // Keep two-digit values from widening the panel while dragging.
    ui.spacing_mut().button_padding.x = 4.;
    ui.spacing_mut().slider_width = (ui.available_width() - 148.).clamp(44., 134.);
    let shadows = view.shadows_enabled();
    let auto = baked.can_switch && view.handoff == HandoffMode::Auto;
    let q = &mut view.quality;
    ui.strong("Camera")
        .on_hover_text("Screen pixels, scaled by LOD bias");
    threshold(ui, &mut q.triangle_error, "Triangle error", baked.meshlets > 0)
        .on_hover_text("Allowed error in pixels. Raise to draw fewer triangles. Zero keeps full detail and disables fading.")
        .on_disabled_hover_text("This bake has no meshlets");
    threshold(ui, &mut q.voxel_size, "Voxel size", baked.voxels > 0)
        .on_hover_text("Target cell width in pixels. Raise to use coarser levels. Zero uses the finest baked level.")
        .on_disabled_hover_text("This bake has no voxlets");
    threshold(ui, &mut q.voxel_switch, "Switch", auto)
        .on_hover_text("Width of the finest voxel in pixels halfway through the transition. Raise to switch closer to the camera. Each rule’s Switch scale multiplies this value.")
        .on_disabled_hover_text("Requires Auto and a part that can switch");
    threshold(ui, &mut q.fade_out, "Fade", baked.can_fade && q.triangle_error > 0.)
        .on_hover_text("Width in pixels where a meshlet-only placement is half faded. Raise to hide small details sooner. Zero keeps them visible.")
        .on_disabled_hover_text("Requires a meshlet-only part with fading enabled and a nonzero triangle error");

    ui.separator();
    ui.strong("Shadows")
        .on_hover_text("Shadow map pixels, independent of LOD bias");
    let inactive = |reason| {
        if shadows {
            reason
        } else {
            "Use Default view and enable Shadows in Lighting"
        }
    };
    let triangles = shadows && baked.meshlets > 0 && q.triangle_error > 0.;
    let voxels = shadows && baked.voxels > 0 && q.voxel_size > 0.;
    threshold(
        ui,
        &mut q.shadow_triangle_error,
        "Triangle error",
        triangles,
    )
    .on_hover_text(
        "Raise to simplify shadow geometry. Thin branches and leaves may stop casting shadows.",
    )
    .on_disabled_hover_text(inactive(
        "Requires meshlets and a nonzero camera triangle error",
    ));
    threshold(ui, &mut q.shadow_voxel_size, "Voxel size", voxels)
        .on_hover_text(
            "Raise to draw shadows with coarser voxels. Larger cells can make shadows look blocky.",
        )
        .on_disabled_hover_text(inactive("Requires voxlets and a nonzero camera voxel size"));
    threshold(ui, &mut q.shadow_switch, "Switch", shadows && auto)
        .on_hover_text("Raise to let shadows switch to voxlets before the camera does. Zero follows the camera.")
        .on_disabled_hover_text(inactive("Requires Auto and a part that can switch"));
}

fn left(ui: &mut Ui, studio: &mut Studio) {
    let v = &mut studio.view;
    ui.spacing_mut().slider_width = (ui.available_width() - 128.).clamp(55., 134.);
    ui.heading("View");
    let Some(doc) = studio.doc.as_deref_mut() else {
        ui.weak("Orbit, light and inspect the model here.");
        return;
    };
    ui.separator();
    if v.baked
        && let Some(baked) = &doc.baked
    {
        ui.scope(|ui| runtime_shader(ui, v, baked));
        ui.separator();
    }
    if doc.source.is_some() {
        let by = doc.parts.by;
        inspect::parts(ui, doc, v, &mut studio.editor);
        if by != doc.parts.by {
            studio.groups_id += 1;
        }
    }
}

fn shortcuts(ctx: &Context, studio: &mut Studio) {
    if ctx.egui_wants_keyboard_input() || studio.editor.yaml.is_some() {
        return;
    }
    let pressed = |key| ctx.input(|i| i.key_pressed(key));
    let v = &mut studio.view;
    let Some(doc) = studio.doc.as_deref_mut() else {
        if ctx.input(|i| i.modifiers.command) && pressed(Key::O) {
            studio.action = Some(Action::Browse);
        }
        return;
    };
    if ctx.input(|i| i.modifiers.command) {
        if pressed(Key::Z) && studio.job.is_none() {
            doc.history(ctx.input(|i| i.modifiers.shift));
            studio.groups_id += 1;
        }
        if studio.job.is_none() {
            if pressed(Key::O) {
                studio.action = Some(Action::Browse);
            }
            if pressed(Key::S) {
                studio.action = Some(Action::SaveRecipe);
            }
            if doc.plan.is_ok() && pressed(Key::B) {
                studio.action = Some(Action::Bake);
            }
        }
        return;
    }
    if pressed(Key::F) {
        v.fit(doc, false);
    }
    if pressed(Key::Space) {
        v.spin ^= true;
    }
    if v.reach(doc) > 0. {
        let held = |key| f32::from(u8::from(ctx.input(|i| i.key_down(key))));
        let right = held(Key::D) - held(Key::A);
        let forward = held(Key::W) - held(Key::S);
        v.walk(right, forward, ctx.input(|i| i.stable_dt));
    }
    if pressed(Key::Escape) {
        v.selected = None;
        v.isolate = false;
    }
    if pressed(Key::I) && !v.baked && v.selected.is_some() {
        v.isolate ^= true;
    }
    if pressed(Key::C) && doc.source.is_some() && doc.baked.is_some() {
        v.baked ^= true;
        v.isolate = false;
        if v.mode == Mode::Parts {
            v.mode = Mode::Default;
        }
    }
}

pub fn draw(
    (mut settings, stats, mut timings, progress): (
        ResMut<bevy_lodlets::LodModelSettings>,
        Res<bevy_lodlets::LodModelStats>,
        ResMut<Timings>,
        Res<crowd::Progress>,
    ),
    mut context: Single<&mut EguiContext, With<PrimaryEguiContext>>,
    mut studio: ResMut<Studio>,
    canvas_image: Res<Canvas>,
    mut images: ResMut<Assets<BevyImage>>,
    time: Res<Time>,
    mut icons: Local<Option<[TextureHandle; 2]>>,
) {
    let ctx = context.get_mut();
    let [toolbar, welcome] = icons.get_or_insert_with(|| {
        theme(ctx);
        super::icon::textures(ctx)
    });
    let studio = &mut *studio;
    shortcuts(ctx, studio);
    if studio.view.spin {
        studio.view.yaw += time.delta_secs() * 0.4;
    }
    let mut root = Ui::new(
        ctx.clone(),
        "studio".into(),
        UiBuilder::new()
            .layer_id(LayerId::background())
            .max_rect(ctx.content_rect()),
    );
    let bar = Frame::NONE
        .fill(BASE)
        .inner_margin(Margin::symmetric(14, 0));
    Panel::top("top")
        .frame(bar)
        .exact_size(54.)
        .resizable(false)
        .show(&mut root, |ui| top(ui, studio, toolbar.id()));
    Panel::bottom("bottom")
        .frame(bar)
        .exact_size(34.)
        .resizable(false)
        .show(&mut root, |ui| bottom(ui, studio, &stats));
    if timings.shown && studio.doc.is_some() {
        let limited = settings.budget.target().is_some();
        Panel::bottom("timings")
            .frame(
                Frame::NONE
                    .fill(BASE)
                    .inner_margin(Margin::symmetric(14, 7)),
            )
            .exact_size(timings::HEIGHT)
            .resizable(false)
            .show(&mut root, |ui| {
                timings::strip(ui, &mut timings, studio.opened, &studio.view, limited)
            });
    }
    if let Some(error) = &studio.error {
        let mut close = false;
        Panel::top("error")
            .frame(Frame::NONE.fill(PANEL).inner_margin(10))
            .show(&mut root, |ui| {
                ui.horizontal(|ui| {
                    close = ui.button("Dismiss").clicked();
                    ui.colored_label(GOLD, error);
                });
            });
        if close {
            studio.error = None;
        }
    }
    let narrow = ctx.content_rect().width() < 1120.;
    if !studio.editor.focus && studio.doc.is_some() {
        let panel = Frame::NONE
            .fill(PANEL)
            .inner_margin(Margin::symmetric(13, 14));
        Panel::left("view")
            .default_size(if narrow { 225. } else { 263. })
            .size_range(210.0..=if narrow { 250. } else { 350. })
            .frame(panel)
            .show(&mut root, |ui| {
                ScrollArea::vertical().show(ui, |ui| {
                    left(ui, studio);
                    let doc = studio.doc.as_ref();
                    if studio.view.baked && doc.is_some_and(|d| d.baked.is_some()) {
                        ui.collapsing("Copies", |ui| copies(ui, &mut studio.view.crowd, &progress));
                    }
                    ui.collapsing("Rendering budgets", |ui| {
                        budgets(ui, &mut settings.budget, &stats)
                    });
                    ui.collapsing("World chunks", |ui| {
                        let mut enabled = settings.chunks.is_some();
                        ui.checkbox(&mut enabled, "Merge distant voxel models");
                        if enabled {
                            let c = settings.chunks.get_or_insert_default();
                            ui.add(
                                Slider::new(&mut c.edge, 0.01..=4.)
                                    .logarithmic(true)
                                    .text("Cell width"),
                            );
                            ui.add(Slider::new(&mut c.pixels, 0.25..=6.).text("Cell pixels"));
                            ui.checkbox(&mut c.debug, "Show merged cells in orange");
                            let t = stats.chunks;
                            ui.label(format!(
                                "{} models in {} chunks · {:.1} MiB",
                                t.members,
                                t.ready,
                                t.bytes as f64 / 1048576.
                            ));
                            ui.label("Needs several copies with whole-model voxels.");
                        } else {
                            settings.chunks = None;
                        }
                    });
                });
            });
        let width = (root.available_width() - 302.).clamp(290., 460.);
        Panel::right("recipe")
            .default_size(if narrow { 300. } else { 346. })
            .size_range(286.0..=width)
            .frame(panel)
            .show(&mut root, |ui| {
                ScrollArea::vertical().show(ui, |ui| recipe::panel(ui, studio));
            });
    }
    CentralPanel::default()
        .frame(
            Frame::NONE
                .fill(BASE)
                .inner_margin(Margin::symmetric(10, 8)),
        )
        .show(&mut root, |ui| {
            canvas(
                ui,
                studio,
                &canvas_image,
                &mut images,
                welcome.id(),
                &mut timings,
            )
        });
    recipe::modal(ctx, studio);
}

fn copies(ui: &mut Ui, crowd: &mut Crowd, progress: &crowd::Progress) {
    ui.spacing_mut().slider_width = (ui.available_width() - 130.).clamp(44., 134.);
    ui.add(
        Slider::new(&mut crowd.copies, 1..=crowd::MOST)
            .logarithmic(true)
            .text("Copies"),
    )
    .on_hover_text("Only for viewing. The recipe and the exported file stay the same.");
    ui.add_enabled_ui(crowd.copies > 1, |ui| {
        ui.add(
            Slider::new(&mut crowd.spacing, 0.2..=4.)
                .logarithmic(true)
                .max_decimals(2)
                .suffix("×")
                .text("Spacing"),
        )
        .on_hover_text("Distance between copies in widths of the model. They overlap below 1×.");
        ui.checkbox(&mut crowd.aligned, "Line up")
            .on_hover_text("Give all copies the same size and direction");
    });
    if progress.shown < crowd.copies {
        ui.label(format!("Showing {} copies so far", progress.shown));
        if progress.slow() {
            ui.weak(format!(
                "The rest wait until frames take less than {:.0} ms.",
                crowd::SLOWEST * 1e3
            ));
        }
    }
    if crowd.copies > 1 {
        ui.weak("W A S D moves through the copies. F shows all of them.");
    }
}

fn budgets(ui: &mut Ui, budget: &mut bevy_lodlets::LodBudget, stats: &bevy_lodlets::LodModelStats) {
    let mut time = budget.target_ms.is_some();
    ui.checkbox(&mut time, "Limit GPU time");
    if time {
        let ms = budget.target_ms.get_or_insert(10.);
        ui.add(Slider::new(ms, 1.0..=50.0).suffix(" ms"));
        let sharpen = &mut budget.sharpen;
        ui.checkbox(&mut sharpen.enabled, "Sharpen")
            .on_hover_text("Allow extra GPU time when screen motion is low. Detail within the ordinary budget recovers at any speed.");
        if sharpen.enabled {
            ui.add(
                Slider::new(&mut sharpen.extra_percent, 0..=100)
                    .text("Extra GPU time")
                    .suffix("%"),
            );
            for (label, duration, speed) in [
                ("Delay", &mut sharpen.delay, 10.),
                ("Target ramp", &mut sharpen.ramp, 25.),
            ] {
                ui.horizontal(|ui| {
                    ui.label(label);
                    let mut ms = duration.as_millis() as u64;
                    if ui
                        .add(DragValue::new(&mut ms).speed(speed).suffix(" ms"))
                        .changed()
                    {
                        *duration = std::time::Duration::from_millis(ms);
                    }
                });
            }
        }
        let timing = stats.timing;
        if timing.unsupported {
            ui.label("GPU timer unavailable");
        } else if let Some(cost) = timing.measured_ms {
            let percent = 100. * (1. - timing.pressure());
            if let (Some(_), Some(target)) = (timing.sharpen_step, timing.target_ms) {
                ui.weak(format!("Sharpen active · {target:.2} ms target"));
            }
            ui.label(format!("{cost:.2} ms · {percent:.0}% detail"));
            if timing.met() == Some(false) {
                ui.weak("Above target");
            }
        }
    } else {
        budget.target_ms = None;
    }
    let mut memory = budget.memory_bytes.is_some();
    ui.checkbox(&mut memory, "Limit GPU memory");
    if memory {
        let mut mib = budget.memory_limit().unwrap_or(1024 << 20) >> 20;
        let least = bevy_lodlets::LodBudget::LEAST_MEMORY >> 20;
        ui.add(
            Slider::new(&mut mib, least..=8192)
                .logarithmic(true)
                .suffix(" MiB"),
        );
        budget.memory_bytes = Some(mib << 20);
        ui.label(format!(
            "{} MiB used · {} MiB pinned",
            stats.memory.total() >> 20,
            stats.pinned_bytes >> 20
        ));
        if stats.memory.total() > (mib << 20) {
            ui.weak("Above target");
        }
    } else {
        budget.memory_bytes = None;
    }
}
