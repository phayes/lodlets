use super::*;
use crate::studio::timings::{PARTS, Recent, SPAN, Scene, Series, Timings};
use bevy_lodlets::LodBudget;

/// Height of the Timings panel in UI points.
pub(super) const HEIGHT: f32 = 98.;

/// Format milliseconds with an extra decimal place for short durations.
fn ms(value: f32) -> String {
    let digits = if value < 9.995 { 2 } else { 1 };
    format!("{value:.digits$} ms")
}

/// Show a sign even without colour. Use ± for changes smaller than 0.005 ms.
fn change(value: f32) -> String {
    let sign = match value {
        _ if value.abs() < 0.005 => "±",
        _ if value < 0. => "−",
        _ => "+",
    };
    format!("{sign}{}", ms(value.abs()))
}

/// Return “Original” or describe the baked model's settings and copy count.
fn settings(scene: &Scene) -> String {
    let view = &scene.view;
    if !view.baked {
        return "Original".into();
    }
    let preset = PRESETS.iter().find(|(_, own)| *own == view.quality);
    let mut text = preset.map_or("Custom", |(name, _)| name).to_string();
    match view.handoff {
        HandoffMode::Auto => {}
        HandoffMode::Mesh => text += ", meshlets",
        HandoffMode::Voxels => text += ", voxlets",
    }
    if view.detail > 1. {
        text += &format!(", bias {:.1}×", view.detail);
    }
    if scene.budget.target().is_some() {
        text += ", time limit";
    }
    if scene.budget.memory_bytes.is_some() {
        text += ", memory limit";
    }
    if scene.chunks.is_some() {
        text += ", world chunks";
    }
    if scene.shown > 1 {
        text += &format!(", {} copies", scene.shown);
    }
    text
}

/// Show one-second averages, a saved comparison and five seconds of frame history.
/// Pass the active budget and set `baked` when showing the baked model. A GPU time
/// limit disables the breakdown by drawing step.
pub(super) fn strip(ui: &mut Ui, timings: &mut Timings, baked: bool, budget: &LodBudget) {
    let graph_width = (ui.available_width() * 0.34).clamp(160., 420.);
    ui.horizontal(|ui| {
        let size = vec2(
            ui.available_width() - graph_width - 14.,
            ui.available_height(),
        );
        ui.allocate_ui_with_layout(size, Layout::top_down(Align::LEFT), |ui| {
            ui.set_width(size.x);
            ui.spacing_mut().item_spacing.y = 3.;
            ui.spacing_mut().button_padding.y = 3.;
            ui.horizontal(|ui| totals(ui, timings));
            ui.horizontal(|ui| split(ui, timings, baked, budget));
            ui.horizontal(|ui| compare(ui, timings));
        });
        graph(ui, timings, vec2(graph_width, HEIGHT - 14.));
    });
}

fn totals(ui: &mut Ui, timings: &Timings) {
    let value = |ui: &mut Ui, name: &str, series: &Series, more: &dyn Fn(Recent) -> String| {
        ui.weak(name);
        match timings.recent(series) {
            Some(recent) => {
                ui.strong(ms(recent.mean));
                ui.weak(format!("{}slowest {}", more(recent), ms(recent.slowest)))
            }
            None => ui.weak("measuring…"),
        }
    };
    if timings.unsupported {
        ui.colored_label(GOLD, "This GPU can't measure its own time.");
    } else {
        value(ui, "GPU", &timings.gpu, &|_| String::new()).on_hover_text(
            "Time the GPU takes to draw the preview. It leaves out Studio's panels and the work \
             to load detail, build far meshes and merge world chunks. \
             The average and the slowest frame of the last second.",
        );
        ui.separator();
    }
    value(ui, "Frame", &timings.frame, &|recent| {
        format!("{:.0} fps · ", 1e3 / recent.mean.max(1e-3))
    })
    .on_hover_text("Time from one frame to the next. It includes waiting for the screen.");
    if ui.available_width() > 200. {
        ui.separator();
        value(ui, "LODlets CPU", &timings.cpu, &|_| String::new()).on_hover_text(
            "CPU time that LODlets takes to load detail and prepare each frame. \
             Bevy and Studio take more.",
        );
    }
}

fn split(ui: &mut Ui, timings: &mut Timings, baked: bool, budget: &LodBudget) {
    if timings.unsupported {
        return;
    }
    let limited = budget.target().is_some();
    ui.add_enabled(
        baked && !limited,
        Checkbox::new(&mut timings.split, "Split"),
    )
    .on_hover_text(
        "Estimate the time for triangles, voxels and shadows separately. \
         This can make the whole frame a little slower. \
         On Apple GPUs, time to choose what to draw can count towards the next part.",
    )
    .on_disabled_hover_text(if limited {
        "Turn off Limit GPU time first. Measuring the parts would change what the limit measures."
    } else {
        "Show the baked model to split its time"
    });
    if !(timings.split && baked && !limited) {
        return;
    }

    if timings.incomplete() {
        let advice = if budget.memory_bytes.is_some() {
            "Raise or turn off the GPU memory limit, or show fewer copies, to see the parts."
        } else {
            "Show fewer copies to see the parts."
        };
        ui.colored_label(GOLD, "Incomplete: too many steps to time")
            .on_hover_text(format!(
                "LODlets draws this scene in many rounds because it doesn't fit in the draw lists. \
                 {advice}"
            ));
        return;
    }

    let recent = timings.recent(&timings.gpu);
    let Some(parts) = recent.and_then(|recent| recent.parts) else {
        ui.weak("measuring…");
        return;
    };
    for (name, value) in PARTS.into_iter().zip(parts) {
        ui.weak(name);
        let label = ui.label(ms(value));
        if name == "Rest" {
            label.on_hover_text("Lighting, sky, ground and effects that Bevy draws");
        }
    }
}

fn compare(ui: &mut Ui, timings: &mut Timings) {
    let still = timings.current().is_some();
    if ui
        .add_enabled(still, Button::new("Remember"))
        .on_hover_text(
            "Keep the averages of the last second and show the difference to them. \
             Wait a second after changing a setting.",
        )
        .on_disabled_hover_text("Wait until the camera stands still and no more copies arrive")
        .clicked()
    {
        timings.remember();
    }
    if !still {
        ui.weak("To compare, keep the camera still and wait for the copies.");
        return;
    }
    let (Some(old), Some(new)) = (&timings.remembered, timings.difference()) else {
        return;
    };
    let label = settings(&old.scene);
    ui.strong(format!("{} ({:+.0}%)", change(new.whole), new.percent));
    ui.weak(format!(
        "{} since {label}, which took {}",
        timings.main().0,
        ms(old.whole)
    ));
    if new.moved {
        ui.colored_label(GOLD, "The scene changed too")
            .on_hover_text(
                "The difference isn't only about the settings. Something else changed since you \
                 chose Remember: the model or its bake, the number or layout of the copies, \
                 the camera, the view mode, the light, the size of the preview, or Split.",
            );
    } else if let Some(parts) = new.parts.filter(|_| ui.available_width() > 330.) {
        for (name, value) in PARTS.into_iter().zip(parts).take(3) {
            ui.weak(name);
            ui.label(change(value));
        }
    }
}

/// Round the graph ceiling up to 1, 2 or 5 times a power of ten, with a minimum of 0.1 ms.
fn round_up(most: f32) -> f32 {
    let power = 10f32.powf(most.max(0.1).log10().floor());
    let steps = [1., 2., 5., 10.].map(|step| step * power);
    steps.into_iter().find(|&s| s >= most).unwrap_or(steps[3])
}

fn graph(ui: &mut Ui, timings: &Timings, size: Vec2) {
    let (name, series) = timings.main();
    let (rect, response) = ui.allocate_exact_size(size, Sense::hover());
    response.on_hover_text(format!(
        "{name} time of every frame in the last {SPAN:.0} seconds"
    ));
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 3., PANEL);

    // Reserve space above the graph for the time scale and history length.
    let plot = rect.shrink2(vec2(6., 4.)).with_min_y(rect.top() + 17.);
    let most = series.points(timings.now).map(|(_, ms)| ms);
    let top = round_up(most.fold(0., f32::max));
    let line = series.points(timings.now).map(|(age, ms)| {
        pos2(
            plot.right() - (age / SPAN) as f32 * plot.width(),
            plot.bottom() - ms / top * plot.height(),
        )
    });
    for y in [plot.top(), plot.bottom()] {
        painter.hline(plot.x_range(), y, Stroke::new(1., EDGE));
    }
    painter.add(Shape::line(line.collect(), Stroke::new(1.5, INK)));

    let font = FontId::proportional(11.5);
    let scale = format!("{name}, 0 to {top} ms");
    let corners = [
        (rect.left_top(), Align2::LEFT_TOP, scale),
        (
            rect.right_top(),
            Align2::RIGHT_TOP,
            format!("last {SPAN:.0} s"),
        ),
    ];
    for (corner, align, text) in corners {
        let inset = if align == Align2::LEFT_TOP { 6. } else { -6. };
        painter.text(corner + vec2(inset, 2.), align, text, font.clone(), SUB);
    }
}

#[test]
fn differences_show_their_sign_and_name_the_settings() {
    assert_eq!(change(-6.2), "−6.20 ms");
    assert_eq!(change(12.34), "+12.3 ms");
    assert_eq!(change(0.001), "±0.00 ms");
    let mut scene = Scene::default();
    assert_eq!(settings(&scene), "Original");
    scene.view.baked = true;
    assert_eq!(settings(&scene), "Max");

    // The label counts only copies present when the frame was timed.
    scene.view.quality = ViewQuality::LOW;
    scene.view.crowd.copies = 10_000;
    scene.shown = 400;
    assert_eq!(settings(&scene), "Low, 400 copies");
    scene.view.quality.voxel_size += 1.;
    scene.view.handoff = HandoffMode::Voxels;
    scene.budget.memory_bytes = Some(1 << 30);
    assert_eq!(
        settings(&scene),
        "Custom, voxlets, memory limit, 400 copies"
    );
}

#[test]
fn the_graph_scale_is_a_round_number() {
    for (most, top) in [(0., 0.1), (0.7, 1.), (3., 5.), (16.7, 20.), (64., 100.)] {
        assert!((round_up(most) - top).abs() < 1e-4, "{most}");
    }
}
