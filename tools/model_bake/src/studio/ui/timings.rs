use super::*;
use crate::studio::timings::{PARTS, Recent, SPAN, Scene, Series, Timings};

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

/// Describe the preview settings saved with Remember.
fn settings(view: &View) -> String {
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
    if view.crowd.copies > 1 {
        text += &format!(", {} copies", view.crowd.copies);
    }
    text
}

/// Show one-second averages, a comparison and five seconds of history.
/// Set `limited` to disable Split while a GPU time limit is active.
pub(super) fn strip(ui: &mut Ui, timings: &mut Timings, opened: u64, view: &View, limited: bool) {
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
            ui.horizontal(|ui| split(ui, timings, view.baked, limited));
            ui.horizontal(|ui| compare(ui, timings, opened, view, limited));
        });
        graph(ui, timings, vec2(graph_width, HEIGHT - 14.));
    });
}

fn totals(ui: &mut Ui, timings: &Timings) {
    let now = timings.now;
    let value = |ui: &mut Ui, name: &str, series: &Series, more: &dyn Fn(Recent) -> String| {
        ui.weak(name);
        match series.recent(now) {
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
            "Time the GPU takes to draw the preview, without Studio's panels. \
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

fn split(ui: &mut Ui, timings: &mut Timings, baked: bool, limited: bool) {
    if timings.unsupported {
        return;
    }
    ui.add_enabled(
        baked && !limited,
        Checkbox::new(&mut timings.split, "Split"),
    )
    .on_hover_text(
        "Measure triangles, voxels and shadows separately. \
         This can make the whole frame a little slower.",
    )
    .on_disabled_hover_text(if limited {
        "Turn off Limit GPU time first. Measuring the parts would change what the limit measures."
    } else {
        "Show the baked model to split its time"
    });
    if !(timings.split && baked && !limited) {
        return;
    }

    if timings.incomplete {
        ui.colored_label(GOLD, "Incomplete: too many steps to time")
            .on_hover_text(
                "LODlets draws this scene in many rounds because its draw lists are short. \
                 Raise the GPU memory limit or show fewer copies to see the parts.",
            );
        return;
    }

    // Estimate Rest by subtracting the three groups from the total GPU time.
    let recent = |series: &Series| series.recent(timings.now).map(|recent| recent.mean);
    let parts = timings.parts.each_ref().map(recent);
    let (Some(whole), [Some(triangles), Some(voxels), Some(shadows)]) =
        (recent(&timings.gpu), parts)
    else {
        ui.weak("measuring…");
        return;
    };
    let rest = (whole - triangles - voxels - shadows).max(0.);
    let names = PARTS.into_iter().chain(["Rest"]);
    for (name, value) in names.zip([triangles, voxels, shadows, rest]) {
        ui.weak(name);
        let label = ui.label(ms(value));
        if name == "Rest" {
            label.on_hover_text("Lighting, sky, ground and effects that Bevy draws");
        }
    }
}

fn compare(ui: &mut Ui, timings: &mut Timings, opened: u64, view: &View, limited: bool) {
    let scene = Scene::new(opened, timings.split && !limited, view);
    if ui
        .button("Remember")
        .on_hover_text(
            "Keep the averages of the last second and show the difference to them. \
             Wait a second after changing a setting.",
        )
        .clicked()
    {
        timings.remember(settings(view), scene.clone());
    }
    let (Some(old), Some(new)) = (&timings.remembered, timings.difference(&scene)) else {
        return;
    };
    ui.strong(format!("{} ({:+.0}%)", change(new.whole), new.percent));
    ui.weak(format!(
        "{} since {}, which took {}",
        timings.main().0,
        old.label,
        ms(old.whole)
    ));
    if new.moved {
        ui.colored_label(GOLD, "The scene changed too")
            .on_hover_text(
                "The camera, light, copies, model or Split isn't the same as when you chose \
                 Remember, so the difference isn't only about the settings.",
            );
    } else if let Some(parts) = new.parts.filter(|_| ui.available_width() > 330.) {
        for (name, value) in PARTS.into_iter().zip(parts) {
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
    let mut view = View {
        baked: true,
        ..View::default()
    };
    assert_eq!(settings(&view), "Max");
    view.quality = ViewQuality::LOW;
    view.crowd.copies = 400;
    assert_eq!(settings(&view), "Low, 400 copies");
    view.quality.voxel_size += 1.;
    view.handoff = HandoffMode::Voxels;
    assert_eq!(settings(&view), "Custom, voxlets, 400 copies");
}

#[test]
fn the_graph_scale_is_a_round_number() {
    for (most, top) in [(0., 0.1), (0.7, 1.), (3., 5.), (16.7, 20.), (64., 100.)] {
        assert!((round_up(most) - top).abs() < 1e-4, "{most}");
    }
}
