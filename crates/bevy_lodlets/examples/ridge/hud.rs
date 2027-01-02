//! Shows what is drawn, how much is loaded and which keys to press.
use super::Walk;
use bevy::{
    prelude::*,
    render::{Render, RenderApp},
};
use bevy_lodlets::{LodModelSettings, LodModelStats};
use std::sync::{Arc, Mutex};

const KEYS: &str = "\
Space  Pause or resume     Arrows  Trail     Drag, WASD, Q/E  Look and fly     Shift  Faster
R  Trail     O  Overlook     P  Pines     F  Far view     V  Leaves as voxels     1 2 3 4  Quality
C  Meshlets in orange, voxels in blue, far meshes in pink     H  Hide     Esc  Exit";

/// The latest numbers from the render world, which runs beside the main one.
#[derive(Resource, Clone, Default)]
struct Latest(Arc<Mutex<LodModelStats>>);

#[derive(Component)]
struct Readout;

/// Marks the readout, keyboard shortcuts and quality controls so H can hide or show them together.
#[derive(Component, Clone, Default)]
#[require(Visibility)]
pub struct Panel;

pub fn install(app: &mut App) {
    let latest = Latest::default();
    app.insert_resource(latest.clone())
        .add_systems(Startup, setup)
        .add_systems(Update, update);
    app.sub_app_mut(RenderApp)
        .insert_resource(latest)
        .add_systems(Render, |stats: Res<LodModelStats>, latest: Res<Latest>| {
            *latest.0.lock().unwrap() = *stats;
        });
}

fn setup(mut commands: Commands) {
    let panel = |top, bottom| {
        (
            Panel,
            Node {
                position_type: PositionType::Absolute,
                left: px(20),
                top,
                bottom,
                padding: UiRect::axes(px(16), px(12)),
                border_radius: BorderRadius::all(px(9)),
                ..default()
            },
            BackgroundColor(Color::srgba(0.04, 0.09, 0.1, 0.9)),
            TextFont::from_font_size(14.),
            TextColor(Color::srgb(0.96, 0.97, 0.91)),
        )
    };
    commands.spawn((panel(px(20), auto()), Text::default(), Readout));
    commands.spawn((panel(auto(), px(20)), Text::new(KEYS)));
}

fn mebibytes(bytes: u64) -> f32 {
    bytes as f32 / (1 << 20) as f32
}

/// Shows total GPU memory use, how much lighting uses and how much room remains for extra model
/// detail. Without a shared budget, `streaming` sets the model limit in bytes.
fn memory(stats: &LodModelStats, streaming: u64) -> String {
    let used = stats.memory;
    let limit = stats.memory_limit;
    let mut text = format!("Total {:.0}", mebibytes(used.total()));
    if let Some(limit) = limit {
        text += &format!(" of {:.0}", mebibytes(limit));
    }
    text += " MiB";
    let over = limit.map_or(0, |limit| used.over(limit));
    if over > 0 {
        text += &format!("    {:.1} MiB over budget", mebibytes(over));
    }

    let lighting = used.lighting;
    text += &format!("\nLighting {:.0} MiB", mebibytes(lighting.total()));
    if lighting.unused > 0 {
        text += &format!(", {:.0} unused", mebibytes(lighting.unused));
    }
    let models = limit.map_or(streaming, |limit| used.for_models(limit));
    let detail = models.saturating_sub(stats.pinned_bytes);
    text + &format!("    Room for detail {:.0} MiB", mebibytes(detail))
}

fn update(
    walk: Res<Walk>,
    latest: Res<Latest>,
    settings: Res<LodModelSettings>,
    mut readout: Single<&mut Text, With<Readout>>,
    mut panels: Query<&mut Visibility, With<Panel>>,
) {
    let shown = match walk.show_text {
        true => Visibility::Inherited,
        false => Visibility::Hidden,
    };
    for mut panel in &mut panels {
        panel.set_if_neq(shown);
    }

    let stats = *latest.0.lock().unwrap();
    let gpu = match settings.budget.target() {
        None => "GPU time budget off".into(),
        Some(_) if stats.timing.unsupported => "GPU timing unavailable".into(),
        Some(base) => {
            let timing = stats.timing;
            let target = timing.target_ms.unwrap_or(base);
            let steps = lodlets::budget::Timing::STEPS;
            let extra = (target - base).max(0.);
            let detail = match timing.sharpen_step {
                Some(0.) => format!("Sharpen +{extra:.1} ms    at selected quality"),
                Some(step) => format!("Sharpen +{extra:.1} ms    step {step:.1}/{steps}"),
                None => format!("step {}/{steps}", timing.step),
            };
            match timing.measured_ms {
                Some(ms) => format!("GPU {ms:.2} of {target:.2} ms    {detail}"),
                None => format!("GPU measuring    target {target:.2} ms"),
            }
        }
    };
    let memory = memory(&stats, settings.streaming.memory_bytes);
    let place = if walk.survey.is_some() {
        "Far view".into()
    } else if walk.flight.is_some() {
        "Flying".into()
    } else {
        format!("Trail, {:.0}%", 100. * walk.position())
    };
    let paused = if walk.paused { "    Paused" } else { "" };
    let text = format!(
        "{place}, {} x {} pixels{paused}\n\
         {} meshlets in {} selection rounds, {} parts as voxels, {} far meshes\n\
         Resident {:.0} MiB, {} loading, {} parts coarser than wanted\n\
         {gpu}\n{memory}",
        walk.size.x,
        walk.size.y,
        stats.camera_meshlets,
        stats.rounds,
        stats.camera_voxels,
        stats.far_draws,
        mebibytes(stats.resident_bytes),
        stats.streaming.jobs,
        stats.streaming.coarse_parts,
    );
    if readout.0 != text {
        readout.0 = text;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_lodlets::{LodLightMemory, LodMemory};

    #[test]
    fn memory_shows_lighting_room_and_shortfall() {
        let streaming = 256 << 20;
        let mut stats = LodModelStats {
            pinned_bytes: 6 << 20,
            memory: LodMemory {
                models: 100 << 20,
                lists: 20 << 20,
                lighting: LodLightMemory {
                    grids: 14 << 20,
                    scratch: 32 << 20,
                    ..default()
                },
                ..default()
            },
            ..default()
        };
        assert_eq!(
            memory(&stats, streaming),
            "Total 166 MiB\nLighting 46 MiB    Room for detail 250 MiB"
        );
        stats.memory_limit = Some(192 << 20);
        assert_eq!(
            memory(&stats, streaming),
            "Total 166 of 192 MiB\nLighting 46 MiB    Room for detail 120 MiB"
        );
        // The 32 MiB of unused lighting still count toward the total but can go to model detail.
        stats.memory.lighting.unused = 32 << 20;
        assert_eq!(
            memory(&stats, streaming),
            "Total 166 of 192 MiB\nLighting 46 MiB, 32 unused    Room for detail 152 MiB"
        );
        stats.memory_limit = Some(16 << 20);
        assert_eq!(
            memory(&stats, streaming),
            "Total 166 of 16 MiB    150.0 MiB over budget\n\
             Lighting 46 MiB, 32 unused    Room for detail 0 MiB"
        );
    }
}
