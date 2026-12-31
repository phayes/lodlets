//! Choose a preset to balance detail and speed, then fine-tune the scene and shadows.
mod budgets;
mod sharpen;
use super::{Walk, compare, hud::Panel};
use bevy::{
    feathers::{
        FeathersPlugins,
        containers::{pane_body, pane_header},
        controls::{ButtonVariant, FeathersButton, FeathersSlider},
        dark_theme::create_dark_theme,
        display::{caption, label, label_dim},
        theme::UiTheme,
    },
    input_focus::{InputFocus, tab_navigation::TabGroup},
    picking::hover::Hovered,
    prelude::*,
    text::TextReadWriteMode,
    ui_widgets::{Activate, SliderPrecision, SliderStep, SliderValue, ValueChange},
};
use bevy_lodlets::{LodModelSettings, LodQuality};

const PRESETS: [(&str, LodQuality); 4] = [
    ("Max", LodQuality::MAX),
    ("High", LodQuality::HIGH),
    ("Medium", LodQuality::MEDIUM),
    ("Low", LodQuality::LOW),
];

const CAMERA: [Knob; 5] = [
    Knob::VoxelSwitch,
    Knob::FarSwitch,
    Knob::TriangleError,
    Knob::VoxelSize,
    Knob::FadeOut,
];
const SHADOWS: [Knob; 3] = [
    Knob::ShadowTriangleError,
    Knob::ShadowVoxelSize,
    Knob::ShadowSwitch,
];

/// The setting controlled by one slider.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq)]
enum Knob {
    #[default]
    VoxelSwitch,
    FarSwitch,
    TriangleError,
    VoxelSize,
    FadeOut,
    ShadowTriangleError,
    ShadowVoxelSize,
    ShadowSwitch,
    FarCells,
    Memory,
}

impl Knob {
    /// The label, range and number of decimal places shown on the slider.
    fn describe(self) -> (&'static str, [f32; 2], i32) {
        match self {
            // At zero, distant trees would keep using triangles instead of voxels (3D blocks).
            Self::VoxelSwitch => ("Switch to voxels", [0.25, 6.], 2),
            Self::FarSwitch => ("Switch to far mesh", [0.25, 10.], 2),
            Self::TriangleError => ("Triangle error", [0.25, 16.], 2),
            Self::VoxelSize => ("Voxel size", [0.5, 8.], 2),
            Self::FadeOut => ("Fade out", [0., 10.], 2),
            Self::ShadowTriangleError => ("Triangle error", [0.25, 16.], 2),
            Self::ShadowVoxelSize => ("Voxel size", [0.5, 16.], 2),
            Self::ShadowSwitch => ("Early voxels", [0., 16.], 2),
            Self::FarCells => ("Cell width scale", [0.5, 4.], 2),
            Self::Memory => ("Streaming, MiB", [32., 1024.], 0),
        }
    }

    /// Defer costly changes until you release the slider.
    fn waits(self) -> bool {
        matches!(self, Self::FarCells | Self::Memory)
    }

    fn get(self, quality: &LodQuality, settings: &LodModelSettings) -> f32 {
        let view = &quality.view;
        match self {
            Self::VoxelSwitch => view.voxel_switch,
            Self::FarSwitch => view.far_switch,
            Self::TriangleError => view.triangle_error,
            Self::VoxelSize => view.voxel_size,
            Self::FadeOut => view.fade_out,
            Self::ShadowTriangleError => view.shadow_triangle_error,
            Self::ShadowVoxelSize => view.shadow_voxel_size,
            Self::ShadowSwitch => view.shadow_switch,
            Self::FarCells => quality.far.pitch_scale,
            Self::Memory => (settings.streaming.memory_bytes >> 20) as f32,
        }
    }

    fn set(self, value: f32, quality: &mut LodQuality, settings: &mut LodModelSettings) {
        let view = &mut quality.0.view;
        match self {
            Self::VoxelSwitch => view.voxel_switch = value,
            Self::FarSwitch => view.far_switch = value,
            Self::TriangleError => view.triangle_error = value,
            Self::VoxelSize => view.voxel_size = value,
            Self::FadeOut => view.fade_out = value,
            Self::ShadowTriangleError => view.shadow_triangle_error = value,
            Self::ShadowVoxelSize => view.shadow_voxel_size = value,
            Self::ShadowSwitch => view.shadow_switch = value,
            Self::FarCells => quality.0.far.pitch_scale = value,
            Self::Memory => settings.streaming.memory_bytes = (value as u64) << 20,
        }
    }
}

/// The index of the preset this button applies.
#[derive(Component, Clone, Copy, Default)]
struct Preset(usize);

/// The heading shows the matching preset or “Custom” if none matches.
#[derive(Component, Clone, Default)]
struct Current;

#[derive(Component, Clone, Default)]
struct Root;

/// Input the camera should ignore while you use the panel.
#[derive(Resource, Default)]
pub struct Taken {
    /// A drag that starts on the panel stays with it even if the pointer moves outside.
    pub drag: bool,
    /// Scrolling over the panel leaves the zoom unchanged.
    pub scroll: bool,
    /// While a control has focus, Space and the arrow keys are reserved for the panel.
    pub keys: bool,
    /// While editing numbers, leave all keyboard input to the field.
    pub typing: bool,
}

pub fn install(app: &mut App) {
    app.add_plugins(FeathersPlugins)
        .insert_resource(UiTheme(create_dark_theme()))
        .init_resource::<Taken>()
        .add_systems(
            Startup,
            |mut commands: Commands, settings: Res<LodModelSettings>| {
                let values = budgets::Values::new(&settings);
                commands.insert_resource(values);
                commands.spawn_scene(panel(values, settings.budget.sharpen));
            },
        )
        .add_systems(
            Update,
            (
                refresh,
                budgets::refresh,
                sharpen::refresh,
                compare::refresh,
                watch.before(super::switch),
            ),
        );
}

fn panel(values: budgets::Values, initial: bevy_lodlets::LodSharpen) -> impl Scene {
    let presets: Vec<_> = (0..PRESETS.len()).map(preset).collect();
    let rows = |knobs: &[Knob]| knobs.iter().copied().map(row).collect::<Vec<_>>();
    let (camera, shadows) = (rows(&CAMERA), rows(&SHADOWS));
    let (far, memory) = (rows(&[Knob::FarCells]), rows(&[Knob::Memory]));
    bsn! {
        Node {
            position_type: PositionType::Absolute,
            top: px(20),
            right: px(20),
            width: px(320),
            flex_direction: FlexDirection::Column,
        }
        Root
        Panel
        Hovered
        TabGroup
        Children [
            @pane_header()
            Children [
                @label("Quality")
                --
                @label("") Current
            ]
            --
            @pane_body()
            Children [
                Node { column_gap: px(4) }
                Children [ {presets} ]
                --
                @label_dim("Lighting")
                --
                @compare::row()
                --
                @label_dim("Budgets  ·  Drag or click to type")
                --
                {budgets::rows(values)}
                --
                Node { flex_direction: FlexDirection::Column }
                budgets::StreamRow
                Children [ {memory} ]
                --
                {sharpen::rows(initial)}
                --
                @label_dim("Camera, in pixels")
                --
                {camera}
                --
                @label_dim("Shadows, in shadow map pixels")
                --
                {shadows}
                --
                @label_dim("Far meshes, rebuilt when you let go")
                --
                {far}
            ]
        ]
    }
}

fn preset(index: usize) -> impl Scene {
    let name = PRESETS[index].0;
    bsn! {
        @FeathersButton {
            @caption: bsn! { @caption(name) }
        }
        Node { flex_grow: 1. }
        AccessibleLabel(name)
        Preset(index)
        on(move |_: On<Activate>, mut quality: ResMut<LodQuality>| {
            *quality = PRESETS[index].1;
        })
    }
}

fn row(knob: Knob) -> impl Scene {
    let (name, [low, high], decimals) = knob.describe();
    let step: f32 = if decimals == 0 { 32. } else { 0.25 };
    bsn! {
        Node {
            align_items: AlignItems::Center,
            column_gap: px(8),
        }
        Children [
            Node { width: px(130) }
            Children [ @label(name) ]
            --
            @FeathersSlider {
                @min: low,
                @max: high,
            }
            AccessibleLabel(name)
            SliderStep(step)
            SliderPrecision(decimals)
            ~{knob}
            on(turn)
        ]
    }
}

/// Show the value as you drag. Cell width and memory take effect when you let go.
fn turn(
    change: On<ValueChange<f32>>,
    knobs: Query<&Knob>,
    mut quality: ResMut<LodQuality>,
    mut settings: ResMut<LodModelSettings>,
    mut commands: Commands,
) {
    let Ok(&knob) = knobs.get(change.source) else {
        return;
    };
    commands
        .entity(change.source)
        .insert(SliderValue(change.value));
    let same = knob.get(&quality, &settings) == change.value;
    if same || knob.waits() && !change.is_final {
        return;
    }

    // Keep memory changes separate so Bevy can tell which settings changed.
    let (mut new_quality, mut new_settings) = (*quality, *settings);
    knob.set(change.value, &mut new_quality, &mut new_settings);
    match knob {
        Knob::Memory => *settings = new_settings,
        _ => *quality = new_quality,
    }
}

/// Keep the sliders, highlighted button and heading in sync with the active settings.
fn refresh(
    quality: Res<LodQuality>,
    settings: Res<LodModelSettings>,
    added: Query<(), Added<Knob>>,
    sliders: Query<(Entity, &Knob, &SliderValue)>,
    mut buttons: Query<(&Preset, &mut ButtonVariant)>,
    mut current: Query<&mut Text, With<Current>>,
    mut commands: Commands,
) {
    if !quality.is_changed() && !settings.is_changed() && added.is_empty() {
        return;
    }
    for (slider, knob, shown) in &sliders {
        let value = SliderValue(knob.get(&quality, &settings));
        if *shown != value {
            commands.entity(slider).insert(value);
        }
    }
    let chosen = PRESETS.iter().position(|(_, preset)| *preset == *quality);
    for (preset, mut variant) in &mut buttons {
        variant.set_if_neq(ButtonVariant::selected(chosen == Some(preset.0)));
    }
    for mut text in &mut current {
        text.0 = chosen.map_or("Custom", |i| PRESETS[i].0).into();
    }
}

/// Controls which give keyboard focus back to the walk on mouse release.
type Control = Or<(
    With<Knob>,
    With<Preset>,
    With<budgets::Limit>,
    With<compare::Effect>,
    With<sharpen::Toggle>,
)>;

/// Check which controls are in use before the camera responds to input.
fn watch(
    walk: Res<Walk>,
    (buttons, keys): (Res<ButtonInput<MouseButton>>, Res<ButtonInput<KeyCode>>),
    panel: Query<&Hovered, With<Root>>,
    controls: Query<(), Control>,
    inputs: Query<&TextReadWriteMode>,
    mut focus: ResMut<InputFocus>,
    mut taken: ResMut<Taken>,
) {
    let hovered = walk.show_text && panel.iter().any(|hovered| hovered.0);
    if buttons.just_pressed(MouseButton::Left) {
        taken.drag = hovered;
    } else if !buttons.pressed(MouseButton::Left) {
        taken.drag = false;
    }
    taken.scroll = hovered;

    // Return keyboard control to the walk when you release the mouse button or hide the panel.
    let editing = focus
        .get()
        .is_some_and(|entity| inputs.get(entity) == Ok(&TextReadWriteMode::Editable));
    taken.typing = editing && walk.show_text;
    if editing && (!walk.show_text || keys.just_pressed(KeyCode::Escape)) {
        focus.clear();
    }
    let focused = focus.get().is_some_and(|entity| controls.contains(entity));
    let done = buttons.just_released(MouseButton::Left) || !walk.show_text;
    if focused && done {
        focus.clear();
    }
    taken.keys = taken.typing || (focused && !done);
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Knob; 10] = [
        Knob::VoxelSwitch,
        Knob::FarSwitch,
        Knob::TriangleError,
        Knob::VoxelSize,
        Knob::FadeOut,
        Knob::ShadowTriangleError,
        Knob::ShadowVoxelSize,
        Knob::ShadowSwitch,
        Knob::FarCells,
        Knob::Memory,
    ];

    #[test]
    fn sliders_reach_every_preset() {
        let settings = LodModelSettings::default();
        for (name, quality) in PRESETS {
            for knob in ALL {
                let (_, [low, high], _) = knob.describe();
                let value = knob.get(&quality, &settings);
                assert!((low..=high).contains(&value), "{name}, {knob:?}: {value}");
            }
        }
    }

    #[test]
    fn each_slider_changes_only_its_own_setting() {
        for knob in ALL {
            let (mut quality, mut settings) = (LodQuality::MAX, LodModelSettings::default());
            let before = ALL.map(|other| other.get(&quality, &settings));
            let value = knob.describe().1[1];
            knob.set(value, &mut quality, &mut settings);
            for (other, before) in ALL.into_iter().zip(before) {
                let expected = if other == knob { value } else { before };
                assert_eq!(
                    other.get(&quality, &settings),
                    expected,
                    "{knob:?}, {other:?}"
                );
            }
        }
    }
}
