//! Shared budgets. Drag the number or click it to enter an exact value.
use super::*;
use bevy::{
    feathers::controls::{
        FeathersNumberInput, HardLimit, NumberInputPrecision, NumberInputStep, SoftLimit,
    },
    ui_widgets::NumericValue,
};

/// Lowest value the memory field accepts, in MiB.
const LEAST_MIB: i64 = (bevy_lodlets::LodBudget::LEAST_MEMORY >> 20) as i64;

/// Keep the last limit when switching off to compare with the unrestricted view.
#[derive(Resource, Clone, Copy)]
pub(super) struct Values {
    ms: f32,
    mib: i64,
}

impl Values {
    pub fn new(settings: &LodModelSettings) -> Self {
        Self {
            ms: settings.budget.target().unwrap_or(16.),
            mib: settings
                .budget
                .memory_limit()
                .map_or(512, |b| (b >> 20) as i64),
        }
    }
}

#[derive(Component, Clone, Copy, Default)]
pub(super) enum Limit {
    #[default]
    Time,
    Memory,
}

#[derive(Component, Clone, Copy, Default)]
pub(super) struct Status(Limit);

#[derive(Component, Clone, Copy, Default)]
pub(super) struct Field(Limit);

#[derive(Component, Clone, Copy, Default)]
pub(super) struct StreamRow;

impl Limit {
    fn enabled(self, settings: &LodModelSettings) -> bool {
        match self {
            Self::Time => settings.budget.target().is_some(),
            Self::Memory => settings.budget.memory_bytes.is_some(),
        }
    }
    fn apply(self, values: &Values, settings: &mut LodModelSettings, enabled: bool) {
        match self {
            Self::Time => settings.budget.target_ms = enabled.then_some(values.ms),
            Self::Memory => {
                settings.budget.memory_bytes = enabled.then_some((values.mib as u64) << 20)
            }
        }
    }
}

fn button(limit: Limit) -> impl Scene {
    let name = match limit {
        Limit::Time => "Toggle GPU time budget",
        Limit::Memory => "Toggle memory budget",
    };
    bsn! {
        @FeathersButton {
            @caption: bsn! { @caption("Off") Status(limit) }
        }
        Node { width: px(52) }
        AccessibleLabel(name)
        ~{limit}
        on(move |_: On<Activate>, values: Res<Values>, mut settings: ResMut<LodModelSettings>| {
            let enabled = !limit.enabled(&settings);
            limit.apply(&values, &mut settings, enabled);
        })
    }
}

pub(super) fn rows(values: Values) -> impl SceneList {
    bsn_list! {
        Node { column_gap: px(6), align_items: AlignItems::Center }
        Children [
            Node { width: px(112) }
            Children [ @label("GPU time, ms") ]
            --
            @FeathersNumberInput
            Node { flex_grow: 1. }
            AccessibleLabel("GPU time budget in milliseconds")
            Field(Limit::Time)
            ~{NumericValue::F32(values.ms)}
            ~{SoftLimit::f32(1.0..=40.0)}
            ~{HardLimit::f32(0.01..=f32::MAX)}
            NumberInputPrecision(2)
            NumberInputStep(0.5)
            on(time)
            --
            @button(Limit::Time)
        ]
        --
        Node { column_gap: px(6), align_items: AlignItems::Center }
        Children [
            Node { width: px(112) }
            Children [ @label("Memory, MiB") ]
            --
            @FeathersNumberInput
            Node { flex_grow: 1. }
            AccessibleLabel("Shared memory budget in MiB")
            Field(Limit::Memory)
            ~{NumericValue::I64(values.mib)}
            ~{SoftLimit::i64(LEAST_MIB..=2048)}
            ~{HardLimit::i64(LEAST_MIB..=((u64::MAX >> 20) as i64))}
            NumberInputStep(32.)
            on(memory)
            --
            @button(Limit::Memory)
        ]
    }
}

fn time(
    change: On<ValueChange<f32>>,
    mut values: ResMut<Values>,
    mut settings: ResMut<LodModelSettings>,
    mut commands: Commands,
) {
    let ms = change.value;
    if ms.is_finite() && ms > 0. && ms != values.ms {
        values.ms = ms;
        commands.entity(change.source).insert(NumericValue::F32(ms));
        Limit::Time.apply(&values, &mut settings, true);
    }
}

fn memory(
    change: On<ValueChange<i64>>,
    mut values: ResMut<Values>,
    mut settings: ResMut<LodModelSettings>,
    mut commands: Commands,
) {
    commands
        .entity(change.source)
        .insert(NumericValue::I64(change.value));
    // A resize can rebuild the draw lists. Apply it once on release.
    if change.is_final && values.mib != change.value {
        values.mib = change.value;
        Limit::Memory.apply(&values, &mut settings, true);
    }
}

pub(super) fn refresh(
    settings: Res<LodModelSettings>,
    mut values: ResMut<Values>,
    fields: Query<(Entity, &Field)>,
    mut commands: Commands,
    mut buttons: Query<(&Limit, &mut ButtonVariant)>,
    mut labels: Query<(&Status, &mut Text)>,
    mut stream: Query<&mut Node, With<StreamRow>>,
) {
    // Reflect programmatic changes without overwriting a pending memory drag.
    if settings.is_changed() {
        for (entity, field) in &fields {
            match field.0 {
                Limit::Time => {
                    if let Some(ms) = settings.budget.target()
                        && ms != values.ms
                    {
                        values.ms = ms;
                        commands.entity(entity).insert(NumericValue::F32(ms));
                    }
                }
                Limit::Memory => {
                    if let Some(mib) = settings.budget.memory_limit().map(|n| (n >> 20) as i64)
                        && mib != values.mib
                    {
                        values.mib = mib;
                        commands.entity(entity).insert(NumericValue::I64(mib));
                    }
                }
            }
        }
    }
    for (limit, mut button) in &mut buttons {
        button.set_if_neq(ButtonVariant::selected(limit.enabled(&settings)));
    }
    for (status, mut label) in &mut labels {
        let text = if status.0.enabled(&settings) {
            "On"
        } else {
            "Off"
        };
        if label.0 != text {
            label.0 = text.into();
        }
    }
    for mut row in &mut stream {
        let display = if Limit::Memory.enabled(&settings) {
            Display::None
        } else {
            Display::Flex
        };
        if row.display != display {
            row.display = display;
        }
    }
}
