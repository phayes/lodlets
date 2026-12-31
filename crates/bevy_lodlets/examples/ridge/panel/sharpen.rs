//! Live Sharpen settings for the shared GPU time budget.
use super::*;
use bevy::{
    feathers::controls::{
        FeathersCheckbox, FeathersNumberInput, HardLimit, NumberInputStep, SoftLimit,
    },
    ui::Checked,
    ui_widgets::NumericValue,
};
use bevy_lodlets::LodSharpen;
use std::time::Duration;

#[derive(Component, Clone, Default)]
pub(super) struct Toggle;
#[derive(Component, Clone, Default)]
pub(super) struct Fields;
#[derive(Component, Clone, Default)]
pub(super) struct Hint;

#[derive(Component, Clone, Copy, Default)]
pub(super) enum Field {
    #[default]
    Extra,
    Delay,
    Ramp,
}

impl Field {
    fn get(self, settings: LodSharpen) -> i64 {
        let ms = |d: Duration| d.as_millis().min(u128::from(u32::MAX)) as i64;
        match self {
            Self::Extra => i64::from(settings.extra_percent.min(100)),
            Self::Delay => ms(settings.delay),
            Self::Ramp => ms(settings.ramp),
        }
    }

    fn set(self, settings: &mut LodSharpen, value: i64) {
        match self {
            Self::Extra => settings.extra_percent = value as u8,
            Self::Delay => settings.delay = Duration::from_millis(value as u64),
            Self::Ramp => settings.ramp = Duration::from_millis(value as u64),
        }
    }
}

pub(super) fn rows(initial: LodSharpen) -> impl SceneList {
    bsn_list! {
        Node { align_items: AlignItems::Center, justify_content: JustifyContent::SpaceBetween }
        Children [
            @FeathersCheckbox { @caption: bsn! { @caption("Sharpen") } }
            AccessibleLabel("Sharpen")
            Toggle
            on(|e: On<ValueChange<bool>>, mut settings: ResMut<LodModelSettings>| {
                settings.budget.sharpen.enabled = e.value;
            })
            --
            @label_dim("") Hint
        ]
        --
        Node { flex_direction: FlexDirection::Column, row_gap: px(4) }
        Fields
        Children [
            @number(Field::Extra, initial)
            --
            @number(Field::Delay, initial)
            --
            @number(Field::Ramp, initial)
        ]
    }
}

fn number(field: Field, settings: LodSharpen) -> impl Scene {
    let (label_text, drag_max, maximum, step) = match field {
        Field::Extra => ("Extra GPU, %", 100, 100, 5.),
        Field::Delay => ("Delay, ms", 2500, i64::from(u32::MAX), 50.),
        Field::Ramp => ("Target ramp, ms", 10000, i64::from(u32::MAX), 250.),
    };
    let initial = field.get(settings);
    bsn! {
        Node { column_gap: px(6), align_items: AlignItems::Center }
        Children [
            Node { width: px(112) }
            Children [ @label(label_text) ]
            --
            @FeathersNumberInput
            Node { flex_grow: 1. }
            AccessibleLabel(label_text)
            ~{field}
            ~{NumericValue::I64(initial)}
            ~{SoftLimit::i64(0..=drag_max)}
            ~{HardLimit::i64(0..=maximum)}
            NumberInputStep(step)
            on(move |e: On<ValueChange<i64>>, mut settings: ResMut<LodModelSettings>, mut commands: Commands| {
                commands.entity(e.source).insert(NumericValue::I64(e.value));
                field.set(&mut settings.budget.sharpen, e.value);
            })
        ]
    }
}

pub(super) fn refresh(
    settings: Res<LodModelSettings>,
    toggle: Single<(Entity, Has<Checked>), With<Toggle>>,
    mut fields: Single<&mut Node, With<Fields>>,
    values: Query<(Entity, &Field, &NumericValue)>,
    mut hint: Single<&mut Text, With<Hint>>,
    mut commands: Commands,
) {
    if settings.is_changed() {
        for (entity, field, number) in &values {
            let value = NumericValue::I64(field.get(settings.budget.sharpen));
            if *number != value {
                commands.entity(entity).insert(value);
            }
        }
    }
    let enabled = settings.budget.sharpen.enabled;
    let (entity, checked) = *toggle;
    if checked != enabled {
        if enabled {
            commands.entity(entity).insert(Checked);
        } else {
            commands.entity(entity).remove::<Checked>();
        }
    }
    let display = if enabled {
        Display::Flex
    } else {
        Display::None
    };
    if fields.display != display {
        fields.display = display;
    }
    let text = if settings.budget.target().is_some() {
        "Extra time at low motion"
    } else {
        "Requires a GPU time budget"
    };
    if hint.0 != text {
        hint.0 = text.into();
    }
}
