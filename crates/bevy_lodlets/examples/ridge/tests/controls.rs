//! Exercise Ridge's real panel and lighting without opening a window.
use super::*;
use bevy::{
    camera::RenderTarget,
    input::{ButtonState, mouse::MouseButtonInput},
    input_focus::InputFocus,
    light::CascadeShadowConfig,
    picking::pointer::{Location, PointerAction, PointerButton, PointerId, PointerInput},
    render::view::screenshot::{Screenshot, save_to_disk},
    text::{EditableText, TextEdit},
    ui::{Checked, UiGlobalTransform},
    ui_widgets::{NumericValue, ValueChange},
};
use bevy_lodlets::{LodLighting, LodPointLight};

#[test]
#[ignore = "uses a native GPU adapter"]
fn live_controls() {
    let mut app = app(None, 256 << 20, true);
    let world = app.world_mut();
    // Bevy routes pointer focus through a primary entity, even for an image.
    let window = world.spawn(bevy::window::PrimaryWindow).id();
    let args = Args::parse_from(["ridge", "--sky-strength", "0.42", "--point-rays", "1"]);
    let size = UVec2::new(1280, 720);
    let (camera, picture) = trail::camera(world, size);
    let mut light = LodLighting::new(default());
    light.sky = 0.;
    world.entity_mut(camera).insert(light);
    let pose = pines();
    world.insert_resource(Walk {
        size,
        camera,
        flight: Some(pose),
        ..walk()
    });
    world.insert_resource(compare::Controls::new(&args));
    let target =
        Image::new_target_texture(size.x, size.y, wgpu::TextureFormat::Rgba8UnormSrgb, None);
    let out = world.resource_mut::<Assets<Image>>().add(target);
    let display = show(world, picture, size);
    world
        .entity_mut(display)
        .insert(RenderTarget::Image(out.clone().into()));
    app.add_systems(Update, (switch, travel, compare::tick).chain())
        .add_systems(PostUpdate, follow.before(TransformSystems::Propagate));
    let advance = |app: &mut App| {
        for _ in 0..6 {
            app.update();
        }
    };
    advance(&mut app);
    let w = app.world_mut();
    let mut widgets = w.query::<(Entity, &AccessibleLabel)>();
    let [
        sky,
        shadow,
        ms,
        mib,
        time_button,
        memory_button,
        sharpen,
        extra,
        delay,
        ramp,
    ] = [
        "Sky occlusion",
        "Voxel shadows",
        "GPU time budget in milliseconds",
        "Shared memory budget in MiB",
        "Toggle GPU time budget",
        "Toggle memory budget",
        "Sharpen",
        "Extra GPU, %",
        "Delay, ms",
        "Target ramp, ms",
    ]
    .map(|name| widgets.iter(w).find(|(_, l)| l.0 == name).unwrap().0);
    let target = w
        .get::<RenderTarget>(display)
        .unwrap()
        .normalize(None)
        .unwrap();
    let click = |app: &mut App, entity| {
        let position = app
            .world()
            .get::<UiGlobalTransform>(entity)
            .unwrap()
            .translation;
        let location = Location {
            target: target.clone(),
            position,
        };
        for action in [
            PointerAction::Move { delta: Vec2::ZERO },
            PointerAction::Press(PointerButton::Primary),
            PointerAction::Release(PointerButton::Primary),
        ] {
            if !matches!(action, PointerAction::Move { .. }) {
                app.world_mut().write_message(MouseButtonInput {
                    window,
                    button: MouseButton::Left,
                    state: if matches!(action, PointerAction::Press(_)) {
                        ButtonState::Pressed
                    } else {
                        ButtonState::Released
                    },
                });
            }
            app.world_mut().write_message(PointerInput::new(
                PointerId::Mouse,
                location.clone(),
                action,
            ));
            app.update();
        }
    };
    assert!(w.get::<Checked>(sky).is_none() && w.get::<Checked>(shadow).is_none());
    click(&mut app, sky);
    click(&mut app, shadow);
    let type_number = |app: &mut App, entity, value: &'static str| {
        click(app, entity);
        app.update();
        let w = app.world_mut();
        assert!(w.resource::<panel::Taken>().typing);
        let field = w.resource::<InputFocus>().get().unwrap();
        let mut text = w.get_mut::<EditableText>(field).unwrap();
        text.queue_edit(TextEdit::SelectAll);
        text.queue_edit(TextEdit::Insert(value.into()));
        app.update();
        app.world_mut().resource_mut::<InputFocus>().clear();
        advance(app);
        assert!(!app.world().resource::<panel::Taken>().typing);
    };
    type_number(&mut app, ms, "12.5");
    assert!(
        !app.world()
            .resource::<LodModelSettings>()
            .budget
            .sharpen
            .enabled
    );
    click(&mut app, sharpen);
    advance(&mut app);
    type_number(&mut app, extra, "25");
    type_number(&mut app, delay, "750");
    type_number(&mut app, ramp, "15000");
    let w = app.world_mut();
    assert!(w.get::<Checked>(sharpen).is_some());
    assert_eq!(
        w.resource::<LodModelSettings>().budget.sharpen,
        bevy_lodlets::LodSharpen {
            enabled: true,
            extra_percent: 25,
            delay: Duration::from_millis(750),
            ramp: Duration::from_secs(15),
        }
    );
    w.trigger(ValueChange {
        source: mib,
        value: 320i64,
        is_final: false,
    });
    assert_eq!(w.resource::<LodModelSettings>().budget.memory_bytes, None);
    w.trigger(ValueChange {
        source: mib,
        value: 320i64,
        is_final: true,
    });
    advance(&mut app);
    let w = app.world_mut();
    let budget = w.resource::<LodModelSettings>().budget;
    assert_eq!(
        (budget.target_ms, budget.memory_bytes),
        (Some(12.5), Some(320 << 20))
    );
    assert!(w.get::<Checked>(sky).is_some() && w.get::<Checked>(shadow).is_some());
    let l = w.get::<LodLighting>(camera).unwrap();
    assert_eq!(l.sky, 0.42);
    assert_eq!(l.sun.unwrap().near, 43.);
    assert_eq!(
        w.query::<&CascadeShadowConfig>().single(w).unwrap().bounds,
        [43.]
    );
    if let Some(path) = std::env::var_os("RIDGE_PANEL_CAPTURE") {
        w.spawn(Screenshot::image(out)).observe(save_to_disk(path));
        advance(&mut app);
    }
    click(&mut app, time_button);
    let current = |app: &App| app.world().resource::<LodModelSettings>().budget;
    assert_eq!(current(&app).target_ms, None);
    assert_eq!(current(&app).memory_bytes, budget.memory_bytes);
    click(&mut app, memory_button);
    assert_eq!(current(&app).memory_bytes, None);
    click(&mut app, time_button);
    click(&mut app, memory_button);
    assert_eq!(current(&app), budget);
    click(&mut app, sharpen);
    assert!(!current(&app).sharpen.enabled);
    click(&mut app, sharpen);
    assert_eq!(current(&app), budget);
    {
        let mut settings = app.world_mut().resource_mut::<LodModelSettings>();
        settings.budget.target_ms = Some(16.);
        settings.budget.memory_bytes = Some(512 << 20);
        settings.budget.sharpen.extra_percent = 50;
        settings.budget.sharpen.delay = Duration::ZERO;
        settings.budget.sharpen.ramp = Duration::from_secs(2);
    }
    advance(&mut app);
    assert!(matches!(
        app.world().get::<NumericValue>(ms),
        Some(NumericValue::F32(16.))
    ));
    assert!(matches!(
        app.world().get::<NumericValue>(mib),
        Some(NumericValue::I64(512))
    ));
    for (entity, value) in [(extra, 50), (delay, 0), (ramp, 2000)] {
        assert_eq!(
            app.world().get::<NumericValue>(entity),
            Some(&NumericValue::I64(value))
        );
    }
    click(&mut app, time_button);
    click(&mut app, time_button);
    assert_eq!(current(&app).target_ms, Some(16.));
    type_number(&mut app, mib, "0");
    assert_eq!(current(&app).memory_bytes, Some(256 << 20));

    // If code requests less than 256 MiB, the field still shows 256.
    let show = |app: &mut App, bytes: u64| {
        let mut settings = app.world_mut().resource_mut::<LodModelSettings>();
        settings.budget.memory_bytes = Some(bytes);
        advance(app);
        app.world().get::<NumericValue>(mib).copied()
    };
    for (bytes, shown) in [(300 << 20, 300), (32 << 20, 256)] {
        assert_eq!(show(&mut app, bytes), Some(NumericValue::I64(shown)));
    }
    click(&mut app, shadow);
    advance(&mut app);
    let w = app.world_mut();
    let l = w.get::<LodLighting>(camera).unwrap();
    assert!(l.sun.is_none());
    assert_eq!(l.sky, 0.42);
    assert_eq!(
        w.query::<&CascadeShadowConfig>().single(w).unwrap().bounds,
        [43., 144.]
    );
    click(&mut app, sky);
    let mut light = app.world_mut().get_mut::<LodLighting>(camera).unwrap();
    light.points.push(LodPointLight {
        position: Vec3::Y,
        power: Vec3::ONE,
        radius: 12.,
    });
    light.point_rays = 1;
    click(&mut app, shadow);
    assert_eq!(
        app.world().get::<LodLighting>(camera).unwrap().point_rays,
        0
    );
    click(&mut app, shadow);
    advance(&mut app);
    let w = app.world_mut();
    let l = w.get::<LodLighting>(camera).unwrap();
    assert_eq!((l.sky, l.point_rays, l.points.len()), (0., 1, 1));
    assert_eq!(*w.get::<Transform>(camera).unwrap(), pose);
    assert!(w.get::<Checked>(sky).is_none());
    assert!(w.get::<Checked>(shadow).is_some());
    assert_eq!(w.resource::<compare::Controls>().frame, 0);
    press(w, &[KeyCode::Space]);
    advance(&mut app);
    assert!(app.world().resource::<compare::Controls>().frame > 0);
}
