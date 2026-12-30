//! Keep the native icon and Studio's artwork available outside the checkout.
use bevy::ecs::system::NonSendMarker;
#[cfg(not(target_os = "macos"))]
use bevy::{
    prelude::{Entity, Single, With},
    window::PrimaryWindow,
};
use bevy_egui::egui;

const PNG: &[u8] = include_bytes!("../../../../assets/logo/icon.png");

fn decode() -> image::DynamicImage {
    image::load_from_memory_with_format(PNG, image::ImageFormat::Png).expect("embedded Studio icon")
}

// Filter each size separately at 2× so the small toolbar icon keeps its fine lines.
pub fn textures(ctx: &egui::Context) -> [egui::TextureHandle; 2] {
    let source = decode();
    [76, 224].map(|size| {
        let pixels = source.thumbnail_exact(size, size).into_rgba8();
        let image = egui::ColorImage::from_rgba_unmultiplied([size as usize; 2], &pixels);
        ctx.load_texture("LODlets icon", image, egui::TextureOptions::LINEAR)
    })
}

// macOS uses an application icon in the Dock and ignores winit's window icon.
#[cfg(target_os = "macos")]
pub fn native(_main: NonSendMarker) {
    use objc2::{AnyThread, MainThreadMarker};
    use objc2_app_kit::{NSApplication, NSImage};
    use objc2_foundation::NSData;

    let main = MainThreadMarker::new().expect("Studio starts on the main thread");
    let app = NSApplication::sharedApplication(main);
    if let Some(icon) = NSImage::initWithData(NSImage::alloc(), &NSData::with_bytes(PNG)) {
        // SAFETY: AppKit requires a non-null image. The retained icon lives through the call.
        unsafe { app.setApplicationIconImage(Some(&icon)) };
    }
}

#[cfg(not(target_os = "macos"))]
pub fn native(_main: NonSendMarker, primary: Single<Entity, With<PrimaryWindow>>) {
    use bevy::winit::WINIT_WINDOWS;
    use winit::window::Icon;

    WINIT_WINDOWS.with_borrow(|windows| {
        if let Some(window) = windows.get_window(*primary) {
            let pixels = decode().thumbnail_exact(64, 64).into_rgba8();
            let icon = Icon::from_rgba(pixels.into_raw(), 64, 64).expect("RGBA Studio icon");
            #[cfg(target_os = "windows")]
            {
                use winit::platform::windows::WindowExtWindows;
                window.set_taskbar_icon(Some(icon.clone()));
            }
            window.set_window_icon(Some(icon));
        }
    });
}
