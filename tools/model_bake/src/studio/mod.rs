//! Single-model editor. Long imports, bakes and exports run off the UI thread.
mod document;
mod icon;
mod parts;
mod preview;
#[cfg(test)]
mod tests;
mod ui;

use anyhow::{Context, Result, ensure};
use bevy::{
    ecs::system::NonSendMarker,
    pbr::{DefaultOpaqueRendererMethod, wireframe::WireframePlugin},
    prelude::*,
    render::renderer::{RenderDevice, RenderQueue},
    window::{WindowCloseRequested, WindowResizeConstraints},
};
use bevy_egui::{EguiGlobalSettings, EguiPlugin, EguiPrimaryContextPass};
use document::{Baked, Document};
use lodlets_wgpu::ModelBaker;
use rfd::{FileDialog, MessageButtons, MessageDialog, MessageDialogResult};
use std::{
    path::{Path, PathBuf},
    thread::JoinHandle,
    time::Instant,
};

pub fn run(path: Option<PathBuf>) -> Result<()> {
    let mut app = App::new();
    app.add_plugins(DefaultPlugins.set(WindowPlugin {
        primary_window: Some(Window {
            title: "LODlets Studio".into(),
            resolution: (1440, 900).into(),
            resize_constraints: WindowResizeConstraints {
                min_width: 880.,
                min_height: 560.,
                ..default()
            },
            ..default()
        }),
        close_when_requested: false,
        ..default()
    }));
    install(&mut app, path);
    app.add_systems(Startup, icon::native);
    ensure!(app.run().is_success(), "Studio exited with an error");
    Ok(())
}

fn install(app: &mut App, path: Option<PathBuf>) {
    let mut studio = Studio::default();
    studio.action = path.map(Action::Open);
    app.insert_resource(DefaultOpaqueRendererMethod::deferred())
        .add_plugins((
            bevy_lodlets::LodletsPlugin,
            WireframePlugin::default(),
            EguiPlugin::default(),
        ))
        .insert_resource(EguiGlobalSettings {
            auto_create_primary_context: false,
            ..default()
        })
        .insert_resource(studio)
        .add_systems(Startup, preview::setup)
        .add_systems(
            Update,
            (work, preview::upload, preview::show, preview::light).chain(),
        )
        .add_systems(EguiPrimaryContextPass, ui::draw)
        .init_resource::<bevy_lodlets::LodModelStats>();
    app.sub_app_mut(bevy::render::RenderApp)
        .add_systems(bevy::render::ExtractSchedule, copy_stats);
}

// Copy the last frame's counters back while Bevy lends the main world to the renderer.
fn copy_stats(mut main: ResMut<bevy::render::MainWorld>, stats: Res<bevy_lodlets::LodModelStats>) {
    *main.resource_mut::<bevy_lodlets::LodModelStats>() = *stats;
}

enum Action {
    Browse,
    Open(PathBuf),
    Locate,
    ReadRecipe,
    SaveRecipe,
    Bake,
    Export,
    Close,
}

enum Finished {
    Loaded(Box<Document>),
    Baked(ModelBaker, Baked),
    Exported(PathBuf),
}

struct Job {
    label: &'static str,
    started: Instant,
    thread: JoinHandle<Result<Finished>>,
}

#[derive(Resource, Default)]
struct Studio {
    doc: Option<Box<Document>>,
    view: preview::View,
    editor: ui::Editor,
    opened: u64,
    bake_id: u64,
    groups_id: u64,
    action: Option<Action>,
    job: Option<Job>,
    baker: Option<ModelBaker>,
    error: Option<String>,
    status: String,
}

impl Drop for Studio {
    fn drop(&mut self) {
        if let Some(job) = self.job.take() {
            let _ = job.thread.join();
        }
    }
}

impl Studio {
    fn start(
        &mut self,
        label: &'static str,
        f: impl FnOnce() -> Result<Finished> + Send + 'static,
    ) {
        self.error = None;
        self.job = Some(Job {
            label,
            started: Instant::now(),
            thread: std::thread::spawn(f),
        });
    }

    fn poll(&mut self) -> Result<()> {
        let Some(job) = self.job.take_if(|j| j.thread.is_finished()) else {
            return Ok(());
        };
        let elapsed = job.started.elapsed().as_secs_f32();
        let done = job.thread.join().map_err(|_| {
            anyhow::anyhow!("{} failed. Check the terminal for details.", job.label)
        })??;
        match done {
            Finished::Loaded(doc) => {
                self.view = preview::View {
                    aspect: 0.,
                    baked: document::is_bake(&doc.path),
                    ..default()
                };

                self.opened += 1;
                self.bake_id += 1;
                self.groups_id += 1;
                self.editor = default();
                self.status.clear();
                self.doc = Some(doc);
            }
            Finished::Baked(baker, baked) => {
                self.baker = Some(baker);
                if !baked.can_switch {
                    self.view.handoff = default();
                }
                let doc = self.doc.as_mut().unwrap();
                doc.baked = Some(baked);
                doc.unexported = true;
                doc.recompute();
                self.bake_id += 1;
                self.view.baked = true;
                self.view.isolate = false;
                if self.view.mode == preview::Mode::Parts {
                    self.view.mode = preview::Mode::Default;
                }
                self.status = format!("Baked in {elapsed:.2} s");
            }
            Finished::Exported(path) => {
                self.status = format!("Exported {}", path.display());
                self.doc.as_mut().unwrap().exported(path);
            }
        }
        Ok(())
    }

    fn discard(&self) -> bool {
        if self
            .doc
            .as_ref()
            .is_none_or(|d| !d.dirty() && !d.unexported)
            && self.editor.yaml.is_none()
        {
            return true;
        }
        MessageDialog::new()
            .set_title("Discard unsaved work?")
            .set_description(
                "You have a changed recipe or a bake that has not been exported. Discard it?",
            )
            .set_buttons(MessageButtons::YesNo)
            .show()
            == MessageDialogResult::Yes
    }

    fn act(&mut self, action: Action, device: &RenderDevice, queue: &RenderQueue) -> Result<()> {
        let dialog = || FileDialog::new().add_filter("Models", &["glb", "gltf", "lodlets"]);
        if matches!(action, Action::Browse) {
            self.action = dialog().pick_file().map(Action::Open);
            return Ok(());
        }
        if let Action::Open(path) = action {
            if self.discard() {
                self.start("Opening", move || {
                    let doc = Context::with_context(Document::open(path.clone(), None), || {
                        format!("Opening {}", path.display())
                    })?;
                    Ok(Finished::Loaded(Box::new(doc)))
                });
            }
            return Ok(());
        }
        let doc = Context::context(self.doc.as_mut(), "Open a model first")?;
        let src = doc.source.as_ref();
        let path = src.map_or(&doc.path, |s| &s.path);
        let folder = path.parent().unwrap_or(Path::new("."));
        let yaml = || {
            FileDialog::new()
                .set_directory(folder)
                .add_filter("Bake recipe", &["yml", "yaml"])
        };
        match action {
            Action::Locate => {
                if let Some(original) = FileDialog::new()
                    .set_directory(folder)
                    .add_filter("Source", &["glb", "gltf"])
                    .pick_file()
                {
                    let path = doc.path.clone();
                    self.start("Linking", move || {
                        Ok(Finished::Loaded(Box::new(Document::open(
                            path,
                            Some(original),
                        )?)))
                    });
                }
            }
            Action::ReadRecipe => {
                if let Some(file) = yaml().pick_file() {
                    let config = crate::settings(&file)?;
                    doc.change(config, false);
                    doc.saved(file.clone());
                    self.editor.rule = None;
                    self.groups_id += 1;
                    self.status = format!("Loaded {}", file.display());
                }
            }
            Action::SaveRecipe => {
                doc.recipe.validate()?;
                let name = path.with_extension(lodlets::ModelConfig::FILE_NAME);
                let Some(mut dest) = yaml()
                    .set_title("Save recipe · replaces existing YAML comments")
                    .set_file_name(name.file_name().unwrap().to_string_lossy())
                    .save_file()
                else {
                    return Ok(());
                };
                if dest.extension().is_none_or(|ext| ext == "lodrecipe") {
                    dest.set_extension(lodlets::ModelConfig::FILE_NAME);
                }
                ensure!(
                    dest.extension()
                        .is_some_and(|ext| ext == "yaml" || ext == "yml"),
                    "Choose a .yaml or .yml file"
                );
                let text = document::saved_yaml(&doc.recipe)?;
                ensure!(
                    lodlets::ModelConfig::from_yaml(&text)? == doc.recipe,
                    "Could not round-trip recipe"
                );
                Context::with_context(std::fs::write(&dest, text), || {
                    format!("Writing {}", dest.display())
                })?;
                self.status = format!("Saved {}", dest.display());
                doc.saved(dest);
            }
            Action::Bake => {
                let src =
                    Context::context(src, "Locate the glTF original to bake this model")?.clone();
                let recipe = doc.recipe.clone();
                let baker = self.baker.clone();
                let (device, queue) = (device.clone(), queue.clone());
                self.start("Baking", move || {
                    let baker = match baker {
                        Some(b) => b,
                        None => ModelBaker::new(device.wgpu_device(), &queue)?,
                    };
                    let baked = src.bake(&baker, &recipe)?;
                    Ok(Finished::Baked(baker, baked))
                });
            }
            Action::Export => {
                ensure!(doc.can_export(), "Bake the edited recipe first");
                let asset = Context::context(doc.baked.as_ref(), "Bake the model first")?
                    .asset
                    .clone();
                let name = path.with_extension("lodlets");
                let Some(mut dest) = FileDialog::new()
                    .set_directory(folder)
                    .add_filter("LODlets model", &["lodlets"])
                    .set_file_name(name.file_name().unwrap().to_string_lossy())
                    .save_file()
                else {
                    return Ok(());
                };
                if dest.extension().is_none() {
                    dest.set_extension("lodlets");
                }
                ensure!(document::is_bake(&dest), "Choose a .lodlets file");
                self.start("Exporting", move || {
                    asset.file().unwrap().save(&dest)?;
                    Ok(Finished::Exported(dest))
                });
            }
            _ => unreachable!(),
        }
        Ok(())
    }
}

fn work(
    _main: NonSendMarker,
    mut studio: ResMut<Studio>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    mut dropped: MessageReader<FileDragAndDrop>,
    mut close: MessageReader<WindowCloseRequested>,
    mut exit: MessageWriter<AppExit>,
) {
    if let Err(error) = studio.poll() {
        studio.error = Some(format!("{error:#}"));
    }
    for event in dropped.read() {
        if let FileDragAndDrop::DroppedFile { path_buf, .. } = event {
            studio.action = Some(Action::Open(path_buf.clone()));
        }
    }
    if close.read().count() > 0 {
        studio.action = Some(Action::Close);
    }
    // Serialize operations so no late completion can replace a newer document.
    if studio.job.is_some() {
        return;
    }
    if let Some(action) = studio.action.take() {
        if matches!(action, Action::Close) {
            if studio.discard() {
                exit.write(AppExit::Success);
            }
        } else if let Err(error) = studio.act(action, &device, &queue) {
            studio.error = Some(format!("{error:#}"));
        }
    }
}
