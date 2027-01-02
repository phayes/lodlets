//! Lets apps move triangles and change the colours of models with WGSL functions of their own.
use super::{
    LodModel, LodModelAsset, Models, Scene, Shared,
    materials::{SURFACE, set_recolor},
};
use bevy::{
    asset::LoadState,
    prelude::*,
    render::{Extract, ExtractSchedule, RenderApp, renderer::RenderDevice, renderer::RenderQueue},
};
use lodlets_wgpu::draw::{Combine, JoinedCopy, Replaceable, Resources};
use std::{
    borrow::Cow,
    collections::{BTreeSet, HashMap},
    sync::Arc,
};
use wgpu::{self as w, util::DeviceExt};

/// Moves the triangles of a [`LodModel`](crate::LodModel), for example in the wind. Add it to
/// the model's entity.
///
/// Write a WGSL function named `displace` that says how far each point moves:
///
/// ```wgsl
/// // `world` is where the point is without movement, and `root` is the entity's position.
/// // `time` is in seconds and starts again from zero every hour.
/// fn displace(world: vec3f, root: vec3f, time: f32) -> vec3f {
///     let height = max(world.y - root.y, 0.);
///     return vec3f(0.02 * height * sin(2. * time + root.x), 0., 0.);
/// }
/// ```
///
/// Then turn it into a shader and use it for as many models as you like:
///
/// ```
/// use bevy::prelude::*;
/// use bevy_lodlets::{LodModel, LodMovement};
///
/// const WIND: &str = "
///     fn displace(world: vec3f, root: vec3f, time: f32) -> vec3f {
///         let height = max(world.y - root.y, 0.);
///         return vec3f(0.02 * height * sin(2. * time + root.x), 0., 0.);
///     }
/// ";
///
/// fn plant(mut commands: Commands, mut shaders: ResMut<Assets<Shader>>, server: Res<AssetServer>) {
///     let wind = shaders.add(LodMovement::shader_from_wgsl(WIND));
///     // The tree is 10 units tall, so its top moves by at most 0.2.
///     commands.spawn((
///         LodModel::new(server.load("oak.lodlets")),
///         LodMovement::new(wind, 0.2),
///     ));
/// }
/// # bevy::ecs::system::assert_is_system(plant);
/// ```
///
/// Triangles with any material move, also in shadows and motion vectors. Normals stay as they
/// are.
///
/// # What to expect
///
/// - **Use only the function's own inputs.** Neighbouring triangles don't always share
///   vertices, so anything that differs between them can open cracks. For motion vectors, the
///   function runs a second time with the last frame's inputs.
/// - **Voxels don't move.** The movement gets weaker with distance, and stops before any part
///   of the model starts to turn into voxels.
/// - **Shadows of moving triangles cost more,** because they are drawn again in every frame.
///   See [`ShadowCache`](crate::ShadowCache).
/// - Models with the same shader are drawn together, which is faster.
/// - Models stand still in cameras with [`ShowRepresentations`](crate::ShowRepresentations).
///
/// If the shader doesn't compile, the model isn't drawn and the log says so.
#[derive(Component, Clone, Debug, PartialEq)]
pub struct LodMovement {
    /// Made with [`Self::shader_from_wgsl`].
    pub shader: Handle<Shader>,
    /// The furthest that any point moves at full strength, in world units. The model stands
    /// still unless this is a finite number above zero.
    ///
    /// Points never move further than this. Larger values also draw triangles outside the view,
    /// so keep it close to what the function needs.
    pub reach: f32,
    /// Multiplies the movement, from 0 to 1. Change it at any time, for example when the wind
    /// dies down. At zero, shadows are stored again.
    pub strength: f32,
}

impl LodMovement {
    /// Movement at full strength. See [`Self::reach`].
    pub fn new(shader: Handle<Shader>, reach: f32) -> Self {
        Self {
            shader,
            reach,
            strength: 1.,
        }
    }

    /// Makes a shader from WGSL that defines
    /// `fn displace(world: vec3f, root: vec3f, time: f32) -> vec3f`. It can also define
    /// constants and other functions. Start their names with something of your own, such as
    /// `wind_`, because the rest of the shader already uses many short names.
    ///
    /// Add the shader to `Assets<Shader>` once and share the handle.
    pub fn shader_from_wgsl(displace: &str) -> Shader {
        let source = format!("{}\n{displace}", crate::shaders::MOVING_MATERIALS);
        Shader::from_wgsl(source, "bevy_lodlets/moving_materials.wgsl")
    }

    pub(super) fn moves(&self) -> bool {
        self.reach.is_finite() && self.reach > 0.
    }
}

/// Changes the colours of all models, for example for autumn leaves or snow.
///
/// Write one WGSL function named `recolor`. It runs for every visible pixel of triangles, voxels
/// and far meshes, so a model keeps its look at any distance:
///
/// ```wgsl
/// fn recolor(surface: LodSurface) -> vec3f {
///     if surface.material != 1u { return surface.color; }
///     return surface.color * lod_table[surface.custom.x].rgb;
/// }
/// ```
///
/// It returns the new colour. `LodSurface` is already there, with these fields:
///
/// | Field | What it is |
/// | --- | --- |
/// | `color: vec3f` | The surface's colour, without light |
/// | `world: vec3f` | Its position in the world |
/// | `normal: vec3f` | The direction it faces, with a length of one |
/// | `custom: vec4u` | The copy's [`LodModel::custom`](crate::LodModel::custom) |
/// | `material: u32` | The number from [`Self::with_material`], or 0 |
///
/// The function can also read:
///
/// - **`lod_table: array<vec4f>`**, the numbers in the [`LodColorTable`] resource, which all
///   models share.
/// - **`LOD_MIXED`**, the `material` of far meshes. They blend all materials of a model, so you
///   can't tell leaves from bark there.
///
/// Add this plugin once, after `DefaultPlugins` and next to
/// [`LodletsPlugin`](crate::LodletsPlugin):
///
/// ```no_run
/// use bevy::prelude::*;
/// use bevy_lodlets::{LodColorPlugin, LodColorTable, LodletsPlugin};
///
/// const SNOW: &str = "
///     fn recolor(surface: LodSurface) -> vec3f {
///         let cover = lod_table[0].x * smoothstep(0.4, 0.8, surface.normal.y);
///         return mix(surface.color, vec3f(0.9), cover);
///     }
/// ";
///
/// fn snow(time: Res<Time>, mut table: ResMut<LodColorTable>) {
///     // Covers everything within a minute.
///     table.0 = vec![Vec4::X * (time.elapsed_secs() / 60.).min(1.)];
/// }
///
/// App::new()
///     .add_plugins((DefaultPlugins, LodletsPlugin, LodColorPlugin::new(SNOW)))
///     .add_systems(Update, snow)
///     .run();
/// ```
///
/// # What to expect
///
/// - **Multiplying the colour matches best.** Voxels and far meshes store the average colour of
///   the surfaces inside them. Multiplying the average gives the same result as multiplying each
///   surface. Other changes, such as a threshold on the colour or the normal, can look slightly
///   different on triangles.
/// - **Use linear RGB.** Convert sRGB colours before using them here. Results below zero become
///   zero, and results above one are cut off.
/// - **Far meshes have one `custom` for all of their copies.** It is zero unless you add a
///   [`LodCombinedData`] resource.
/// - **Materials of your own** must call the function themselves. [`StandardMaterial`] and
///   extensions that keep its shaders do this without your help. Elsewhere, pass the colour
///   through `recolored` in the deferred fragment shader:
///
///   ```wesl
///   import bevy_lodlets::copy::{custom, material_number, recolored};
///
///   color = recolored(color, normal, in);
///   ```
///
///   `custom(in)` and `material_number(in)` return the function's last two inputs, and also work
///   without this plugin.
/// - Cameras with [`ShowRepresentations`](crate::ShowRepresentations) ignore the function.
///
/// Write plain WGSL, without `import`, `@if` or `enable`. Two compilers read it, one for voxels
/// and far meshes and one for triangles. If it doesn't compile, no model is drawn, the log says
/// why, and [`LodModelStats::failed`](crate::LodModelStats::failed) counts the models.
pub struct LodColorPlugin {
    recolor: Cow<'static, str>,
    materials: HashMap<String, u16>,
}

impl LodColorPlugin {
    /// Supply WGSL that defines `recolor` with the [signature shown above](Self). You can
    /// also define constants and helper functions. Give them a distinctive prefix such as
    /// `snow_` to avoid name clashes with the built-in shaders.
    pub fn new(recolor: impl Into<Cow<'static, str>>) -> Self {
        Self {
            recolor: recolor.into(),
            materials: HashMap::new(),
        }
    }

    /// Gives a number to a material, so that `recolor` can tell it apart from others. Pass the
    /// material's name in the glTF file. Materials without a number have 0.
    ///
    /// The number is the same in every model with a material of that name. Several names can
    /// share a number. Numbers go up to 65,535, so none can be `LOD_MIXED`, which is 65,536.
    ///
    /// Capitals matter. Once the first models have loaded, the log warns about each name that
    /// none of them has.
    ///
    /// ```
    /// use bevy_lodlets::LodColorPlugin;
    ///
    /// const TINT: &str = "
    ///     fn recolor(surface: LodSurface) -> vec3f {
    ///         if surface.material != 1u { return surface.color; }
    ///         return surface.color * vec3f(1., 0.5, 0.2);
    ///     }
    /// ";
    ///
    /// LodColorPlugin::new(TINT)
    ///     .with_material("Oak leaves", 1)
    ///     .with_material("Maple leaves", 1);
    /// ```
    pub fn with_material(mut self, name: impl Into<String>, number: u16) -> Self {
        self.materials.insert(name.into(), number);
        self
    }
}

/// Numbers that all models share, which `recolor` in [`LodColorPlugin`] reads as
/// `lod_table: array<vec4f>`. Use it for the time of year, or for a table of looks with one
/// row for each species.
///
/// Change it at any time, and the next frame shows it. Its length can change too. An empty table
/// has one row of zeros in the shader.
///
/// **Reading past the end is safe, but gives zeros or some row of the table,** depending on the
/// GPU. Compare an index with `arrayLength(&lod_table)` first if it could be too large.
#[derive(Resource, Clone, Debug, Default, PartialEq)]
pub struct LodColorTable(pub Vec<Vec4>);

/// One copy of a model that is drawn together with others.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LodCopy {
    /// The entity with the [`LodModel`](crate::LodModel).
    pub entity: Entity,
    pub model: AssetId<LodModelAsset>,
    /// Where the copy is in the world. Its position is in the last column.
    pub world: Mat4,
    /// The copy's [`LodModel::custom`](crate::LodModel::custom).
    pub custom: [u32; 4],
}

/// Chooses the custom data of each mesh that joins many copies: [far meshes](crate::LodFarGroup)
/// and [world chunks](crate::LodChunks).
///
/// Such a mesh has room for one set of four numbers, so its copies can't keep their own. Add this
/// resource with a function that picks numbers to suit all of them, such as an average:
///
/// ```
/// use bevy::prelude::*;
/// use bevy_lodlets::LodCombinedData;
///
/// // The first number is a tint, stored with `f32::to_bits`.
/// let average = LodCombinedData::new(|copies| {
///     let tints = copies.iter().map(|copy| f32::from_bits(copy.custom[0]));
///     let tint = tints.sum::<f32>() / copies.len() as f32;
///     [tint.to_bits(), 0, 0, 0]
/// });
/// App::new().insert_resource(average);
/// ```
///
/// The function runs when a copy joins, leaves or changes its numbers, at most once per frame for
/// each mesh. The mesh isn't built again, and the new numbers show in the next frame. To use another function, or the same one
/// with different inputs, insert the resource again.
///
/// Without this resource, far meshes get zeros, and world chunks leave out every copy with
/// numbers other than zero. With it, those copies join chunks too.
///
/// **A mixed group loses its mix.** If half of the trees are red and half are green, all of them
/// get the same numbers in the distance. Group copies that look alike, or use small groups.
#[derive(Resource, Clone)]
pub struct LodCombinedData(Arc<Function>);

type Function = dyn Fn(&[LodCopy]) -> [u32; 4] + Send + Sync;

impl LodCombinedData {
    /// Pass a function that gets every copy in one mesh, in no particular order, and returns
    /// the numbers for the whole mesh. The list is never empty. The function runs on the render
    /// thread, so keep it fast.
    pub fn new(function: impl Fn(&[LodCopy]) -> [u32; 4] + Send + Sync + 'static) -> Self {
        Self(Arc::new(function))
    }
}

/// The app's [`LodCombinedData`] in the render world.
#[derive(Resource, Default)]
pub(super) struct Combined {
    own: Option<LodCombinedData>,
    /// Goes up with every new function.
    version: u64,
}

impl Combined {
    /// Calls `run` with the app's function, if there is one.
    pub fn with<T>(&self, scene: &Scene, run: impl FnOnce(Option<Combine>) -> T) -> T {
        let Some(own) = &self.own else {
            return run(None);
        };
        let function = |joined: &[JoinedCopy]| {
            let copies = joined.iter().filter_map(|copy| {
                let entity = Entity::from_bits(copy.object.0);
                Some(LodCopy {
                    entity,
                    model: scene.model(entity)?,
                    world: copy.world,
                    custom: copy.custom,
                })
            });
            let copies: Vec<_> = copies.collect();
            if copies.is_empty() {
                return [0; 4];
            }
            (own.0)(&copies)
        };
        run(Some(Combine {
            function: &function,
            version: self.version,
        }))
    }
}

pub(super) fn extract_combined(
    mut combined: ResMut<Combined>,
    new: Extract<Option<Res<LodCombinedData>>>,
) {
    let changed = match &*new {
        Some(new) => new.is_changed(),
        None => combined.own.is_some(),
    };
    if changed {
        combined.own = new.as_deref().cloned();
        combined.version += 1;
    }
}

/// The app's [`LodColorTable`] on the GPU.
#[derive(Resource)]
struct Table {
    /// Triangles bind the buffer itself.
    buffer: Replaceable<w::Buffer>,
    /// Voxels and far meshes bind this.
    layout: w::BindGroupLayout,
    group: Replaceable<w::BindGroup>,
}

/// An app's `recolor` and what it reads.
pub(super) struct Recolor<'a> {
    pub source: &'a str,
    pub materials: HashMap<String, u16>,
    /// The table for voxels and far meshes, at group 3 binding 0.
    pub resources: Resources,
    /// The table for triangles, at group 2 binding 5.
    pub table: Replaceable<w::Buffer>,
}

/// What `recolor` can read, for shaders with the table at the given place.
fn names(group: u32, binding: u32) -> String {
    format!(
        "{SURFACE}\nconst LOD_MIXED: u32 = {MIXED}u;\n\
         @group({group}) @binding({binding}) var<storage, read> lod_table: array<vec4f>;\n"
    )
}

/// The `material` of far meshes. Must match `MIXED` in `lodlets::surface`.
const MIXED: u32 = 1 << 16;

impl Table {
    fn new(device: &w::Device) -> Self {
        let label = Some("LODlets colours");
        let layout = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label,
            entries: &[w::BindGroupLayoutEntry {
                binding: 0,
                visibility: w::ShaderStages::FRAGMENT,
                ty: w::BindingType::Buffer {
                    ty: w::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let buffer = Self::buffer(device, &[]);
        Self {
            group: Self::group(device, &layout, &buffer).into(),
            buffer: buffer.into(),
            layout,
        }
    }

    fn buffer(device: &w::Device, rows: &[Vec4]) -> w::Buffer {
        // Empty buffers can't be bound.
        let rows = if rows.is_empty() { &[Vec4::ZERO] } else { rows };
        device.create_buffer_init(&w::util::BufferInitDescriptor {
            label: Some("LODlets colours"),
            contents: bytemuck::cast_slice(rows),
            usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
        })
    }

    fn group(device: &w::Device, layout: &w::BindGroupLayout, buffer: &w::Buffer) -> w::BindGroup {
        device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("LODlets colours"),
            layout,
            entries: &[w::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        })
    }
}

impl Plugin for LodColorPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<LodColorTable>()
            .insert_resource(Unknown(self.materials.keys().cloned().collect()))
            .add_systems(PostUpdate, warn_unknown);
    }

    fn finish(&self, app: &mut App) {
        let Some(render) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        let Some(device) = render.world().get_resource::<RenderDevice>() else {
            tracing::warn!("LodColorPlugin found no GPU device. Add it after DefaultPlugins");
            return;
        };
        let table = Table::new(device.wgpu_device());

        // Nothing has loaded yet, so the loader can still be replaced.
        let recolor = Recolor {
            source: &(names(3, 0) + &self.recolor),
            materials: self.materials.clone(),
            resources: Resources {
                layout: table.layout.clone(),
                group: table.group.clone(),
            },
            table: table.buffer.clone(),
        };
        let mut models = render
            .world_mut()
            .get_resource_mut::<Models>()
            .expect("LodColorPlugin needs LodletsPlugin");
        models.shared = Arc::new(Shared::new(Some(recolor)));
        render
            .insert_resource(table)
            .add_systems(ExtractSchedule, upload);
        set_recolor(app, names(2, 5) + &self.recolor);
    }
}

/// Names from [`LodColorPlugin::with_material`] that no model had so far.
#[derive(Resource)]
struct Unknown(BTreeSet<String>);

/// Warns once about names that no model has, after every model in the scene has loaded.
fn warn_unknown(
    mut unknown: ResMut<Unknown>,
    models: Query<&LodModel>,
    assets: Res<Assets<LodModelAsset>>,
    server: Option<Res<AssetServer>>,
) {
    if unknown.0.is_empty() || assets.is_empty() {
        return;
    }
    for (_, asset) in assets.iter() {
        for material in &asset.layout().scene.materials {
            if let Some(name) = &material.name {
                unknown.0.remove(name);
            }
        }
    }

    // A model that is still loading could have the missing names. A broken one never will.
    let loading = models.iter().any(|model| {
        let id = model.asset.id();
        let state = server.as_ref().and_then(|own| own.get_load_state(id));
        !assets.contains(id) && !matches!(state, Some(LoadState::Failed(_)))
    });
    if models.is_empty() || loading {
        return;
    }
    for name in std::mem::take(&mut unknown.0) {
        tracing::warn!(
            "LodColorPlugin has a number for \"{name}\", but no loaded model has a material with that name"
        );
    }
}

fn upload(
    rows: Extract<Res<LodColorTable>>,
    table: Res<Table>,
    (device, queue): (Res<RenderDevice>, Res<RenderQueue>),
) {
    if !rows.is_changed() {
        return;
    }
    let bytes: &[u8] = bytemuck::cast_slice(&rows.0);
    let old = table.buffer.get();
    if old.size() == bytes.len() as u64 {
        queue.write_buffer(&old, 0, bytes);
        return;
    }
    // `arrayLength` in the shader must match, so another length needs another buffer.
    let device = device.wgpu_device();
    let new = Table::buffer(device, &rows.0);
    table.group.set(Table::group(device, &table.layout, &new));
    table.buffer.set(new);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LodModelStats, LodletsPlugin};
    use bevy::render::pipelined_rendering::PipelinedRenderingPlugin;
    use bevy::{app::PluginsState, log::LogPlugin, window::ExitCondition, winit::WinitPlugin};
    use lodlets::ModelFile;
    use std::time::{Duration, Instant};

    /// Loads a model in an app with this colour function. Returns how many models are ready and
    /// how many failed.
    fn load(recolor: &'static str) -> (usize, usize) {
        let window = WindowPlugin {
            primary_window: None,
            exit_condition: ExitCondition::DontExit,
            ..default()
        };
        let plugins = DefaultPlugins
            .set(window)
            .disable::<LogPlugin>()
            .disable::<PipelinedRenderingPlugin>()
            .disable::<WinitPlugin>();
        let mut app = App::new();
        app.add_plugins((plugins, LodletsPlugin, LodColorPlugin::new(recolor)));
        while app.plugins_state() == PluginsState::Adding {
            bevy::tasks::tick_global_task_pools_on_main_thread();
        }
        app.finish();
        app.cleanup();

        let file = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../lodlets/tests/fixtures/card.lodlets"
        );
        let file = ModelFile::read(file).unwrap();
        let mut assets = app.world_mut().resource_mut::<Assets<LodModelAsset>>();
        let asset = assets.add(LodModelAsset::from(file));
        app.world_mut().spawn(LodModel::new(asset));

        let end = Instant::now() + Duration::from_secs(60);
        loop {
            app.update();
            let exit = app.should_exit();
            assert!(exit.is_none(), "{recolor} stopped the app: {exit:?}");
            let stats = *app.sub_app(RenderApp).world().resource::<LodModelStats>();
            if stats.ready + stats.failed > 0 {
                return (stats.ready, stats.failed);
            }
            assert!(Instant::now() < end, "{recolor} never loads: {stats:?}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn a_broken_colour_function_does_not_stop_the_app() {
        let good = "fn recolor(surface: LodSurface) -> vec3f { return surface.color; }";
        assert_eq!(load(good), (1, 0));
        for broken in [
            "fn recolor( {",
            "fn recolor(surface: LodSurface) -> vec3f { return 1u; }",
            "fn another(surface: LodSurface) -> vec3f { return surface.color; }",
        ] {
            assert_eq!(load(broken), (0, 1), "{broken}");
        }
    }
}
