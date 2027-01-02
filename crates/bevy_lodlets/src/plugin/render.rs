use super::*;

/// Formats of Bevy's G-buffer in the order its materials write them: normals, motion
/// vectors, surface properties and lighting pass.
const TARGETS: [w::TextureFormat; 4] = [
    NORMAL_PREPASS_FORMAT,
    MOTION_VECTOR_PREPASS_FORMAT,
    DEFERRED_PREPASS_FORMAT,
    DEFERRED_LIGHTING_PASS_ID_FORMAT,
];

/// Render targets for Bevy's deferred pass.
pub(super) fn formats() -> Formats {
    Formats {
        colors: TARGETS.to_vec(),
        depth: CORE_3D_DEPTH_FORMAT,
        // Glow and material properties for the plain meshlet shader.
        words: [0, 0x00ff004d],
    }
}

/// Shaders that fill Bevy's G-buffer and shadow maps. Meshlets without a material get a plain
/// matte surface. Pass how to change the colours of voxels and far meshes, if an app does.
pub(super) fn programs(recolor: Option<Recolor>) -> Programs {
    let [mut model, mut far] = [shaders::MODEL, shaders::FAR].map(Cow::from);
    if let Some(own) = &recolor {
        let sources = [shaders::RECOLORED_MODEL, shaders::RECOLORED_FAR];
        [model, far] = sources.map(|source| format!("{source}\n{}", own.source).into());
    }
    let early_depth = Some(match &recolor {
        Some(own) => format!("{}\n{}", shaders::EARLY_RECOLORED_MODEL, own.source).into(),
        None => shaders::EARLY_MODEL.into(),
    });
    let resources = recolor.map(|own| own.resources);
    Programs {
        placements: Some(draw::PlacementTable {
            selection: shaders::PICK,
            stride: shaders::PLACEMENT_BYTES,
        }),
        meshlets: Program {
            source: shaders::MESHLETS.into(),
            vertex: "camera_corner",
            solid: "camera",
            tested: "camera_holes",
            shadow: Some(ShadowProgram {
                vertex: "shadow_only",
                holes: "shadow_holes",
                clamped_vertex: "shadow_clamped",
                clamped_depth: "shadow_depth",
            }),
            always_fades: false,
            resources: None,
        },
        far: Program {
            source: far,
            vertex: "corner",
            solid: "far",
            tested: "far",
            shadow: None,
            always_fades: true,
            resources: resources.clone(),
        },
        voxels: draw::VoxelProgram {
            source: model,
            vertex: "corner",
            early_depth,
            clipped: "clipped",
            camera: "camera",
            shadow: "shadow",
            resources,
        },
    }
}

/// Where a camera and its shadow maps are drawn.
struct Screen<'a> {
    /// G-buffer images in the order of [`TARGETS`].
    colors: [&'a ColorAttachment; 4],
    depth: &'a ViewDepthStencilTexture,
    /// The copy of the depth that later passes read.
    snapshot: &'a w::Texture,
    size: w::Extent3d,
    viewport: UVec4,
    lights: &'a [(&'a ShadowView, &'a ExtractedView, &'a ViewUniformOffset)],
    times: Option<(&'a StepTimes, &'a w::Device)>,
}

impl Canvas for Screen<'_> {
    fn begin<'e>(&self, encoder: &'e mut w::CommandEncoder, view: usize) -> w::RenderPass<'e> {
        if let Some(light) = view.checked_sub(1) {
            let (shadow, view, _) = self.lights[light];
            let depth = shadow.depth_attachment.get_attachment(w::StoreOp::Store);
            let pass = w::RenderPassDescriptor {
                label: Some("LODlets model shadows"),
                depth_stencil_attachment: Some(depth),
                ..default()
            };
            return draw::begin(encoder, &pass, view.viewport);
        }
        let depth = self.depth.get_attachment(w::StoreOp::Store);
        let pass = w::RenderPassDescriptor {
            label: Some("LODlets models"),
            color_attachments: &self.colors.map(|c| Some(c.get_attachment())),
            depth_stencil_attachment: Some(depth),
            ..default()
        };
        draw::begin(encoder, &pass, self.viewport)
    }

    fn copy_depth(&self, encoder: &mut w::CommandEncoder) {
        encoder.copy_texture_to_texture(
            self.depth.texture().as_image_copy(),
            self.snapshot.as_image_copy(),
            self.size,
        );
    }

    fn mark(
        &self,
        encoder: &mut w::CommandEncoder,
        done: &'static str,
        view: usize,
        layer: Option<&w::TextureView>,
    ) {
        let Some((times, device)) = self.times else {
            return;
        };
        // Wait for the last write to the shadow or camera texture before timing the step's end.
        let shadow_map = view.checked_sub(1).and_then(|light| {
            let views = &self.lights[light].0.depth_attachment.depth_stencil_views;
            views.depth_only_view().map(|view| &**view)
        });
        let after = match layer.or(shadow_map) {
            Some(view) => draw::After::Depth(view),
            None => draw::After::Integers(&self.colors[2].texture.default_view),
        };
        times.done(device, encoder, done, after);
    }
}

pub(super) fn draw_models(
    camera: ViewQuery<CameraData>,
    shadows: Query<(&ShadowView, &ExtractedView, &ViewUniformOffset), Without<Camera3d>>,
    (scene, number, times, lighting): (
        Res<Scene>,
        Res<FrameCount>,
        Option<Res<StepTimes>>,
        lighting::Lighting,
    ),
    (mut models, mut stats): (ResMut<Models>, ResMut<LodModelStats>),
    (views, last_views): (Res<ViewUniforms>, Res<PreviousViewUniforms>),
    (bevy_views, groups): (Res<PrepassViewBindGroup>, Res<MaterialBindGroupAllocators>),
    (device, queue, mut ctx): (Res<RenderDevice>, Res<RenderQueue>, RenderContext),
) {
    let (
        view,
        jitter,
        offset,
        depth,
        textures,
        last_offset,
        lights,
        msaa,
        resolution,
        bias,
        (skip, paint, matte, wire, builtin_lighting, quality),
    ) = camera.into_inner();
    if *msaa != Msaa::Off || scene.is_empty() {
        return;
    }
    let Some(textures) = textures else { return };
    if textures.deferred.is_none() {
        return;
    }
    let Some(last_offset) = last_offset else {
        models.budget.skip_frame();
        return;
    };
    let (Some(deferred), Some(route), Some(normal), Some(motion), Some(snapshot)) = (
        &textures.deferred,
        &textures.deferred_lighting_pass_id,
        &textures.normal,
        &textures.motion_vectors,
        &textures.depth,
    ) else {
        models.budget.skip_frame();
        return;
    };
    let Some(textures_depth) = textures.depth_only_view() else {
        models.budget.skip_frame();
        return;
    };
    let (Some(now), Some(before)) = (views.uniforms.buffer(), last_views.uniforms.buffer()) else {
        return;
    };
    let (Some(bevy_camera), Some(bevy_light)) =
        (&bevy_views.motion_vectors, &bevy_views.no_motion_vectors)
    else {
        return;
    };
    let models = &mut *models;
    let shared = models.shared.clone();
    let Some(pipelines) = shared.loader.pipelines() else {
        return;
    };

    // Leave gaps for sets of materials that aren't ready.
    let looks = |number: usize, set: &MaterialSet| {
        let (model, own) = models.ready(number, set)?;
        // All cameras need the same models in a frame, so wait for the materials in any case.
        let materials = own.materials(&groups)?;
        // Debug colours need the built-in shader.
        let (materials, version) = if paint || matte || wire {
            (vec![], 0)
        } else {
            (materials, own.version)
        };
        Some(Look {
            model: model.clone(),
            materials,
            version,
        })
    };
    let mut all_looks: Vec<_> = (0..scene.sets.end()).map(|_| None).collect();
    let ready = !builtin_lighting || scene.transmitting.is_empty() || lighting.ready(view);
    for (number, set, _) in scene.sets.drawn() {
        // Wait for the lighting shader along with the other material pipelines.
        if ready || !scene.transmitting.contains(&number) {
            all_looks[number] = looks(number, set);
        }
    }
    if scene.sets.drawn().any(|(i, _, _)| all_looks[i].is_none()) {
        models.budget.skip_frame();
    }
    if all_looks.iter().all(Option::is_none) {
        return;
    }

    // The camera comes first, then every shadow map.
    let lights = lights.into_iter().flat_map(|l| &l.lights);
    let lights: Vec<_> = lights.filter_map(|&l| shadows.get(l).ok()).collect();
    let quality = quality.map_or(scene.quality.view, |quality| quality.0);
    let quality = stats
        .timing
        .quality(quality, scene.settings.budget.minimum)
        .checked();
    let viewport = view.main_pass_viewport(resolution);
    let describe = |view: &ExtractedView, viewport, jitter, shadow| {
        let sampling = scene.drawing.sampling;
        describe(view, viewport, jitter, shadow, sampling, number.0)
    };
    let mut all = vec![describe(view, viewport, jitter, false)];
    let shadow_maps = lights.iter();
    all.extend(shadow_maps.map(|(_, v, _)| describe(v, v.viewport, None, true)));

    let device = device.wgpu_device();
    let id = all[0].id;
    let settings = FrameSettings {
        quality,
        sharpness: bias.map_or(0., |bias| bias.0),
        skip_hidden: skip,
        paint,
        store_shadows: scene.drawing.shadow_cache != ShadowCache::Off,
        crowds: true,
        voxel_passes: scene.drawing.voxel_passes,
        list_bytes: scene.settings.list_bytes,
    };
    let targets = Targets {
        view: now,
        previous: before,
        depth: textures_depth,
    };
    models.renderer.wireframe = wire;
    let worst = scene
        .settings
        .budget
        .minimum
        .unwrap_or(lodlets::ViewQuality::LOW)
        .checked();
    let pressure = stats.timing.pressure();
    models.renderer.crowd_scale =
        (1. + pressure).min(worst.voxel_size / quality.voxel_size.max(1e-6));
    let objects = match &models.chunks {
        Some(chunks) => chunks.prepare(&models.kept.scene, &mut all_looks),
        _ => &models.kept.scene,
    };
    let frame = models.renderer.prepare(
        (device, &queue),
        pipelines,
        &all,
        &settings,
        (all_looks, objects),
        targets,
    );
    let mut frame = match frame {
        Ok(frame) => frame,
        Err(error) => {
            models.budget.skip_frame();
            if models.too_large.insert(id) {
                tracing::error!("LODlets models can't be drawn: {error:#}");
            }
            return;
        }
    };
    models.too_large.remove(&id);
    if let Some(times) = &times {
        for &(step, time) in frame.stages() {
            times.cpu(step, time);
        }
    }
    let counts = frame.counts();
    stats.draws += counts.draws;
    stats.material_draws += counts.material_draws;
    stats.far_draws += counts.far_draws;
    stats.rounds += counts.rounds;

    let screen = Screen {
        colors: [normal, motion, deferred, route],
        depth,
        snapshot: &snapshot.texture.texture,
        size: textures.size,
        viewport,
        lights: &lights,
        times: times.as_deref().map(|times| (times, device)),
    };
    let light_offsets: Vec<_> = lights.iter().map(|(_, _, offset)| offset.offset).collect();
    let bindings = Bindings {
        offsets: [offset.offset, last_offset.offset],
        lights: &light_offsets,
        materials: Some([bevy_camera, bevy_light]),
    };
    let clip = scene.drawing.opaque_depth_clipping;
    let encoder = ctx.command_encoder();
    models.budget.begin(device, encoder, textures_depth);
    screen.mark(encoder, "start", 0, None);
    let renderer = &mut models.renderer;
    let recording = times.as_ref().map(|_| std::time::Instant::now());
    renderer.record(
        (device, pipelines),
        encoder,
        &mut frame,
        (bindings, clip),
        &screen,
    );
    if let (Some(times), Some(start)) = (&times, recording) {
        times.cpu("record", start.elapsed());
    }

    // Merge cached model depths into Bevy's shadow maps.
    let mut stored = None;
    for (light, layer) in frame.layers() {
        stored = Some(light + 1);
        let shadow = lights[light].0;
        let depth = shadow.depth_attachment.get_attachment(w::StoreOp::Store);
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("LODlets add model shadows"),
            depth_stencil_attachment: Some(depth),
            ..default()
        });
        shared.composite.draw(device, &mut pass, layer);
        stats.cached_shadow_views += usize::from(layer.ready);
    }
    if let Some(view) = stored {
        screen.mark(encoder, "add stored shadows", view, None);
    }
    stats.update_memory(renderer);
    models.budget.end(device, encoder, textures_depth);
    if stats.timing.target_ms.is_some() {
        models.timed_views.insert(view.retained_view_entity);
    }
}
