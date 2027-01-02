use super::*;

impl Models {
    /// Starts one background load per asset.
    pub(super) fn start(
        &mut self,
        id: Id,
        asset: &LodModelAsset,
        device: &RenderDevice,
        queue: &RenderQueue,
    ) {
        if self.states.contains_key(&id) {
            return;
        }
        let (source, shared) = (asset.clone(), self.shared.clone());
        let (device, queue) = (device.wgpu_device().clone(), (**queue).clone());
        let task = AsyncComputeTaskPool::get().spawn(async move {
            let gpu = (&device, &queue);
            let loading = shared
                .loader
                .start_with(&source.0, gpu, source.residency())?;
            shared.composite.warm(&device);
            Ok(loading)
        });
        self.states
            .insert(id, (asset.clone(), State::Starting(task)));
    }

    /// The model and materials to draw with one of [`Scene::sets`], once both are ready.
    pub(super) fn ready(
        &self,
        number: usize,
        set: &MaterialSet,
    ) -> Option<(&Arc<DrawModel>, &Arc<Looks>)> {
        match self.looks.get(number)? {
            Status::Ready(looks) => Some((self.model(set)?, looks)),
            Status::Waiting | Status::Failed => None,
        }
    }

    /// Finds the models whose materials aren't ready. The value tells whether one failed.
    fn undressed(&self, scene: &Scene) -> HashMap<Id, bool> {
        let mut undressed: HashMap<_, _> = scene.bare().map(|id| (id, false)).collect();
        for (number, set) in scene.sets.iter() {
            let failed = match self.looks.get(number) {
                None | Some(Status::Ready(_)) => continue,
                Some(Status::Waiting) => false,
                Some(Status::Failed) => true,
            };
            *undressed.entry(set.id()).or_default() |= failed;
        }
        undressed
    }
}

impl State {
    /// Polls preparation and upload without waiting. Propagates errors from either stage.
    fn advance(&mut self) -> anyhow::Result<()> {
        if let Self::Starting(task) = self {
            match block_on(future::poll_once(task)).transpose()? {
                None => return Ok(()),
                Some(loading) => *self = Self::Loading(loading),
            }
        }
        if let Self::Loading(loading) = self
            && let Some(model) = loading.advance()?
        {
            *self = Self::Ready(model);
        }
        Ok(())
    }
}

type CameraViews<'w, 's> = Query<
    'w,
    's,
    (
        &'static ExtractedView,
        &'static Msaa,
        Has<bevy::core_pipeline::prepass::DeferredPrepass>,
        Option<&'static MainPassResolutionOverride>,
    ),
    With<ExtractedCamera>,
>;

/// Collects GPU reports from earlier frames, then advances model loads, far mesh builds and
/// detail loads. Loaded levels only change here, so all cameras in a frame draw the same ones.
pub(super) fn load(
    mut scene: ResMut<Scene>,
    mut models: ResMut<Models>,
    mut stats: ResMut<LodModelStats>,
    mut lights: ResMut<sky::Views>,
    views: CameraViews,
    (device, queue): (Res<RenderDevice>, Res<RenderQueue>),
    (times, combined): (Option<Res<StepTimes>>, Res<Combined>),
) {
    let models = &mut *models;
    models.timed_views.clear();
    let budget = scene.settings.budget;
    let memory_limit = budget.memory_limit();
    let cameras = || {
        views
            .iter()
            .filter(|(_, msaa, deferred, _)| **msaa == Msaa::Off && *deferred)
    };
    let pixels = cameras()
        .map(|(v, ..)| f64::from(v.viewport.z) * f64::from(v.viewport.w))
        .sum::<f64>();
    let work = pixels as f32 * (1. + (scene.len() as f32).ln_1p());
    let timing = models.budget.begin_frame_with_views(
        device.wgpu_device(),
        &queue,
        budget,
        work,
        cameras().map(|(view, _, _, resolution)| {
            describe(
                view,
                view.main_pass_viewport(resolution),
                None,
                false,
                LodSampling::Screen,
                0,
            )
        }),
        Some(&models.kept.scene),
    );
    if timing.unsupported && !stats.timing.unsupported {
        tracing::warn!("LODlets time control needs TIMESTAMP_QUERY. Keeping the selected quality.");
    }
    let mut next = LodModelStats {
        timing,
        memory_limit,
        peak_bytes: if stats.memory_limit == memory_limit {
            stats.peak_bytes
        } else {
            0
        },
        camera_meshlets: stats.camera_meshlets,
        shadow_meshlets: stats.shadow_meshlets,
        camera_triangles: stats.camera_triangles,
        hidden_meshlets: stats.hidden_meshlets,
        late_meshlets: stats.late_meshlets,
        camera_voxels: stats.camera_voxels,
        shadow_voxels: stats.shadow_voxels,
        camera_cells: stats.camera_cells,
        missed: stats.missed,
        list_payload: stats.list_payload,
        ..default()
    };
    let views = views
        .iter()
        .map(|(view, ..)| view_id(&view.retained_view_entity));
    let views: HashSet<_> = views.collect();
    models.too_large.retain(|view| views.contains(view));
    for totals in models.renderer.collect(|view| views.contains(&view)) {
        [next.camera_voxels, next.shadow_voxels] = totals.voxels;
        next.camera_cells = totals.cells;
        let meshlets = totals.meshlets;
        next.list_payload = meshlets.drawn.iter().sum::<u64>() * 16
            + meshlets.indexed * 12
            + totals.voxels.iter().sum::<u64>() * (256 + 8);
        [next.camera_meshlets, next.shadow_meshlets] = meshlets.drawn;
        next.camera_triangles = meshlets.camera_triangles;
        next.hidden_meshlets = meshlets.hidden;
        next.late_meshlets = meshlets.late;
        next.missed += meshlets.missed;
    }
    if next.missed > stats.missed {
        tracing::error!("LODlets lost {} meshlets", next.missed - stats.missed);
    }

    let undressed = models.undressed(&scene);
    for (id, (_, state)) in &mut models.states {
        if let Err(error) = state.advance() {
            tracing::error!("a LODlets model can't be drawn: {error:#}");
            *state = State::Failed;
        }
        match (state, undressed.get(id)) {
            (State::Failed, _) | (State::Ready(_), Some(true)) => next.failed += 1,
            (State::Starting(_) | State::Loading(_), _) | (_, Some(false)) => next.loading += 1,
            (State::Ready(_), None) => next.ready += 1,
        }
    }
    let drawn = scene.sets.drawn();
    let drawn = drawn.filter(|(number, set, _)| models.ready(*number, set).is_some());
    next.waiting = scene.len() - drawn.map(|(.., count)| count).sum::<usize>();

    // Update far groups only after checking which members finished loading.
    next.pinned_bytes = models.shared.loader.pinned_bytes();
    next.memory.lighting = lights.memory();
    let working = |limit| next.memory.working(limit, next.pinned_bytes);
    let available = memory_limit.map(working);
    models.renderer.set_working_memory(available);
    if let Some(pipelines) = models.shared.loader.pipelines() {
        let mut update = Update {
            settings: scene
                .groups
                .iter()
                .map(|(&group, own)| (group_id(group), own.0))
                .collect(),
            pitch_scale: scene.quality.far.pitch_scale,
            most_bytes: available.map_or(scene.settings.far_bytes, |b| b / 8),
            ..default()
        };
        for (entity, object) in scene.members() {
            let Some(group) = object.group.map(group_id) else {
                continue;
            };
            match models.states.get(&object.id) {
                Some((_, State::Ready(model))) => {
                    let member = Member {
                        key: (object_id(entity), model.id),
                        world: object.world,
                        seed: object.seed,
                        mode: object.mode,
                    };
                    update.members.push((group, member, object.custom, model));
                }
                Some((_, State::Starting(_) | State::Loading(_))) => {
                    update.loading.insert(group);
                }
                // Missing or failed assets must not stall the whole group.
                Some((_, State::Failed)) | None => {}
            }
        }
        let gpu = (device.wgpu_device(), &**queue);
        let groups = &mut models.renderer.groups;
        let totals = combined.with(&scene, |combine| {
            groups.update(gpu, pipelines, Update { combine, ..update })
        });
        next.far_ready = totals.ready;
        next.far_waiting = totals.waiting;
        next.far_failed = totals.failed;
        next.far_bytes = totals.bytes;
    }

    next.update_memory(&models.renderer);
    let mut streaming = scene.settings.streaming;
    if let Some(limit) = memory_limit {
        streaming.memory_bytes = next.memory.for_models(limit);
    }
    let (loader, wants) = (&models.shared.loader, &mut models.renderer.wants);
    let watch = times.as_deref().map(|times| times as &dyn Watch);
    next.streaming = loader.update_timed(device.wgpu_device(), wants, &streaming, watch);
    next.resident_bytes = loader.resident_bytes();
    next.update_memory(&models.renderer);
    models.kept.update(&mut scene);
    if let Some(mut settings) = scene.settings.chunks {
        let views: Vec<_> = cameras()
            .map(|(v, ..)| draw::ChunkView {
                clip_from_world: v.clip_from_view * v.world_from_view.to_matrix().inverse(),
                focal: if v.clip_from_view.w_axis.w == 0. {
                    0.5 * v.viewport.w as f32 * v.clip_from_view.y_axis.y.abs()
                } else {
                    0.
                },
            })
            .collect();
        let mut looks = vec![None; scene.sets.end()];
        for (i, set, _) in scene.sets.drawn() {
            looks[i] = models.ready(i, set).map(|(m, _)| m.clone());
        }
        // Far groups can have their own replacement. Do not replace their
        // members twice or leave a stored shadow from the first group.
        let far_ids: HashSet<_> = scene.members().map(|(_, o)| o.id).collect();
        for (i, set, _) in scene.sets.drawn() {
            if far_ids.contains(&set.id()) {
                looks[i] = None;
            }
        }
        let spare = memory_limit.map_or(settings.bytes, |limit| {
            next.room_for_chunks(limit, stats.chunks.bytes)
        });
        if let Some(ms) = timing.target_ms {
            let avg = stats.chunks.build_ms / stats.chunks.builds.max(1) as f32;
            let room = ms - timing.measured_ms.unwrap_or(0.);
            settings.builds = settings.builds.min((room / avg.max(0.1)).max(0.) as usize);
        }
        settings.bytes = settings.bytes.min(spare);
        let chunks = models.chunks.get_or_insert_with(Default::default);
        let (gpu, kept) = ((device.wgpu_device(), &**queue), &models.kept.scene);
        next.chunks = combined.with(&scene, |combine| {
            chunks.update(gpu, loader, (kept, &looks), &views, settings, combine)
        });
        next.resident_bytes = loader.resident_bytes();
        next.update_memory(&models.renderer);
    } else {
        models.chunks = None;
    }

    // Keep data for disabled lighting effects so they can restart quickly.
    // If the list of objects to draw grows later this frame, memory use can
    // exceed the budget until the next frame's check.
    let needed = |limit| next.needs_unused_lighting(limit, streaming.upload_bytes);
    if memory_limit.is_some_and(needed) {
        lights.release_unused();
        next.memory.lighting = lights.memory();
    }
    *stats = next;
}
