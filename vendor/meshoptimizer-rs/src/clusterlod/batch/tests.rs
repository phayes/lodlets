use super::*;
use alloc::vec;

fn grid(n: u32) -> (Vec<[f32; 3]>, Vec<u32>) {
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    for y in 0..=n {
        for x in 0..=n {
            positions.push([x as f32, y as f32, ((x + y) % 4) as f32 * 0.25]);
            if x < n && y < n {
                let i = y * (n + 1) + x;
                indices.extend_from_slice(&[i, i + 1, i + n + 1, i + n + 1, i + 1, i + n + 2]);
            }
        }
    }
    // Duplicates and degenerates, including a partial final run.
    indices.extend_from_slice(&[0, 0, 1, 0, 1, n + 1, 1, 1, 1]);
    (positions, indices)
}

fn mesh<'a>(positions: &'a mut [[f32; 3]], indices: &'a [u32]) -> Mesh<'a> {
    Mesh {
        indices,
        positions,
        attributes: None,
        vertex_lock: None,
        attribute_weights: &[],
        attribute_protect_mask: 0,
    }
}

fn cyclic(&[a, b, c]: &[u32; 3]) -> [u32; 3] {
    [a, b, c].min([b, c, a]).min([c, a, b])
}

fn check(groups: &[GroupOutput], indices: &[u32], c: Config) {
    let mut expected: Vec<_> = indices.as_chunks::<3>().0.iter().map(cyclic).collect();
    let mut original = Vec::new();
    for (id, group) in groups.iter().enumerate() {
        for cluster in &group.clusters {
            assert!(!cluster.indices.is_empty());
            assert_eq!(cluster.indices.len() % 3, 0);
            assert!(cluster.indices.len() / 3 <= c.max_triangles);
            let mut unique = cluster.indices.clone();
            unique.sort_unstable();
            unique.dedup();
            assert_eq!(cluster.vertex_count, unique.len());
            assert!(unique.len() <= c.max_vertices);
            if cluster.refined == -1 {
                original.extend(cluster.indices.as_chunks::<3>().0.iter().map(cyclic));
            } else {
                assert!((cluster.refined as usize) < id);
            }
        }
    }
    original.sort_unstable();
    expected.sort_unstable();
    assert_eq!(original.len(), expected.len());
    assert!(original == expected);
}

#[test]
fn batches_keep_faces_and_fold_results_in_order() {
    let (mut positions, indices) = grid(185);
    let mut config = default_config(64).unwrap();
    config.max_vertices = 51;
    config.partition_size = 4;
    let builder = BatchBuilder::default();
    let mut ws = Workspace::default();
    let groups = builder
        .build(config, mesh(&mut positions, &indices), &mut ws)
        .unwrap();
    check(&groups, &indices, config);
    assert!(ws.usage().bytes <= ws.limits().max_bytes);
    assert!(ws.usage().work <= ws.limits().max_work);
    #[cfg(feature = "parallel")]
    for workers in [1, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let other = pool
            .install(|| builder.build(config, mesh(&mut positions, &indices), &mut ws))
            .unwrap();
        assert!(groups == other);
    }
}

#[test]
fn bad_indices_and_limited_workspaces_fail_without_poisoning_the_next_call() {
    let (mut positions, mut indices) = grid(187);
    let builder = BatchBuilder::default();
    let c = default_config(128).unwrap();
    let mut ws = Workspace::default();
    let last = indices.len() - 1;
    indices[last] = u32::MAX;
    assert_eq!(
        builder.build(c, mesh(&mut positions, &indices), &mut ws),
        Err(Error::IndexOutOfBounds)
    );
    indices[last] = 1;
    for limits in [
        Limits {
            max_bytes: 2 << 20,
            ..Limits::default()
        },
        Limits {
            max_work: 150_000,
            ..Limits::default()
        },
    ] {
        let mut limited = Workspace::new(limits);
        assert_eq!(
            builder.build(c, mesh(&mut positions, &indices), &mut limited),
            Err(Error::LimitExceeded)
        );
    }
    let groups = builder
        .build(c, mesh(&mut positions, &indices), &mut ws)
        .unwrap();
    check(&groups, &indices, c);
    let mut small = vec![[0., 0., 0.], [0., 1., 0.], [1., 0., 0.]];
    let triangle = [0, 1, 2];
    assert_eq!(
        builder
            .build(c, mesh(&mut small, &triangle), &mut ws)
            .unwrap(),
        build(c, mesh(&mut small, &triangle), &mut ws).unwrap()
    );
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires a native compute adapter"]
fn device_runs_keep_the_entire_topology_and_reuse_pipelines() {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let builder = BatchBuilder::with_gpu(&device, &queue);
    let (mut positions, mut indices) = grid(512);
    // Stable shuffle so the spatial path has a meaningful job.
    let mut state = 31u32;
    let faces = indices.as_chunks_mut::<3>().0;
    for i in (1..faces.len()).rev() {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        faces.swap(i, state as usize % (i + 1));
    }
    let mut c = default_config(128).unwrap();
    c.max_vertices = 93;
    let mut ws = Workspace::default();
    let first = builder
        .build(c, mesh(&mut positions, &indices), &mut ws)
        .unwrap();
    assert!(builder.device.as_ref().unwrap().initialized());
    check(&first, &indices, c);
    let mut tiny = Workspace::new(Limits {
        max_bytes: 64,
        ..Limits::default()
    });
    // CPU setup fails after submission. A successful map still permits
    // the next build to use the same device.
    assert_eq!(
        builder.build(c, mesh(&mut positions, &indices), &mut tiny),
        Err(Error::LimitExceeded)
    );
    assert!(builder.gpu_available());
    {
        let mut small = Context::new(&mut tiny).unwrap();
        let gpu = builder.device.as_ref().unwrap();
        let pending = gpu
            .submit(&indices, &positions, c, false, &mut small)
            .unwrap()
            .unwrap();
        assert_eq!(pending.finish(&mut small), Err(Error::LimitExceeded));
        assert!(builder.gpu_available());
    }
    let second = builder
        .build(c, mesh(&mut positions, &indices), &mut ws)
        .unwrap();
    assert!(first == second);
    // The GPU path for shuffled faces with locally ordered vertices
    // sorts by the minimum vertex. Compare the entire stable permutation.
    let mut ctx = Context::new(&mut ws).unwrap();
    let ordered = sort_by_vertex(&indices, positions.len(), &mut ctx).unwrap();
    let gpu = builder.device.as_ref().unwrap();
    let tags = gpu
        .submit(&indices, &positions, c, true, &mut ctx)
        .unwrap()
        .unwrap()
        .finish(&mut ctx)
        .unwrap()
        .unwrap();
    for (face, tag) in ordered.as_chunks::<3>().0.iter().zip(&tags) {
        let start = 3 * (tag & 0x00ff_ffff) as usize;
        assert_eq!(face, &indices[start..start + 3]);
    }
    c.max_vertices = 192;
    assert!(gpu
        .submit(&indices, &positions, c, false, &mut ctx)
        .unwrap()
        .is_none());
    c.max_vertices = 93;
    let mut initial = builder
        .start(&indices, Positions::from_packed(&positions), c, &mut ctx)
        .unwrap()
        .unwrap();
    initial.readback.as_mut().unwrap().disconnect();
    let (recovered, sorted, _) = initial
        .finish(
            &indices,
            Positions::from_packed(&positions),
            c,
            true,
            &mut ctx,
        )
        .unwrap();
    assert!(!builder.gpu_available());
    assert!(!recovered.is_empty());
    assert_eq!(
        sorted,
        crate::spatial_sort_triangles(
            &indices,
            Positions::from_packed(&positions),
            &mut Workspace::default()
        )
        .unwrap()
    );
    assert!(gpu
        .submit(&indices, &positions, c, false, &mut ctx)
        .unwrap()
        .is_none());
    drop(ctx);
    c.max_vertices = 192;
    let cpu = BatchBuilder::default();
    let (mut positions, indices) = grid(130);
    assert!(
        builder
            .build(c, mesh(&mut positions, &indices), &mut ws)
            .unwrap()
            == cpu
                .build(c, mesh(&mut positions, &indices), &mut ws)
                .unwrap()
    );
}

#[test]
fn locality_samples_indices_and_ignores_unused_positions() {
    use locality::Order;
    let mut ws = Workspace::default();
    let mut ctx = Context::new(&mut ws).unwrap();
    let mut positions: Vec<_> = (0..65536).map(|x| [x as f32, 0., 0.]).collect();
    positions.push([f32::MAX; 3]);
    let p = Positions::from_packed(&positions);
    let mut indices = Vec::new();
    for span in [1, 4096, 65535] {
        indices.clear();
        for i in 0..65536 {
            let face = if span == 65535 {
                [i, 0, 65535]
            } else {
                [i, i ^ span, i]
            };
            indices.extend_from_slice(&face);
        }
        let expected = match span {
            1 => Order::Tight,
            4096 => Order::Local,
            _ => Order::Scattered,
        };
        assert_eq!(locality::classify(&indices, p, &mut ctx).unwrap(), expected);
    }
    indices.clear();
    for i in 0..65536 {
        let v = i * 25173 % 65536;
        indices.extend_from_slice(&[v, v ^ 1, v ^ 2]);
    }
    assert_eq!(
        locality::classify(&indices, p, &mut ctx).unwrap(),
        Order::ByVertex
    );
    let sorted = sort_by_vertex(&indices, positions.len(), &mut ctx).unwrap();
    let mut reference = indices.as_chunks::<3>().0.to_vec();
    reference.sort_by_key(|t| *t.iter().min().unwrap());
    assert_eq!(sorted, reference.as_flattened());
}

#[test]
fn combined_partition_preserves_group_order_and_seam_locks() {
    let (mut positions, mut indices) = grid(24);
    // Split some indexed positions and pin several of the duplicates.
    let original = positions.len() as u32;
    positions.extend_from_within(..);
    for (i, v) in indices.iter_mut().enumerate() {
        if i % 7 == 0 {
            *v += original;
        }
    }
    let mut flags = vec![VertexFlags::EMPTY; positions.len()];
    for flag in flags.iter_mut().step_by(19) {
        *flag = VertexFlags::LOCK;
    }
    let mut config = default_config(32).unwrap();
    config.partition_size = 3;
    for spatial in [false, true] {
        for sort in [false, true] {
            config.partition_spatial = spatial;
            config.partition_sort = sort;
            let mut ws = Workspace::default();
            let mut input = mesh(&mut positions, &indices);
            input.vertex_lock = Some(&flags);
            let expected = build(config, input, &mut ws).unwrap();
            let mut input = mesh(&mut positions, &indices);
            input.vertex_lock = Some(&flags);
            let got = BatchBuilder::default()
                .build(config, input, &mut ws)
                .unwrap();
            assert!(got == expected);
        }
    }
}

#[test]
fn linear_scan_obeys_both_caps_even_with_collisions_and_degenerate_faces() {
    let mut ws = Workspace::default();
    let mut ctx = Context::new(&mut ws).unwrap();
    let mut config = default_config(128).unwrap();
    let mut indices: Vec<_> = (0..u32::MAX)
        .filter(|v| v.wrapping_mul(0x9e3779b9) >> 23 == 0)
        .take(600)
        .collect();
    indices.extend(core::iter::repeat_n(0, 3 * 513));
    for (v, t) in [(3, 1), (4, 4), (128, 49), (256, 512)] {
        config.max_vertices = v;
        config.max_triangles = t;
        let (clusters, out) = scan(&indices, config, &mut ctx).unwrap();
        assert_eq!(indices, out);
        let mut first = 0;
        for cluster in clusters {
            assert_eq!(first, cluster.offset);
            assert!((1..=t).contains(&(cluster.count / 3)));
            let mut unique = out[first..first + cluster.count].to_vec();
            unique.sort_unstable();
            unique.dedup();
            assert_eq!(unique.len(), cluster.vertices);
            assert!(unique.len() <= v);
            first += cluster.count;
        }
        assert_eq!(first, out.len());
    }
}

#[test]
fn uneven_jobs_retry_only_the_limited_item_and_pay_for_both_attempts() {
    let mut ws = Workspace::new(Limits {
        max_bytes: 4096,
        max_work: 51,
    });
    let mut ctx = Context::new(&mut ws).unwrap();
    let build = |id: usize, worker: &mut Context<'_>| -> Result<Vec<u32>, Error> {
        worker.tick(17)?;
        worker.alloc(if id == 0 { 700 } else { 10 })
    };
    let mut wave = jobs(2, &mut ctx, |id, limits, usage| {
        let mut ws = Workspace::new(limits);
        let result = build(id, &mut Context::new(&mut ws)?);
        *usage = ws.usage();
        result
    })
    .unwrap();
    assert!(wave[0].is_none());
    assert_eq!(wave[1].as_ref().unwrap().len(), 10);
    let retry = build(0, &mut ctx).unwrap();
    assert_eq!(retry.len(), 700);
    assert_eq!(ctx.tick(1), Err(Error::LimitExceeded));
    ctx.free(retry).unwrap();
    ctx.free(wave[1].take().unwrap()).unwrap();
    ctx.free(wave).unwrap();
    assert_eq!(ctx.bytes(), 0);
    drop(ctx);
    assert_eq!(ws.usage().work, 51);
    assert!(ws.usage().bytes <= ws.limits().max_bytes);
}
