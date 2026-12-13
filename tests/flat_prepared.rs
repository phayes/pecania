//! Prepared geometry through the Rust API and an application WESL consumer.
#[path = "../examples/support/workgroup.rs"]
#[allow(dead_code, unused_imports)]
mod app;
#[path = "support/closest.rs"]
mod closest;
#[path = "support/prepared_refit.rs"]
mod refit;
#[path = "support/prepared_spatial.rs"]
mod spatial;

use app::{finish, storage};
use mopmesh::workgroup::{
    Batch, Counts, MeshInput, PointJob, PreparedReport, QueryHit, QueryStatus as S,
    gpu::{Preparation, SetupError},
};

#[test]
fn reserve_by_capacity_and_limit_not_live_count() {
    use mopmesh::workgroup::BatchLayout;
    let layout = BatchLayout::empty(&[0, 1, 2, 3, 4, 8, 33].map(|faces| Counts {
        faces,
        ..Default::default()
    }))
    .unwrap();
    let sizes = Preparation::new(9).with_index().storage(&layout);
    assert_eq!(sizes.levels, 4);
    assert_eq!(sizes.items, 27 * 32);
    assert_eq!(sizes.descriptors, 7 * 64);
    assert_eq!(sizes.features, 32);
    assert_eq!(sizes.triangles, 51 * 64);
    let plain = Preparation::new(9).with_features().storage(&layout);
    assert_eq!(plain.features, 51 * 32);
    assert_eq!((plain.levels, plain.branches), (0, 0));
    assert_eq!(std::mem::size_of::<PointJob>(), PointJob::BYTES);
    assert!(PreparedReport::from_bytes(&[0; 64]).is_none());
    assert!(QueryHit::from_bytes(&[0; 48]).is_none());
    let mut missing = [0u32; 16];
    missing[13] = 1;
    missing[15] = 5;
    let desc = PreparedReport::from_bytes(bytemuck::cast_slice(&missing)).unwrap();
    assert_eq!((desc.status, desc.capture), (S::Resource, None));
    missing[14] = 1;
    assert!(PreparedReport::from_bytes(bytemuck::cast_slice(&missing)).is_none());
}

#[test]
fn decode_completed_epochs_and_reject_partial_slots() {
    let mut row = [2u32, 2, 5, 6, 0, 1, 0, 3, 11, 2, 0, 8, 0, 1, 5, 2];
    let read = |words: &[u32; 16]| PreparedReport::from_bytes(bytemuck::cast_slice(words));
    assert_eq!(read(&row).unwrap().tree, Some((8, 0)));
    row[15] = 0x80000001;
    assert!(read(&row).is_none());
    row[15] = 2;
    row[14] = 4;
    assert!(read(&row).is_none());
    row = [0; 16];
    row[13] = u32::MAX;
    row[15] = 7;
    assert_eq!(read(&row).unwrap().status, S::Exhausted);
    row[13] -= 1;
    assert!(read(&row).is_none());
    let mut hit = [0u32; 12];
    hit[4] = 1f32.to_bits();
    hit[8..11].fill(1);
    assert_eq!(
        QueryHit::from_bytes(bytemuck::cast_slice(&hit))
            .unwrap()
            .feature_mask(),
        1
    );
    hit[10] = 0;
    assert!(QueryHit::from_bytes(bytemuck::cast_slice(&hit)).is_none());
}

#[test]
#[ignore = "requires a GPU adapter"]
fn downstream_picks_survive_ties_and_refuse_a_failed_recapture() {
    let (device, queue) = app::device();
    let module = device.create_shader_module(mopmesh::wgpu::ShaderModuleDescriptor {
        label: Some("pick"),
        source: mopmesh::wgpu::ShaderSource::Wgsl(app::shader("workgroup_prepared").into()),
    });
    let kernel = app::Kernel::new(&device, &module, "pick", None);
    let faces = [[0, 1, 2], [3, 4, 5], [6, 7, 8]];
    let batch = Batch::build(&[MeshInput::new(9, &faces)]).unwrap();
    let gpu = batch.upload(&device).unwrap();
    // Equal distances at the exact inclusive radius. The first face
    // misses. Two different vertex triples occupy the same triangle.
    let xyz: Vec<[f32; 4]> = [6., 2., 2.]
        .into_iter()
        .flat_map(|x| [[x, 0., 0., 1.], [x + 1., 0., 0., 1.], [x, -1., 0., 1.]])
        .collect();
    let values = storage(&device, "points", &xyz);
    let pos = gpu.positions(&values).unwrap();
    let mut job = PointJob::new(0, 1, [2., 1., 0.]);
    job.max_distance_squared = 1.;
    let mut second = job;
    second.epoch = 2;
    let jobs = storage(&device, "queries", &[job.words(), second.words()]);
    let output = storage(&device, "picks", &[[0u32; 12]; 2]);
    let base = Preparation::new(3).with_features();
    let short = gpu
        .prepare_surface(&pos, Preparation::new(2).with_index())
        .unwrap();
    let limited = short.nearest(&jobs, 1).unwrap();
    let mut e = device.create_command_encoder(&Default::default());
    pos.mark_written(&mut e);
    short.encode(&mut e);
    limited.encode(&mut e);
    let w = finish(&device, &queue, e, &[limited.reports()]);
    assert_eq!(
        QueryHit::from_bytes(bytemuck::cast_slice(&w))
            .unwrap()
            .status,
        S::Limit
    );
    for plan in [base, base.with_index()] {
        queue.write_buffer(&values, 0, bytemuck::cast_slice(&xyz));
        let prepared = gpu.prepare_surface(&pos, plan).unwrap();
        let pass = kernel.bind(&[
            (0, prepared.descriptors()),
            (1, prepared.triangles()),
            (2, prepared.nodes()),
            (3, prepared.features().unwrap()),
            (4, &jobs),
            (5, &output),
        ]);
        for step in 0..2 {
            if step == 1 {
                queue.write_buffer(&values, 0, bytemuck::cast_slice(&[f32::INFINITY]));
            }
            let mut e = device.create_command_encoder(&Default::default());
            pos.mark_written(&mut e);
            prepared.encode(&mut e);
            pass.encode(&mut e, 1u32);
            let w = finish(&device, &queue, e, &[&output]);
            if step == 0 {
                assert_eq!(w[7], 1);
                assert_eq!(&w[4..7], &faces[1]);
                assert_eq!(w[11], 1);
                assert_eq!(
                    [0, 1, 2, 3].map(|i| f32::from_bits(w[i])),
                    [0., 0., -1., 0.5]
                );
                assert_eq!(w[19], 6);
            } else {
                assert_eq!((w[7], w[19]), (6, 3));
            }
        }
    }
}

fn decode<T>(words: &[u32], bytes: usize, parse: fn(&[u8]) -> Option<T>) -> Vec<T> {
    bytemuck::cast_slice(words)
        .chunks_exact(bytes)
        .map(|row| {
            parse(row)
                .unwrap_or_else(|| panic!("bad row {:?}", bytemuck::cast_slice::<_, u32>(row)))
        })
        .collect()
}

#[test]
#[ignore = "requires a GPU adapter"]
fn query_captured_batch_and_replace_it() {
    let (device, queue) = app::device();
    assert!(mopmesh::geometry_pipeline_options(&[]).metal_strict_math);
    let faces = [[0, 1, 2], [2, 1, 3]];
    let square = MeshInput::new(4, &faces);
    let empty = MeshInput::new(0, &[]);
    let first = square.with_spare(Counts {
        faces: 4,
        vertices: 1,
        edges: 0,
    });
    let batch = Batch::build(&[first, empty, square, square]).unwrap();
    let gpu = batch.upload(&device).unwrap();
    let a = [0f32, 0., 0., 1.];
    let b = [2., 0., 0., 1.];
    let c = [0., 2., 0., 1.];
    let d = [2., 2., 0., 1.];
    let bad = [f32::NAN, 0., 0., 1.];
    // Mesh 2 has a collapsed first face. Its *second* face is the singleton.
    let xyz = storage(
        &device,
        "original",
        &[a, b, c, d, bad, b, b, c, d, a, b, c, bad],
    );
    let pos = gpu.positions(&xyz).unwrap();
    let plan = Preparation::new(4).with_features().with_index();
    let snapshot = gpu.prepare_surface(&pos, plan).unwrap();
    let mut jobs = vec![
        PointJob::new(0, 1, [1., 1., 1.]),
        PointJob::new(0, 1, [1., 1., 1.]),
        PointJob::new(0, 1, [1.5, 1.5, 1.]),
        PointJob::new(0, 1, [2., 2., 0.]),
        PointJob::new(1, 1, [0.; 3]),
        PointJob::new(2, 1, [2., 2., 1.]),
        PointJob::new(3, 1, [0.; 3]),
        PointJob::new(4, 1, [0.; 3]),
        PointJob::new(0, 0, [0.; 3]),
        PointJob::new(0, 1, [f32::NAN; 3]),
        PointJob::new(0, 2, [0.; 3]),
        PointJob::new(2, 2, [2., 2., 1.]),
    ];
    jobs[0].max_distance_squared = 1.;
    jobs[1].max_distance_squared = 1f32.next_down();
    jobs[3].max_distance_squared = 0.;
    let data = storage(
        &device,
        "jobs",
        &jobs
            .iter()
            .copied()
            .map(PointJob::words)
            .collect::<Vec<_>>(),
    );
    let count = jobs.len() as u32;
    assert!(matches!(
        snapshot.nearest(&data, count + 1),
        Err(SetupError::TooShort { .. })
    ));
    let query = snapshot.nearest(&data, count).unwrap();
    let scan = snapshot.nearest_scan(&data, count).unwrap();
    for run in 0..3 {
        let mut encoder = device.create_command_encoder(&Default::default());
        if run == 0 {
            pos.mark_written(&mut encoder);
            snapshot.encode(&mut encoder);
        } else if run == 1 {
            queue.write_buffer(&xyz, 0, bytemuck::cast_slice(&bad));
            pos.mark_written(&mut encoder);
        } else {
            snapshot.encode(&mut encoder);
        }
        query.encode(&mut encoder);
        scan.encode(&mut encoder);
        let words = finish(
            &device,
            &queue,
            encoder,
            &[
                snapshot.descriptors(),
                query.reports(),
                scan.reports(),
                snapshot.features().unwrap(),
            ],
        );
        let (descs, words) = words.split_at(4 * 16);
        let reports = decode(descs, PreparedReport::BYTES, PreparedReport::from_bytes);
        let (results, words) = words.split_at(jobs.len() * 12);
        let (baseline, ids) = words.split_at(jobs.len() * 12);
        let hits = decode(results, QueryHit::BYTES, QueryHit::from_bytes);
        let reference = decode(baseline, QueryHit::BYTES, QueryHit::from_bytes);
        for (hit, original) in hits.iter().zip(reference) {
            assert_eq!(
                QueryHit {
                    tested: original.tested,
                    visits: 0,
                    ..*hit
                },
                original
            );
        }
        if run == 2 {
            assert_eq!(hits[0].status, S::Stale);
            assert_eq!(hits[10].status, S::BadInput);
            assert_eq!((hits[11].status, hits[11].face), (S::Hit, 1));
            assert!(reports.iter().all(|r| r.epoch == 2));
            assert_eq!(reports[0].status, S::BadInput);
            assert_eq!(reports[2].tree, Some((4, 1)));
            continue;
        }
        assert_eq!(reports[0].tree, Some((0, 2)));
        assert_eq!(reports[1].status, S::Empty);
        assert_eq!(reports[2].tree, Some((4, 1)));
        assert_eq!(reports[3].status, S::BadInput);
        assert_eq!(&ids[8..11], &faces[1]);
        let fe = batch.layout().meshes()[0].fe as usize;
        assert_eq!(&ids[4..7], &batch.words()[fe..fe + 3]);
        assert_eq!(&ids[12..15], &batch.words()[fe + 3..fe + 6]);
        assert_eq!(ids[5] ^ ids[12], 1);
        assert_eq!(&ids[7 * 8..7 * 8 + 3], &faces[1]);
        assert_eq!(
            hits.iter().map(|h| h.status).collect::<Vec<_>>(),
            [
                S::Hit,
                S::Empty,
                S::Hit,
                S::Hit,
                S::Empty,
                S::Hit,
                S::BadInput,
                S::Resource,
                S::Stale,
                S::BadInput,
                S::Stale,
                S::Stale
            ]
        );
        assert_eq!((hits[0].face, hits[0].feature_mask()), (0, 6));
        assert_eq!((hits[2].face, hits[2].feature_mask()), (1, 7));
        assert_eq!((hits[3].face, hits[3].feature_mask()), (1, 4));
        assert_eq!(hits[5].face, 1);
        assert_eq!(hits[5].point, [2., 2., 0.]);
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn sparse_tree_agrees_with_scan_and_independent_reference() {
    let (device, queue) = app::device();
    let mut points = Vec::new();
    let mut faces = Vec::new();
    let mut reference = Vec::new();
    for i in 0..195u32 {
        let x = i as f32 * 3.;
        let h = if i % 5 == 0 { 0. } else { 2. };
        let tri = [[x, 0., 0., 1.], [x + 2., 0., 0., 1.], [x, h, 0., 1.]];
        points.extend(tri);
        faces.push([3 * i, 3 * i + 1, 3 * i + 2]);
        reference.push(closest::Triangle::new(
            tri.map(|v| [0, 1, 2].map(|j| f64::from(v[j]))),
        ));
    }
    let prefix = MeshInput::new(3, &[[0, 1, 2]]).with_spare(Counts {
        faces: 7,
        ..Default::default()
    });
    let gpu = Batch::build(&[prefix, MeshInput::new(points.len() as u32, &faces)])
        .unwrap()
        .upload(&device)
        .unwrap();
    points.splice(..0, [[0., 0., 0., 1.], [0., 1., 0., 1.], [1., 0., 0., 1.]]);
    let pos = gpu.positions(&storage(&device, "points", &points)).unwrap();
    let snap = gpu
        .prepare_surface(&pos, Preparation::new(195).with_index())
        .unwrap();
    assert!(snap.features().is_none());
    let jobs: Vec<_> = (0..317)
        .map(|i| {
            PointJob::new(
                1,
                1,
                [
                    (i * 19 % 585) as f32 + 0.25,
                    (i % 11) as f32 * 0.25 - 0.5,
                    0.5,
                ],
            )
        })
        .collect();
    let work = storage(
        &device,
        "jobs",
        &jobs
            .iter()
            .copied()
            .map(PointJob::words)
            .collect::<Vec<_>>(),
    );
    let query = snap.nearest(&work, jobs.len() as u32).unwrap();
    let scan = snap.nearest_scan(&work, jobs.len() as u32).unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    pos.mark_written(&mut encoder);
    snap.encode(&mut encoder);
    query.encode(&mut encoder);
    scan.encode(&mut encoder);
    let words = finish(&device, &queue, encoder, &[query.reports(), scan.reports()]);
    let rows = decode(&words, QueryHit::BYTES, QueryHit::from_bytes);
    let (hits, baseline) = rows.split_at(jobs.len());
    for ((hit, original), job) in hits.iter().zip(baseline).zip(jobs) {
        assert_eq!(hit.status, S::Hit);
        assert!(hit.tested < original.tested && hit.visits > 0);
        assert_eq!(
            QueryHit {
                tested: original.tested,
                visits: 0,
                ..*hit
            },
            *original
        );
        let p = job.point.map(f64::from);
        let min_d2 = reference
            .iter()
            .flatten()
            .map(|tri| tri.closest(p).squared)
            .fold(f64::MAX, f64::min);
        assert!((f64::from(hit.distance_squared) - min_d2).abs() < 1e-5);
        let tri = reference[hit.face as usize].unwrap();
        assert_eq!(tri.area2, 4.);
        let projected = tri.at(tri.closest(p).barycentric);
        assert_eq!(hit.point, projected.map(|v| v as f32));
    }
}
