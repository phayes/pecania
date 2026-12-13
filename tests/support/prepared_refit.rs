use super::{app, decode, finish, storage};
use mopmesh::workgroup::{
    Batch, HEADER_WORDS, MeshInput, PreparedReport, QueryStatus as S, VertexReport,
    gpu::Preparation,
};

#[test]
#[ignore = "requires a GPU adapter"]
fn retry_after_relocation_keeps_the_original_neighbor_queryable() {
    use mopmesh::{
        ElementKind,
        workgroup::{Counts, PointJob, QueryHit, gpu::AttributeCopy},
    };
    let (device, queue) = app::device();
    let faces = [[0, 1, 2], [2, 1, 3]];
    let batch = Batch::build(&[MeshInput::new(4, &faces), MeshInput::new(3, &faces[..1])]).unwrap();
    let gpu = batch.upload(&device).unwrap();
    let values = storage(
        &device,
        "two tiles",
        &[
            [0f32, 0., 0., 1.],
            [1., 0., 0., 1.],
            [0., 1., 0., 1.],
            [1., 1., 0., 1.],
            [0., 0., 2., 1.],
            [1., 0., 2., 1.],
            [0., 1., 2., 1.],
        ],
    );
    let p = gpu.positions(&values).unwrap();
    let plan = |limit| Preparation::new(limit).with_refit().with_features();
    let initial = gpu.prepare_surface(&p, plan(1)).unwrap();
    let jobs = storage(
        &device,
        "queries",
        &[
            PointJob::new(0, 1, [0.75, 0.75, 1.]).words(),
            PointJob::new(1, 1, [0.25, 0.25, 1.]).words(),
        ],
    );
    let first = initial.nearest(&jobs, 2).unwrap();
    let mut e = device.create_command_encoder(&Default::default());
    p.mark_written(&mut e);
    initial.encode(&mut e);
    first.encode(&mut e);
    let before = finish(&device, &queue, e, &[first.reports()]);
    let hits = |w: &[u32]| decode(w, QueryHit::BYTES, QueryHit::from_bytes);
    let old = hits(&before);
    assert_eq!((old[0].status, old[1].status), (S::Limit, S::Hit));
    assert_eq!(old[1].point, [0.25, 0.25, 2.]);

    let capacities = [
        Counts {
            vertices: 6,
            edges: 9,
            faces: 4,
        },
        Counts {
            vertices: 3,
            edges: 3,
            faces: 1,
        },
    ];
    let dest = storage(&device, "grown positions", &[[f32::NAN; 4]; 9]);
    let growth = gpu
        .prepare_growth(
            &capacities,
            &[AttributeCopy {
                kind: ElementKind::Vertex,
                row_bytes: 16,
                source: &values,
                destination: &dest,
            }],
        )
        .unwrap();
    let mut e = device.create_command_encoder(&Default::default());
    let grown = growth.encode(&mut e);
    let p2 = grown.positions(&dest).unwrap();
    let fresh = grown.prepare_surface(&p2, plan(2)).unwrap();
    let retry = fresh.nearest(&jobs, 2).unwrap();
    let module = device.create_shader_module(mopmesh::wgpu::ShaderModuleDescriptor {
        label: Some("grown pick"),
        source: mopmesh::wgpu::ShaderSource::Wgsl(app::shader("workgroup_prepared").into()),
    });
    let kernel = app::Kernel::new(&device, &module, "pick", None);
    let out = storage(&device, "picks", &[[0u32; 12]; 2]);
    let consumer = kernel.bind(&[
        (0, fresh.descriptors()),
        (1, fresh.triangles()),
        (2, fresh.nodes()),
        (3, fresh.features().unwrap()),
        (4, &jobs),
        (5, &out),
    ]);
    p2.mark_written(&mut e);
    fresh.encode(&mut e);
    retry.encode(&mut e);
    consumer.encode(&mut e, 1);
    first.encode(&mut e);
    let w = finish(
        &device,
        &queue,
        e,
        &[first.reports(), retry.reports(), &out, fresh.descriptors()],
    );
    assert_eq!(&w[..24], before);
    let got = hits(&w[24..48]);
    assert_eq!(
        (got[0].status, got[0].face, got[0].point),
        (S::Hit, 1, [0.75, 0.75, 0.])
    );
    assert_eq!(&w[36..48], &before[12..]);
    for (i, corners) in [faces[1], faces[0]].into_iter().enumerate() {
        let row = &w[48 + 12 * i..];
        assert_eq!(row[7], 1); // WESL HIT
        assert_eq!(row[4..7], corners);
    }
    let reports = decode(&w[72..], PreparedReport::BYTES, PreparedReport::from_bytes);
    assert_eq!(reports[1].capture.unwrap().face_base, 4);
    assert!(!reports.iter().any(|r| r.refitted));
}

#[test]
fn reject_inconsistent_refit_indicators() {
    let mut row = [1, 0, 1, 1, 1, 1, 0, 3, 11, 2, 0, 0, 1, 2, 13, 1u32];
    let read = |words: &[u32; 16]| PreparedReport::from_bytes(bytemuck::cast_slice(words));
    assert!(read(&row).unwrap().refitted);
    row[13] = 1;
    assert!(read(&row).is_none());
    row[13] = 2;
    row[14] = 9;
    row[12] = 0;
    assert!(read(&row).is_none());
    row[14] = 13;
    row[0] = 2;
    row[4] = 0;
    row[15] = 2;
    assert!(read(&row).is_none());
}

// Move a sparse tree, changing which face is missing across lane tiles.
// Check neighboring meshes (a singleton and an empty slot) independently.
#[test]
#[ignore = "requires a GPU adapter"]
fn refit_matches_fresh_index_and_checks_live_source() {
    let (device, queue) = app::device();
    let module = device.create_shader_module(mopmesh::wgpu::ShaderModuleDescriptor {
        label: Some("live source"),
        source: mopmesh::wgpu::ShaderSource::Wgsl(app::shader("workgroup_prepared").into()),
    });
    let kernel = app::Kernel::new(&device, &module, "check_current", None);
    const N: u32 = 137;
    let faces = (0..N)
        .map(|i| [i * 3, i * 3 + 1, i * 3 + 2])
        .collect::<Vec<_>>();
    let batch = Batch::build(&[
        MeshInput::new(N * 3, &faces),
        MeshInput::new(3, &faces[..1]),
        MeshInput::new(0, &[]),
    ])
    .unwrap();
    let gpu = batch.upload(&device).unwrap();
    let mut xyz = vec![[0f32; 4]; (N as usize + 1) * 3];
    let values = storage(&device, "moving positions", &xyz);
    let pos = gpu.positions(&values).unwrap();
    let base = Preparation::new(N).with_features();
    let auto = gpu.prepare_surface(&pos, base.with_refit()).unwrap();
    let always = gpu.prepare_surface(&pos, base.with_index()).unwrap();
    let current = storage(&device, "which captures are current", &[0u32; 3]);
    let inspect = kernel.bind(&[
        (0, auto.descriptors()),
        (1, auto.triangles()),
        (2, auto.nodes()),
        (7, gpu.mesh()),
        (8, pos.reports()),
        (9, &current),
    ]);
    let mut mesh = batch.layout().meshes()[0];
    let mut prior = None::<PreparedReport>;
    for (i, (skip, reuse)) in [
        (2, false),
        (2, true),
        (131, false),
        (131, true),
        (131, false),
        (131, false),
        (131, false),
        (131, true),
        (N, false),
        (N, true),
    ]
    .into_iter()
    .enumerate()
    {
        if i == 4 {
            mesh.revision += 1;
            queue.write_buffer(
                gpu.mesh(),
                ((HEADER_WORDS + 12) * 4) as u64,
                &mesh.revision.to_le_bytes(),
            );
        }
        for (j, t) in xyz.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let x = (j as f32 * 2. - i as f32) * 2.;
            let h = if (j as u32) < N && j as u32 == skip {
                0.
            } else {
                1.
            };
            t.copy_from_slice(&[
                [x, 0., 0., 1.],
                [x + 1., 0., 0., 1.],
                [x, h, i as f32 * h, 1.],
            ]);
        }
        if i == 5 {
            xyz[0][0] = f32::NAN;
        }
        queue.write_buffer(&values, 0, bytemuck::cast_slice(&xyz));
        let mut encoder = device.create_command_encoder(&Default::default());
        pos.mark_written(&mut encoder);
        inspect.encode(&mut encoder, 1u32);
        let before = finish(&device, &queue, encoder, &[&current, pos.reports()]);
        assert_eq!(&before[..3], &[0; 3]);
        let positions = VertexReport::from_words(&before[3..9]).unwrap();
        if let Some(old) = prior {
            assert!(!old.matches(&mesh, positions));
        }
        let mut encoder = device.create_command_encoder(&Default::default());
        auto.encode(&mut encoder);
        always.encode(&mut encoder);
        inspect.encode(&mut encoder, 1u32);
        let out = finish(
            &device,
            &queue,
            encoder,
            &[
                &current,
                auto.descriptors(),
                always.descriptors(),
                auto.nodes(),
                always.nodes(),
            ],
        );
        assert_eq!(&out[..3], &[u32::from(i != 5), 1, 1]);
        let slots = decode(
            &out[3..99],
            PreparedReport::BYTES,
            PreparedReport::from_bytes,
        );
        for m in 0..3 {
            assert_eq!(slots[m].epoch, i as u32 + 1);
            assert_eq!(
                slots[m].refitted,
                [reuse, i != 0, false][m],
                "step {i} mesh {m}"
            );
            assert_eq!(
                PreparedReport {
                    refitted: false,
                    ..slots[m]
                },
                slots[m + 3]
            );
        }
        let (refit, fresh) = out[99..].split_at((out.len() - 99) / 2);
        assert_eq!(refit, fresh, "step {i}");
        assert_eq!(slots[0].status, if i == 5 { S::BadInput } else { S::Hit });
        assert_eq!(slots[0].matches(&mesh, positions), i != 5);
        assert!(!slots[0].matches(&batch.layout().meshes()[1], positions));
        prior = Some(slots[0]);
    }
}
