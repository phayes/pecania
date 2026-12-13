use super::{app, decode, finish, storage};
use mopmesh::workgroup::{
    Batch, BoxJob, BoxReport, Counts, MeshInput, QueryStatus as S, RayHit, RayJob,
    gpu::{Preparation, SetupError},
};

#[test]
fn decode_rejections_and_refuse_inconsistent_records() {
    let decode_box = |words: [u32; 4]| BoxReport::from_bytes(bytemuck::cast_slice(&words));
    assert!(decode_box([8, 1, 0, 3]).is_none());
    assert_eq!(decode_box([8, 1, 7, 3]).unwrap().status, S::Capacity);
    assert!(decode_box([1, 0, 1, 1]).is_none());
    let mut row = [0u32; 12];
    row[3] = u32::MAX;
    row[6] = 6;
    assert_eq!(
        RayHit::from_bytes(bytemuck::cast_slice(&row))
            .unwrap()
            .status,
        S::Stale
    );
    row[6] = 1;
    assert!(RayHit::from_bytes(bytemuck::cast_slice(&row)).is_none());
}

#[test]
#[ignore = "requires a GPU adapter"]
fn pick_both_sides_endpoints_ties_and_tiny_faces() {
    let (device, queue) = app::device();
    let faces = [[0, 1, 2], [2, 1, 3], [4, 5, 6], [6, 5, 7]];
    let single = MeshInput::new(3, &faces[..1]).with_spare(Counts {
        faces: 2,
        ..Default::default()
    });
    let gpu = Batch::build(&[
        single,
        MeshInput::new(8, &faces),
        MeshInput::new(0, &[]),
        MeshInput::new(3, &faces[..1]),
        MeshInput::new(3, &faces[..1]),
        MeshInput::new(6, &[[0, 1, 2], [3, 4, 5]]),
    ])
    .unwrap()
    .upload(&device)
    .unwrap();
    let size = 2f32.powi(-30);
    let mut xyz = vec![[0f32; 4], [size, 0., 0., 0.], [0., size, 0., 0.]];
    for z in [0., 2.] {
        xyz.extend([
            [0., 0., z, 1.],
            [2., 0., z, 1.],
            [0., 2., z, 1.],
            [2., 2., z, 1.],
        ]);
    }
    let x = 2f32.powi(23);
    xyz.extend([
        [-size, -size, 0., 0.],
        [2. * size, -size, 0., 0.],
        [-size, 2. * size, 0., 0.],
        [0.; 4],
        [1.5, 0., 0., 0.],
        [0., 1.5, 0., 0.],
        [x, 0., 0., 0.],
        [x + 1., 0., 0., 0.],
        [x + 1., 1., 0., 0.],
        [0.; 4],
        [0.; 4],
        [0.; 4],
    ]);
    let p = gpu.positions(&storage(&device, "layers", &xyz)).unwrap();
    let prep = gpu
        .prepare_surface(&p, Preparation::new(4).with_index())
        .unwrap();
    let ray = RayJob::new(1, 1, [1., 1., 4.], [0., 0., -2.]);
    let jobs = [
        ray,
        RayJob {
            t_min: 1.,
            t_max: 1.,
            ..ray
        },
        RayJob {
            t_max: 1f32.next_down(),
            ..ray
        },
        RayJob {
            t_min: 1f32.next_up(),
            ..ray
        },
        RayJob::new(1, 1, [1.5, 1.75, -1.], [0., 0., 1.]),
        RayJob::new(1, 1, [4., 4., 4.], [-2.; 3]),
        RayJob::new(1, 1, [0., 0., 2.], [0., 0., 1.]),
        // Exactly coplanar axis-aligned case, zero projected area.
        RayJob::new(1, 1, [0., 0., 2.], [1., 0., 0.]),
        RayJob::new(0, 1, [size * 0.25, size * 0.25, size], [0., 0., -size]),
        RayJob { epoch: 3, ..ray },
        RayJob { mesh: 2, ..ray },
        RayJob {
            direction: [0.; 3],
            ..ray
        },
        RayJob {
            direction: [0., 0., size * 0.5],
            ..ray
        },
        RayJob {
            t_min: 3.,
            t_max: 1.,
            ..ray
        },
        RayJob {
            t_max: f32::INFINITY,
            ..ray
        },
        RayJob { mesh: 6, ..ray },
        RayJob {
            origin: [2.25, 0.5, 2.],
            ..ray
        },
        RayJob {
            origin: [0.25, 0.25, -1.],
            t_min: -3.,
            t_max: 0.,
            ..ray
        },
        // All three corners round to the same offset from this origin.
        RayJob::new(3, 1, [1.; 3], [-1.; 3]),
        RayJob {
            t_max: 1f32.next_down(),
            ..RayJob::new(3, 1, [1.; 3], [-1.; 3])
        },
        RayJob {
            t_min: 7.,
            t_max: 7.,
            ..RayJob::new(4, 1, [0.25, 0.25, 7.], [0., 0., -1.])
        },
        RayJob::new(5, 1, [x, 0.25, 1.], [0.5, 0., -1.]),
        RayJob {
            origin: [f32::NAN; 3],
            ..ray
        },
        RayJob {
            origin: [2f32.powi(31); 3],
            ..ray
        },
    ];
    let work = storage(&device, "rays", &jobs.map(RayJob::words));
    let n = jobs.len() as u32;
    assert!(matches!(
        prep.raycast(&work, n + 1),
        Err(SetupError::TooShort { .. })
    ));
    let picks = prep.raycast(&work, n).unwrap();
    let scan = prep.raycast_scan(&work, n).unwrap();
    let module = device.create_shader_module(mopmesh::wgpu::ShaderModuleDescriptor {
        label: Some("bounds"),
        source: mopmesh::wgpu::ShaderSource::Wgsl(app::shader("workgroup_prepared").into()),
    });
    let kernel = app::Kernel::new(&device, &module, "bounds", None);
    let roots = storage(&device, "bounds", &[[0u32; 8]; 6]);
    let inspect = kernel.bind(&[
        (0, prep.descriptors()),
        (1, prep.triangles()),
        (2, prep.nodes()),
        (6, &roots),
    ]);
    let mut e = device.create_command_encoder(&Default::default());
    p.mark_written(&mut e);
    prep.encode(&mut e);
    inspect.encode(&mut e, 1u32);
    picks.encode(&mut e);
    scan.encode(&mut e);
    let data = finish(
        &device,
        &queue,
        e,
        &[&roots, picks.reports(), scan.reports()],
    );
    let (bounds, rays) = data.split_at(6 * 8);
    let xyz = |i: usize| [0, 1, 2].map(|j| f32::from_bits(bounds[i + j]));
    assert_eq!((xyz(0), xyz(4)), ([0.; 3], [size, size, 0.]));
    assert_eq!((xyz(8), xyz(12)), ([0.; 3], [2.; 3]));
    assert_eq!(bounds[19], 2);
    assert!(xyz(16)[0] > xyz(20)[0]);
    let rows = decode(rays, RayHit::BYTES, RayHit::from_bytes);
    let (hits, baseline) = rows.split_at(jobs.len());
    let expected = [
        S::Hit,
        S::Hit,
        S::Empty,
        S::Hit,
        S::Hit,
        S::Hit,
        S::Hit,
        S::Empty,
        S::Hit,
        S::Stale,
        S::Empty,
        S::BadInput,
        S::BadInput,
        S::BadInput,
        S::BadInput,
        S::Resource,
        S::Empty,
        S::Hit,
        S::Hit,
        S::Empty,
        S::Hit,
        S::Hit,
        S::BadInput,
        S::BadInput,
    ];
    for (i, (&hit, &reference)) in hits.iter().zip(baseline).enumerate() {
        assert_eq!(hit.status, expected[i], "ray {i}");
        assert_eq!(RayHit { visits: 0, ..hit }, reference, "ray {i}");
    }
    for (i, face, t, front) in [
        (0, 2, 1., true),
        (1, 2, 1., true),
        (3, 0, 2., true),
        (4, 1, 1., false),
        (5, 3, 1., true),
        (6, 2, 0., false),
        (8, 0, 1., true),
        (17, 2, -1.5, true),
        (18, 0, 1., true),
        (20, 0, 7., true),
        (21, 0, 1., true),
    ] {
        assert_eq!(
            (hits[i].face, hits[i].t, hits[i].front),
            (face, t, front),
            "ray {i}"
        );
    }
    assert_eq!(hits[0].barycentric, [0., 0.5, 0.5]);
    assert_eq!(hits[8].barycentric, [0.5, 0.25, 0.25]);
    assert_eq!(hits[21].barycentric, [0.5, 0.25, 0.25]);
    for w in hits[18].barycentric {
        assert!((w - 1. / 3.).abs() < 1e-6);
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn count_touching_boxes_then_retry_with_more_room() {
    let (device, queue) = app::device();
    let mut xyz = Vec::new();
    let mut faces = Vec::new();
    let mut bounds = Vec::new();
    for i in 0..103u32 {
        let x = (i % 13) as f32;
        let y = (i / 13) as f32;
        let h = if i % 17 == 0 { 0. } else { 1. };
        xyz.extend([[x, y, 0f32, 0.], [x + 1., y, 0., 0.], [x, y + h, 0., 0.]]);
        faces.push([3 * i, 3 * i + 1, 3 * i + 2]);
        bounds.push((x, y, h));
    }
    let gpu = Batch::build(&[
        MeshInput::new(xyz.len() as u32, &faces),
        MeshInput::new(0, &[]),
    ])
    .unwrap()
    .upload(&device)
    .unwrap();
    let p = gpu.positions(&storage(&device, "triangles", &xyz)).unwrap();
    let plan = Preparation::new(103);
    let indexed = gpu.prepare_surface(&p, plan.with_index()).unwrap();
    let plain = gpu.prepare_surface(&p, plan).unwrap();
    let mut jobs = Vec::new();
    for i in 0..132 {
        let x = (i % 14) as f32;
        let y = (i / 14) as f32;
        jobs.push(BoxJob {
            mesh: 0,
            epoch: 1,
            low: [x, y, 0.],
            high: [x, y, 1.],
        });
    }
    jobs.push(BoxJob {
        mesh: 0,
        epoch: 1,
        low: [0.; 3],
        high: [20.; 3],
    });
    let valid = jobs.len();
    let b = jobs[0];
    jobs.extend([
        BoxJob { low: [1.; 3], ..b },
        BoxJob {
            high: [f32::NAN; 3],
            ..b
        },
        BoxJob { epoch: 2, ..b },
        BoxJob { mesh: 2, ..b },
        BoxJob { mesh: 1, ..b },
    ]);
    let work = storage(
        &device,
        "boxes",
        &jobs.iter().copied().map(BoxJob::words).collect::<Vec<_>>(),
    );
    let count = jobs.len() as u32;
    assert!(matches!(
        indexed.overlaps(&work, count, u32::MAX),
        Err(SetupError::Limit { .. })
    ));
    for (i, (snapshot, capacity)) in [(&indexed, 0), (&indexed, 2), (&indexed, 103), (&plain, 103)]
        .into_iter()
        .enumerate()
    {
        let boxes = snapshot.overlaps(&work, count, capacity).unwrap();
        let mut e = device.create_command_encoder(&Default::default());
        if i == 0 {
            p.mark_written(&mut e);
            indexed.encode(&mut e);
            plain.encode(&mut e);
        }
        boxes.encode(&mut e);
        let words = finish(&device, &queue, e, &[boxes.reports(), boxes.faces()]);
        let (reports, ids) = words.split_at(jobs.len() * 4);
        for (j, r) in decode(reports, BoxReport::BYTES, BoxReport::from_bytes)
            .iter()
            .enumerate()
        {
            if j >= valid {
                let status = [S::BadInput, S::BadInput, S::Stale, S::Resource, S::Empty][j - valid];
                assert_eq!((r.status, r.count), (status, 0));
                assert_eq!(r.face_range(j, capacity), None);
                continue;
            }
            let b = jobs[j];
            let expected: Vec<_> = bounds
                .iter()
                .enumerate()
                .filter_map(|(f, &(x, y, h))| {
                    (h != 0.
                        && b.low[0] <= x + 1.
                        && b.high[0] >= x
                        && b.low[1] <= y + h
                        && b.high[1] >= y)
                        .then_some(f as u32)
                })
                .collect();
            assert_eq!(r.count as usize, expected.len(), "job {j}");
            if r.count > capacity {
                assert_eq!(r.status, S::Capacity);
                assert_eq!(r.face_range(j, capacity), None);
            } else if r.count == 0 {
                assert_eq!(r.status, S::Empty);
            } else {
                assert_eq!(r.status, S::Hit);
                assert!(r.face_range(j, r.count - 1).is_none());
                let mut got = ids[r.face_range(j, capacity).unwrap()].to_vec();
                got.sort_unstable();
                assert_eq!(got, expected);
            }
        }
    }
}
