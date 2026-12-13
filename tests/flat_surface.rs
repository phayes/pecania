//! Project a different working topology onto an immutable reference.
//! Check raw WESL reports, ownership of live rows, and same-submit consumers.
#[path = "../examples/support/workgroup.rs"]
#[allow(dead_code)]
mod app;
#[path = "support/closest.rs"]
mod closest;
#[path = "support/read_shader.rs"]
mod read_shader;
use app::{Kernel, finish, storage, take};
use mopmesh::workgroup::{Batch, Counts, INVALID, MeshInput, VertexReport};
use workgroup::config::WorkgroupConfig;

type Row = [f32; 4];
type Snapshot = [u32; 11];
type Report = [u32; 13];
const SENTINEL: Row = [91., 92., 93., 94.];
const FACES: [[u32; 3]; 2] = [[0, 1, 2], [2, 1, 3]];
const SQUARE: [Row; 4] = [
    [0., 0., 0., 1.],
    [2., 0., 0., 2.],
    [0., 2., 0., 3.],
    [2., 2., 0., 4.],
];

const HIT: u32 = 1;
const EMPTY: u32 = 2;
const BAD: u32 = 3;
const LIMIT: u32 = 4;
const RESOURCE: u32 = 5;
const PINNED: u32 = 6;

fn stamp<const N: usize>(report: [u32; N]) -> VertexReport {
    VertexReport::from_words(&report[N - 6..]).unwrap()
}

fn check_hit(row: [u32; 12], input: Row, output: Row, original: &[Row]) -> f32 {
    let p = [0, 1, 2].map(|i| f64::from(input[i]));
    let faces = FACES.map(|ids| {
        closest::Triangle::new(ids.map(|id| [0, 1, 2].map(|i| f64::from(original[id as usize][i]))))
    });
    let face = faces[row[7] as usize].unwrap();
    assert!(face.area2 > 0.);
    let hit = face.closest(p);
    let expected = face.at(hit.barycentric);
    assert_eq!(row[8], HIT);
    for candidate in faces.iter().flatten() {
        assert!(hit.squared <= candidate.closest(p).squared + 1e-6);
    }
    for i in 0..3 {
        assert_eq!(row[i], output[i].to_bits());
        assert!((expected[i] - f64::from(output[i])).abs() < 1e-6);
        assert!((hit.barycentric[i] - f64::from(f32::from_bits(row[i + 4]))).abs() < 1e-6);
    }
    let squared = f32::from_bits(row[3]);
    assert!((f64::from(squared) - hit.squared).abs() < 1e-5);
    squared
}

#[test]
#[ignore = "requires a GPU adapter"]
fn mesh_projection_is_all_or_nothing_and_uses_the_original_face_ranges() {
    let (device, queue) = app::device();
    let module = read_shader::read_shader(&device, "workgroup_projection");
    let kernel = |name, words| {
        Kernel::new(
            &device,
            &module,
            name,
            Some(WorkgroupConfig::linear(3).with_scratch_words(words)),
        )
    };
    let square = MeshInput::new(4, &FACES);
    let empty = MeshInput::new(0, &[]);
    let spare = Counts {
        vertices: 2,
        faces: 3,
        ..Default::default()
    };
    // 0 success, 1 over limit, 2 collinear, 3 pinned without faces,
    // 4 sliver, 5 one invalid free point, 6 empty, 7 exhausted,
    // 8 one valid face after a degenerate one, 9 unpublished original.
    let original = Batch::build(&[
        square.with_spare(spare),
        square,
        square,
        empty,
        square,
        square,
        empty,
        square,
        square,
        square,
    ])
    .unwrap();
    let working = Batch::build(&[
        MeshInput::new(73, &FACES).with_spare(spare),
        square,
        square,
        square,
        square,
        MeshInput::new(71, &FACES),
        empty,
        square,
        MeshInput::new(11, &FACES),
        square,
    ])
    .unwrap();
    let n = working.layout().meshes().len();
    let range = |m: usize| {
        let d = &working.layout().meshes()[m];
        let base = d.vertex_base as usize;
        base..base + d.vertex_count as usize
    };
    let base = |m: usize| original.layout().meshes()[m].vertex_base as usize;
    let original_rows = original.layout().sizes().rows;
    let len = working.layout().sizes().rows.vertices as usize;
    let mut xyz = vec![SENTINEL; original_rows.vertices as usize];
    for m in [0, 1, 2, 4, 5, 7, 8, 9] {
        xyz[base(m)..base(m) + 4].copy_from_slice(&SQUARE);
    }
    for v in 0..4 {
        xyz[base(2) + v] = [v as f32, 0., 0., 0.];
    }
    xyz[base(4) + 2] = [0., 0.00001, 0., 0.];
    xyz[base(8)] = SQUARE[1];
    let points: Vec<Row> = (0..len)
        .map(|i| {
            [
                (i % 9) as f32 * 0.375 - 0.5,
                (i % 13) as f32 * 0.25,
                (i % 7) as f32 - 2.,
                i as f32 + 0.25,
            ]
        })
        .collect();
    let mut input = points.clone();
    input[range(5).end - 1][2] = f32::INFINITY;
    let mut pins = vec![0u32; len];
    pins[range(3)].fill(7);
    for i in [0, 12, 67] {
        pins[i] = 1;
    }
    let reference = original.upload(&device).unwrap();
    let target = working.upload(&device).unwrap();
    let src = reference
        .positions(&storage(&device, "original", &xyz))
        .unwrap();
    let a = target
        .positions(&storage(&device, "candidates", &input))
        .unwrap();
    let b = target
        .positions(&storage(&device, "projected", &vec![SENTINEL; len]))
        .unwrap();
    let normals = target.vertex_normals(&b).unwrap();
    let flags = storage(&device, "pins", &pins);
    let mut limits = [2u32; 10];
    limits[1] = 1;
    let budget = storage(&device, "limits", &limits);
    let triangles = storage(
        &device,
        "triangles",
        &vec![[0u32; 16]; original_rows.faces as usize],
    );
    let snapshots = storage(&device, "snapshots", &vec![Snapshot::default(); n]);
    let hits = storage(&device, "hits", &vec![[0u32; 12]; len]);
    let state = storage(&device, "progress", &vec![Report::default(); n]);
    let capture_kernel = kernel("capture", 3);
    let record = |out| {
        capture_kernel.bind(&[
            (0, reference.mesh()),
            (1, src.values()),
            (2, src.reports()),
            (3, &budget),
            (4, &triangles),
            (5, out),
        ])
    };
    let capture = record(&snapshots);
    let stage = |words| {
        kernel("project", words).bind(&[
            (0, target.mesh()),
            (1, a.values()),
            (2, a.reports()),
            (6, &triangles),
            (7, &snapshots),
            (8, &flags),
            (9, &hits),
            (10, &state),
        ])
    };
    let project = stage(3);
    let publish_kernel = kernel("publish", 3);
    let write = |buffer: &mopmesh::wgpu::Buffer| {
        publish_kernel.bind(&[
            (0, target.mesh()),
            (1, a.values()),
            (2, a.reports()),
            (10, &state),
            (11, buffer),
            (12, b.values()),
            (13, b.reports()),
        ])
    };
    let publish = write(&hits);
    let check = kernel("check_result", 3);
    let ready = |flags| {
        check.bind(&[
            (0, target.mesh()),
            (7, &snapshots),
            (10, &state),
            (13, b.reports()),
            (14, flags),
        ])
    };
    let pending = storage(&device, "pending", &vec![7u32; n]);
    let after = storage(&device, "after", &vec![7u32; n]);
    let groups = n as u32;
    let mut enc = device.create_command_encoder(&Default::default());
    reference
        .publish_positions(&src, 0..groups - 1)
        .unwrap()
        .encode(&mut enc);
    capture.encode(&mut enc, groups);
    // Erase all original position data and advance its generation. The
    // surface must remain available without either of those live bindings.
    enc.clear_buffer(src.values(), 0, None);
    src.mark_written(&mut enc);
    a.mark_written(&mut enc);
    queue.write_buffer(
        b.reports(),
        7 * 24,
        bytemuck::cast_slice(&[1u32, 0, 4, 9, u32::MAX, 0]),
    );
    project.encode(&mut enc, groups);
    ready(&pending).encode(&mut enc, groups);
    publish.encode(&mut enc, groups);
    ready(&after).encode(&mut enc, groups);
    normals.encode(&mut enc);
    let raw = finish(
        &device,
        &queue,
        enc,
        &[
            &snapshots,
            &state,
            b.reports(),
            b.values(),
            &hits,
            normals.reports(),
            &triangles,
            &pending,
            &after,
        ],
    );
    let mut words = raw.as_slice();
    let captured = take::<Snapshot>(&mut words, n);
    let progress = take::<Report>(&mut words, n);
    let out = take::<[u32; 6]>(&mut words, n);
    let values = take::<Row>(&mut words, len);
    let results = take::<[u32; 12]>(&mut words, len);
    let ns = take::<[u32; 6]>(&mut words, n);
    let surface = take::<[u32; 16]>(&mut words, original_rows.faces as usize);
    assert_eq!(take::<u32>(&mut words, n), vec![0; n]);
    let allowed = take::<u32>(&mut words, n);
    for m in 0..n {
        let d = &original.layout().meshes()[m];
        let r = captured[m];
        let status = [
            HIT, LIMIT, EMPTY, EMPTY, BAD, HIT, EMPTY, HIT, HIT, RESOURCE,
        ][m];
        assert_eq!(
            &r[..4],
            &[status, d.face_base, d.face_count, limits[m]],
            "capture {m}"
        );
        if status == HIT || status == EMPTY {
            assert_eq!(
                r[4],
                if m == 8 {
                    1
                } else if status == EMPTY {
                    0
                } else {
                    2
                }
            );
            assert!(matches!(stamp(r),VertexReport::Positions(s) if s.generation == 1));
        } else if status == BAD {
            assert_eq!(stamp(r), VertexReport::Incomplete { failed: 1 });
        } else {
            assert_eq!(
                stamp(r),
                if m == 9 {
                    VertexReport::Stale
                } else {
                    VertexReport::Refused
                }
            );
            for f in d.face_base..d.face_base + d.face_count {
                assert_eq!(surface[f as usize], [0; 16]);
            }
        }
        let p = progress[m];
        let reason = [
            HIT, LIMIT, EMPTY, HIT, BAD, BAD, HIT, RESOURCE, HIT, RESOURCE,
        ][m];
        assert_eq!(&p[..3], &[reason, d.face_count, limits[m]], "project {m}");
        assert_eq!(&p[7..], out[m]);
        assert_eq!(allowed[m], u32::from(reason == HIT));
        let snapshot = mopmesh::workgroup::SurfaceReport::from_words(&r).unwrap();
        let projection = mopmesh::workgroup::ProjectionReport::from_words(&p).unwrap();
        assert_eq!(projection.matches(snapshot, stamp(p)), allowed[m] != 0);
        let normal = VertexReport::from_words(&ns[m]).unwrap();
        if reason != HIT {
            assert_eq!(normal, VertexReport::Stale);
            let problem = match m {
                2 => VertexReport::Incomplete { failed: 4 },
                5 => VertexReport::Incomplete { failed: 1 },
                7 => VertexReport::Exhausted,
                _ => VertexReport::Refused,
            };
            assert_eq!(stamp(p), problem);
            assert_eq!(&p[3..5], &[0, 0]);
            assert!(values[range(m)].iter().all(|v| *v == SENTINEL));
            continue;
        }
        assert!(stamp(p).normals_match(normal));
        assert_eq!(&p[5..7], &r[8..10]);
        let mut count = 0;
        let mut worst = 0f32;
        for i in range(m) {
            assert_eq!(values[i][3], input[i][3]);
            if pins[i] != 0 {
                assert_eq!(values[i], input[i]);
                assert_eq!(results[i][7], INVALID);
                assert_eq!(results[i][8], PINNED);
            } else {
                worst = worst.max(check_hit(results[i], input[i], values[i], &xyz[base(m)..]));
                count += 1;
            }
        }
        assert_eq!(&p[3..5], &[count, worst.to_bits()]);
    }
    assert_eq!(&values[73..75], &[SENTINEL; 2]);

    // A failed replay must revoke an older successful report, leaving
    // the destination bytes and its generation untouched. No partial
    // writes even when only the very last vertex failed.
    let replay = |mode: &str| {
        let mut enc = device.create_command_encoder(&Default::default());
        if mode == "scratch" {
            stage(2).encode(&mut enc, 1u32);
        } else if mode != "repeated finish" {
            project.encode(&mut enc, 1u32);
        }
        if mode == "changed source" {
            a.mark_written(&mut enc);
        }
        if mode == "changed topology" {
            let revision = storage(&device, "revision", &[7u32]);
            let offset = 4 * (mopmesh::workgroup::HEADER_WORDS + 12) as u64;
            enc.copy_buffer_to_buffer(&revision, 0, target.mesh(), offset, 4);
        }
        if mode == "short binding" {
            let short = storage(&device, "one hit short", &[[0u32; 12]; 72]);
            write(&short).encode(&mut enc, 1u32);
        } else {
            publish.encode(&mut enc, 1u32);
        }
        let raw = finish(&device, &queue, enc, &[b.reports(), b.values(), &state]);
        let mut words = raw.as_slice();
        let r = take::<[u32; 6]>(&mut words, n)[0];
        let rows = take::<Row>(&mut words, len);
        let result = take::<Report>(&mut words, n)[0];
        assert_eq!(&result[7..], r);
        assert_eq!(r[3], out[0][3]);
        if mode == "retry" {
            assert_eq!(result[0], HIT);
            assert_eq!(r[4], 2);
            assert_eq!(rows[1][..3], [1., 1., 0.]);
        } else {
            assert_eq!(r[4], 1);
            assert_eq!(rows, values);
        }
        stamp(result)
    };
    assert_eq!(replay("repeated finish"), VertexReport::Refused);
    let overwrite = |i: u64, row: Row| {
        queue.write_buffer(a.values(), i * 16, bytemuck::cast_slice(&row));
        let mut enc = device.create_command_encoder(&Default::default());
        a.mark_written(&mut enc);
        queue.submit([enc.finish()]).unwrap();
    };
    overwrite(1, [1., 1., 4., 5.]);
    overwrite(72, [0., 0., f32::NAN, 42.]);
    assert_eq!(
        replay("invalid query"),
        VertexReport::Incomplete { failed: 1 }
    );
    overwrite(72, points[72]);
    overwrite(0, [0., f32::INFINITY, 0., 1.]);
    assert_eq!(
        replay("invalid pin"),
        VertexReport::Incomplete { failed: 1 }
    );
    overwrite(0, points[0]);
    assert_eq!(replay("changed source"), VertexReport::Stale);
    assert_eq!(replay("scratch"), VertexReport::InsufficientScratch);
    assert_eq!(replay("short binding"), VertexReport::Refused);
    assert_eq!(replay("changed topology"), VertexReport::Stale);
    overwrite(0, points[0]);
    assert!(matches!(replay("retry"), VertexReport::Positions(_)));
    let mut enc = device.create_command_encoder(&Default::default());
    target.publish_positions(&b, 0..1).unwrap().encode(&mut enc);
    ready(&after).encode(&mut enc, groups);
    let mut expected = allowed;
    expected[0] = 0;
    assert_eq!(finish(&device, &queue, enc, &[&after]), expected);

    // Re-capture cleared rows with only the first report slot bound.
    // No other triangle range should be touched.
    let short = storage(&device, "one report", &[Snapshot::default()]);
    let mut enc = device.create_command_encoder(&Default::default());
    record(&short).encode(&mut enc, groups);
    let raw = finish(&device, &queue, enc, &[&short, &triangles]);
    let mut words = raw.as_slice();
    assert_eq!(take::<Snapshot>(&mut words, 1)[0][0], EMPTY);
    let new = take::<[u32; 16]>(&mut words, surface.len());
    assert_ne!(&new[..2], &surface[..2]);
    assert_eq!(&new[2..], &surface[2..]);

    // Capture the same triangles under a new original stamp. Even the
    // previously successful slots on unchanged output are now stale.
    queue.write_buffer(src.values(), 0, bytemuck::cast_slice(&xyz));
    let mut enc = device.create_command_encoder(&Default::default());
    src.mark_written(&mut enc);
    capture.encode(&mut enc, groups);
    ready(&after).encode(&mut enc, groups);
    assert_eq!(finish(&device, &queue, enc, &[&after]), vec![0; n]);

    // The destination has no slot for mesh 2. Preserve the empty-surface
    // reason even though publication cannot store its failed-row count.
    let slots = storage(&device, "uninitialized slot", &[[0u32; 6]]);
    let unused = storage(&device, "unpublishable", &vec![SENTINEL; len]);
    let short = publish_kernel.bind(&[
        (0, target.mesh()),
        (1, a.values()),
        (2, a.reports()),
        (10, &state),
        (11, &hits),
        (12, &unused),
        (13, &slots),
    ]);
    let mut enc = device.create_command_encoder(&Default::default());
    project.encode(&mut enc, groups);
    short.encode(&mut enc, groups);
    let raw = finish(&device, &queue, enc, &[&state, &unused]);
    let mut words = raw.as_slice();
    let progress = take::<Report>(&mut words, n);
    for (m, row) in progress.iter().enumerate() {
        let r = mopmesh::workgroup::ProjectionReport::from_words(row).unwrap();
        assert_eq!(r.positions, VertexReport::Refused);
        if m == 2 {
            assert_eq!(r.status, mopmesh::workgroup::ProjectionStatus::Empty);
        }
    }
    assert_eq!(take::<Row>(&mut words, len), vec![SENTINEL; len]);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn rust_reference_survives_layout_changes_and_refuses_missing_or_stale_capture() {
    use mopmesh::workgroup::{
        ProjectedVertex, ProjectionReport, ProjectionStatus as Status, SurfaceReport,
        gpu::{Projection, Runtime, SetupError},
    };
    let (device, queue) = app::device();
    let rt = Runtime::new(&device);
    let square = MeshInput::new(4, &FACES);
    let simple = MeshInput::new(3, &FACES[..1]);
    let original = rt
        .upload(&Batch::build(&[square, simple, simple]).unwrap())
        .unwrap();
    let more = square.with_spare(Counts {
        vertices: 3,
        edges: 4,
        faces: 2,
    });
    let target = rt
        .upload(&Batch::build(&[more, more, square]).unwrap())
        .unwrap();
    let mut xyz = SQUARE.to_vec();
    xyz.extend_from_slice(&SQUARE[..3]);
    xyz.extend_from_slice(&SQUARE[..3]);
    let original_points = original.positions(&storage(&device, "old", &xyz)).unwrap();
    let surface = original.capture_surface(&original_points, 1).unwrap();
    let len = target.layout().sizes().rows.vertices as usize;
    let input: Vec<Row> = (0..len).map(|i| [0.125, 0.5, 2., i as f32]).collect();
    let work = target.positions(&storage(&device, "work", &input)).unwrap();
    let output = target
        .positions(&storage(&device, "destination", &vec![SENTINEL; len]))
        .unwrap();
    let mut pins = vec![0u32; len];
    pins[7] = 1;
    let flags = storage(&device, "pins", &pins);
    let plan = Projection::onto(&surface).lock(&flags);
    let pass = target.project(&work, &output, plan).unwrap();
    assert_eq!(pass.values(), output.values());
    assert_eq!(
        pass.hits().size(),
        len as u64 * ProjectedVertex::BYTES as u64
    );
    assert_eq!(surface.triangles().size(), 4 * 64);
    let normals = target.vertex_normals(&output).unwrap();
    let mut read_snapshot = surface.prepare_readback().unwrap();
    let mut read_projection = pass.prepare_readback().unwrap();
    let mut read_positions = output.prepare_readback().unwrap();
    let mut read_normals = normals.prepare_readback().unwrap();

    // A never-encoded capture must not be mistaken for a valid empty
    // source. The next run captures once. Reuse after clearing the source.
    let mut first_capture = None;
    let mut previous = None;
    for run in 0..4 {
        let mut encoder = device.create_command_encoder(&Default::default());
        if run == 0 {
            work.mark_written(&mut encoder);
        } else if run == 1 {
            original_points.mark_written(&mut encoder);
            surface.encode(&mut encoder);
        } else if run == 2 {
            encoder.clear_buffer(original_points.values(), 0, None);
            original_points.mark_written(&mut encoder);
        } else {
            // Explicitly replace the reference with zero-area triangles.
            surface.encode(&mut encoder);
        }
        pass.encode(&mut encoder);
        normals.encode(&mut encoder);
        read_snapshot.encode(&mut encoder).unwrap();
        read_projection.encode(&mut encoder).unwrap();
        read_positions.encode(&mut encoder).unwrap();
        read_normals.encode(&mut encoder).unwrap();
        let data = finish(&device, &queue, encoder, &[pass.values(), pass.hits()]);
        let mut words = data.as_slice();
        let values = take::<Row>(&mut words, len);
        let hits = take::<[u32; 12]>(&mut words, len);
        let p: Vec<ProjectionReport> = pollster::block_on(read_projection.readback()).unwrap();
        let out = pollster::block_on(read_positions.readback()).unwrap();
        let ns = pollster::block_on(read_normals.readback()).unwrap();
        assert_eq!(p.len(), 3);
        assert_eq!(p.iter().map(|r| r.positions).collect::<Vec<_>>(), out);
        if run == 0 {
            assert!(matches!(
                pollster::block_on(read_snapshot.readback()),
                Err(mopmesh::workgroup::gpu::ReadbackError::InvalidReport { mesh: 0 })
            ));
            assert!(p.iter().all(|r| r.status == Status::Resource));
            assert_eq!(values, vec![SENTINEL; len]);
            continue;
        }
        let s: Vec<SurfaceReport> = pollster::block_on(read_snapshot.readback()).unwrap();
        assert_eq!(s[0].status, Status::Limit);
        assert_eq!((p[0].status, p[0].limit, p[0].faces), (Status::Limit, 1, 2));
        assert_eq!(ns[0], VertexReport::Stale);
        assert_eq!(values[..7], [SENTINEL; 7]);
        if run == 3 {
            let old: ProjectionReport = previous.unwrap();
            assert!(!old.matches(s[1], old.positions));
            for m in [1, 2] {
                assert_eq!(s[m].status, Status::Empty);
                assert_eq!(p[m].status, Status::Empty);
                assert_eq!(
                    out[m],
                    VertexReport::Incomplete {
                        failed: if m == 1 { 3 } else { 4 }
                    }
                );
                assert_eq!(ns[m], VertexReport::Stale);
            }
            assert_eq!(values[8], [0.125, 0.5, 0., 8.]);
            continue;
        }
        assert_eq!(&s, first_capture.get_or_insert_with(|| s.clone()));
        for (m, start) in [(1, 7usize), (2, 14)] {
            assert!(p[m].matches(s[m], out[m]));
            assert!(out[m].normals_match(ns[m]));
            assert!(matches!(out[m],VertexReport::Positions(stamp) if stamp.generation==run));
            assert_eq!(p[m].projected, if m == 1 { 3 } else { 4 });
            assert_eq!(p[m].max_distance_squared, 4.);
            for i in start..start + 4 {
                let point = [0.125, 0.5, 0.];
                let h = ProjectedVertex::from_bytes(bytemuck::cast_slice(&hits[i])).unwrap();
                if i == 7 {
                    assert_eq!(values[i], input[i]);
                    assert_eq!(
                        h,
                        ProjectedVertex::Pinned {
                            point: [0.125, 0.5, 2.]
                        }
                    );
                } else {
                    assert_eq!(values[i], [point[0], point[1], point[2], i as f32]);
                    assert_eq!(
                        h,
                        ProjectedVertex::Hit {
                            point,
                            distance_squared: 4.,
                            face: 0,
                            barycentric: [0.6875, 0.0625, 0.25]
                        }
                    );
                }
            }
        }
        assert_eq!(values[11..14], [SENTINEL; 3]);
        if let Some(old) = previous {
            assert!(!old.matches(s[1], out[1]));
        }
        previous = Some(p[1]);
    }

    assert_eq!(
        target.project(&work, &work, plan).unwrap_err(),
        SetupError::AliasedBuffers
    );
    assert_eq!(
        target.capture_surface(&original_points, 1).unwrap_err(),
        SetupError::WrongBatch
    );
    assert_eq!(
        target.project(&work, &original_points, plan).unwrap_err(),
        SetupError::WrongBatch
    );
    for buffer in [
        target.mesh(),
        work.values(),
        work.reports(),
        output.values(),
        output.reports(),
        surface.triangles(),
        surface.reports(),
    ] {
        assert_eq!(
            target
                .project(&work, &output, plan.lock(buffer))
                .unwrap_err(),
            SetupError::AliasedBuffers
        );
    }
    let short = storage(&device, "short", &[0u32; 17]);
    assert!(matches!(
        target.project(&work, &output, plan.lock(&short)),
        Err(SetupError::TooShort { .. })
    ));
    let empty = rt.upload(&Batch::build(&[]).unwrap()).unwrap();
    let dummy = || {
        empty
            .positions(&storage(&device, "empty", &[SENTINEL]))
            .unwrap()
    };
    let (a, b) = (dummy(), dummy());
    assert_eq!(
        empty.project(&a, &b, plan).unwrap_err(),
        SetupError::SurfaceCount {
            expected: 0,
            supplied: 3
        }
    );
    let target = empty.capture_surface(&a, 0).unwrap();
    let project = empty.project(&a, &b, Projection::onto(&target)).unwrap();
    let mut enc = device.create_command_encoder(&Default::default());
    target.encode(&mut enc);
    project.encode(&mut enc);
    let mut read = project.prepare_readback().unwrap();
    read.encode(&mut enc).unwrap();
    assert_eq!(
        finish(&device, &queue, enc, &[b.values()]),
        SENTINEL.map(f32::to_bits)
    );
    assert!(pollster::block_on(read.readback()).unwrap().is_empty());
}

// Exercise the README pipeline. The four boundary points stay fixed,
// so the center's area-weighted normal is vertical after every step.
#[test]
#[ignore = "requires a GPU adapter"]
fn alternating_tangential_steps_keep_the_initial_surface() {
    use mopmesh::workgroup::gpu::{Projection, Smoothing};
    let (device, queue) = app::device();
    let fan = [[0, 1, 4], [1, 3, 4], [3, 2, 4], [2, 0, 4]];
    let gpu = Batch::build(&[MeshInput::new(5, &fan)])
        .unwrap()
        .upload(&device)
        .unwrap();
    let mut points = SQUARE.to_vec();
    points.push([0.5, 0.75, 0.75, 7.]);
    let locks = storage(&device, "pins", &[1u32, 1, 1, 1, 0]);
    let current = gpu
        .positions(&storage(&device, "current", &points))
        .unwrap();
    let trial = gpu
        .positions(&storage(&device, "trial", &[SENTINEL; 5]))
        .unwrap();
    let original = gpu.capture_surface(&current, 4096).unwrap();
    let slide = gpu
        .smooth(&current, &trial, Smoothing::tangential(0.5).lock(&locks))
        .unwrap();
    let project = gpu
        .project(&trial, &current, Projection::onto(&original).lock(&locks))
        .unwrap();
    let normals = gpu.vertex_normals(&current).unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    current.mark_written(&mut encoder);
    original.encode(&mut encoder);
    for _ in 0..3 {
        slide.encode(&mut encoder);
        project.encode(&mut encoder);
    }
    normals.encode(&mut encoder);
    let data = finish(
        &device,
        &queue,
        encoder,
        &[current.values(), current.reports(), normals.reports()],
    );
    let mut words = data.as_slice();
    let values = take::<Row>(&mut words, 5);
    let positions = VertexReport::from_words(&words[..6]).unwrap();
    assert!(matches!(positions,VertexReport::Positions(s) if s.generation==4));
    assert!(positions.normals_match(VertexReport::from_words(&words[6..]).unwrap()));
    assert_eq!(values[..4], SQUARE);
    assert_eq!(values[4][3], 7.);
    let faces = fan.map(|ids| {
        closest::Triangle::new(ids.map(|i| [0, 1, 2].map(|k| f64::from(points[i as usize][k]))))
            .unwrap()
    });
    let mut center = [0.5, 0.75, 0.75];
    for _ in 0..3 {
        let [x, y, z] = center;
        let trial = [0.5 * (x + 1.), 0.5 * (y + 1.), z];
        let (face, hit) = faces
            .iter()
            .map(|f| (f, f.closest(trial)))
            .min_by(|a, b| a.1.squared.total_cmp(&b.1.squared))
            .unwrap();
        center = face.at(hit.barycentric);
    }
    assert!(center[2] < 0.7);
    for (i, expected) in center.into_iter().enumerate() {
        assert!((f64::from(values[4][i]) - expected).abs() < 1e-5);
    }
}
