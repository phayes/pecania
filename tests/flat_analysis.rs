//! Compare three public consumers with a face-scatter CPU reference.
#[path = "../examples/support/workgroup.rs"]
#[allow(dead_code)]
mod app;
#[path = "support/read_shader.rs"]
mod read_shader;
use app::{Kernel, finish, storage, take};
use mopmesh::workgroup::{
    AnalysisReport, Batch, Counts, FaceQuality, HEADER_WORDS, MeshInput, VertexFeatures as Flags,
    VertexReport,
    gpu::{Analysis, SetupError, Smoothing},
};
use workgroup::config::WorkgroupConfig;
type Row = [f32; 4];
const FAN: [[u32; 3]; 4] = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]];
const THIN: u32 = 16;

fn square(x: f32, z: f32) -> [Row; 5] {
    [
        [-1., -1., 0., 1.],
        [1., -1., 0., 1.],
        [1., 1., 0., 1.],
        [-1., 1., 0., 1.],
        [x, 0., z, 17.],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

// Use triangle soup alone. Each face contributes to three undirected
// edges, then each edge propagates its flags to both endpoints.
fn reference(
    input: MeshInput<'_>,
    points: &[Row],
    locks: &[u32],
    thin: bool,
) -> (Vec<Row>, Vec<u32>) {
    let mut marks: Vec<_> = locks
        .iter()
        .map(|&l| if l == 0 { 0 } else { Flags::CALLER_LOCK })
        .collect();
    let mut edges = std::collections::BTreeMap::<[usize; 2], Vec<[f64; 3]>>::new();
    let mut faces = Vec::new();
    for tri in input.triangles {
        let [a, b, c] = tri.map(|v| points[v as usize].map(f64::from));
        let delta = |x: [f64; 4], y: [f64; 4]| std::array::from_fn::<_, 3, _>(|i| x[i] - y[i]);
        let (ab, ac, bc) = (delta(b, a), delta(c, a), delta(c, b));
        let cross = std::array::from_fn(|i| {
            let j = (i + 1) % 3;
            let k = (i + 2) % 3;
            ab[j] * ac[k] - ab[k] * ac[j]
        });
        let squared = dot(cross, cross);
        let length = squared.sqrt();
        let n = if squared < 2f64.powi(-102) {
            [0.; 3]
        } else {
            cross.map(|v| v / length)
        };
        let q = if squared < 2f64.powi(-126) {
            0.
        } else {
            2. * 3f64.sqrt() * length / (dot(ab, ab) + dot(ac, ac) + dot(bc, bc))
        };
        faces.push([n[0] as f32, n[1] as f32, n[2] as f32, q as f32]);
        for i in 0..3 {
            let v = tri[i] as usize;
            if thin && q < 0.75 {
                marks[v] |= THIN;
            }
            if n == [0.; 3] {
                marks[v] |= Flags::UNDEFINED_NORMAL;
            }
            let mut edge = [v, tri[(i + 1) % 3] as usize];
            edge.sort();
            edges.entry(edge).or_default().push(n);
        }
    }
    for (edge, ns) in edges {
        let flag = match ns.as_slice() {
            [_] => Flags::BOUNDARY,
            [a, b] if *a != [0.; 3] && *b != [0.; 3] && dot(*a, *b) < 0.5 => Flags::CREASE,
            [_, _] => 0,
            _ => unreachable!(),
        };
        for v in edge {
            marks[v] |= flag;
        }
    }
    (faces, marks)
}

fn vertices(words: &mut &[u32], n: usize) -> Vec<VertexReport> {
    take::<[u32; VertexReport::WORDS]>(words, n)
        .iter()
        .map(|s| VertexReport::from_words(s).unwrap())
        .collect()
}

fn analyses(words: &mut &[u32], n: usize) -> Vec<AnalysisReport> {
    take::<[u32; AnalysisReport::WORDS]>(words, n)
        .iter()
        .map(|s| AnalysisReport::from_words(s).unwrap())
        .collect()
}

#[test]
#[ignore = "requires a GPU adapter"]
fn default_and_custom_classification_freeze_through_two_steps() {
    let (device, queue) = app::device();
    let module = read_shader::read_shader(&device, "workgroup_analysis");
    let kernel = |name| {
        Kernel::new(
            &device,
            &module,
            name,
            Some(WorkgroupConfig::linear(3).with_scratch_words(3)),
        )
    };
    let square_input = MeshInput::new(5, &FAN);
    let inputs = [
        square_input.with_spare(Counts {
            vertices: 1,
            faces: 2,
            edges: 0,
        }),
        square_input,
        square_input,
        square_input,
        square_input,
        MeshInput::new(0, &[]),
        MeshInput::new(70, &[]),
        MeshInput::new(3, &[[0, 1, 2]]),
        MeshInput::new(3, &[[0, 1, 2]]),
    ];
    let n = inputs.len();
    let batch = Batch::build(&inputs).unwrap();
    let layout = batch.layout();
    let sizes = layout.sizes().rows;
    let base = |m: usize| layout.meshes()[m].vertex_base as usize;
    let mut p = vec![[0.; 4]; sizes.vertices as usize];
    for (m, (x, z)) in [
        (0., 0.25),
        (0., 2.),
        (0.875, 0.03125),
        (0., 0.125),
        (1., 0.),
    ]
    .into_iter()
    .enumerate()
    {
        p[base(m)..base(m) + 5].copy_from_slice(&square(x, z));
    }
    p[base(6) + 69] = [3., 4., 5., 2.];
    // Equilateral, with quality one.
    p[base(7)..base(7) + 3].copy_from_slice(&[
        [0., 0., 0., 1.],
        [1., 0., 0., 1.],
        [0.5, 3f32.sqrt() / 2., 0., 1.],
    ]);
    // Nibe suppresses this normal, but quality is still sqrt(3) / 2.
    p[base(8) + 1][0] = 2f32.powi(-26);
    p[base(8) + 2][1] = 2f32.powi(-26);
    let mut flags = vec![0u32; p.len()];
    flags[base(3) + 4] = 7;
    flags[base(6) + 5] = 1;
    let locks = storage(&device, "caller locks", &flags);
    let gpu = batch.upload(&device).unwrap();
    let a = gpu.positions(&storage(&device, "a", &p)).unwrap();
    let b = gpu
        .positions(&storage(&device, "b", &vec![[4f32; 4]; p.len()]))
        .unwrap();
    let analysis = gpu
        .analyze(&a, Analysis::crease_angle_degrees(60.).lock(&locks))
        .unwrap();
    let limit = storage(&device, "walk limit", &[4u32]);
    let before = storage(&device, "before", &vec![0u32; n]);
    let after = storage(&device, "after", &vec![0u32; n]);
    let gate = kernel("check_surface");
    let decision = |result| {
        gate.bind(&[
            (0, gpu.mesh()),
            (2, a.reports()),
            (6, result),
            (7, analysis.reports()),
        ])
    };
    let freeze = Smoothing::laplacian(0.5).freeze_features(&analysis);
    let first = gpu.smooth(&a, &b, freeze).unwrap();
    let second = gpu.smooth(&b, &a, freeze).unwrap();
    for name in ["rust", "classify", "protect_thin"] {
        let thin = name == "protect_thin";
        queue.write_buffer(a.values(), 0, bytemuck::cast_slice(&p));
        // Fill output holes with sentinels. All live rows must be written.
        queue.write_buffer(
            analysis.marks(),
            0,
            bytemuck::cast_slice(&vec![u32::MAX; p.len()]),
        );
        queue.write_buffer(
            analysis.faces(),
            0,
            bytemuck::cast_slice(&vec![[99f32; 4]; sizes.faces as usize]),
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        a.mark_written(&mut encoder);
        if name == "rust" {
            analysis.encode(&mut encoder);
        } else {
            kernel(name)
                .bind(&[
                    (0, gpu.mesh()),
                    (1, a.values()),
                    (2, a.reports()),
                    (3, &locks),
                    (4, &limit),
                    (5, analysis.faces()),
                    (6, analysis.marks()),
                    (7, analysis.reports()),
                ])
                .encode(&mut encoder, n as u32);
        }
        decision(&before).encode(&mut encoder, n as u32);
        first.encode(&mut encoder);
        second.encode(&mut encoder);
        decision(&after).encode(&mut encoder, n as u32);
        let data = finish(
            &device,
            &queue,
            encoder,
            &[
                &before,
                &after,
                analysis.reports(),
                analysis.marks(),
                analysis.faces(),
                b.reports(),
                a.reports(),
                b.values(),
                a.values(),
                gpu.mesh(),
            ],
        );
        let mut words = data.as_slice();
        assert_eq!(take::<u32>(&mut words, n), vec![3; n]);
        assert_eq!(take::<u32>(&mut words, n), vec![1; n]);
        let measured = analyses(&mut words, n);
        let marks = take::<u32>(&mut words, p.len());
        let faces = take::<Row>(&mut words, sizes.faces as usize);
        let temporary = vertices(&mut words, n);
        let current = vertices(&mut words, n);
        let one = take::<Row>(&mut words, p.len());
        let two = take::<Row>(&mut words, p.len());
        assert_eq!(words, batch.words());
        assert_eq!(marks[5], u32::MAX);
        assert_eq!(
            marks[base(8)..base(8) + 3],
            [Flags::BOUNDARY | Flags::UNDEFINED_NORMAL; 3]
        );
        let tiny = faces[layout.meshes()[8].face_base as usize];
        assert_eq!(tiny[..3], [0.; 3]);
        assert!((tiny[3] - 3f32.sqrt() / 2.).abs() < 2e-6);
        assert_eq!(faces[4..6], [[99.; 4]; 2]);
        for (m, input) in inputs.into_iter().enumerate() {
            let d = &layout.meshes()[m];
            let AnalysisReport::Ready {
                source,
                faces: count,
                crease_cos,
            } = measured[m]
            else {
                panic!("failed mesh {m}")
            };
            assert_eq!(count, d.face_count);
            assert_eq!(source.vertices, d.vertex_count);
            assert_eq!(crease_cos, 0.5);
            assert!(measured[m].matches(VertexReport::Positions(source)));
            assert!(!measured[m].matches(current[m]));
            assert!(matches!(temporary[m], VertexReport::Positions(_)));
            assert!(matches!(current[m], VertexReport::Positions(_)));
            let range = base(m)..base(m) + input.vertex_count as usize;
            let (expected, locks) =
                reference(input, &p[range.clone()], &flags[range.clone()], thin);
            assert_eq!(marks[range.clone()], locks, "{name} on mesh {m}");
            for (f, expected) in expected.iter().enumerate() {
                let got = faces[d.face_base as usize + f];
                FaceQuality::from_bytes(bytemuck::bytes_of(&got)).unwrap();
                for (&a, &b) in got.iter().zip(expected) {
                    assert!((a - b).abs() < 2e-6, "{got:?} vs {expected:?}");
                }
            }
            for (v, i) in range.enumerate() {
                let mut expected = p[i];
                for dest in [&one, &two] {
                    if v == 4 && m < 5 && locks[v] == 0 {
                        expected[0] *= 0.5;
                        expected[2] *= 0.5;
                    }
                    assert_eq!(dest[i], expected, "{name} mesh {m}, vertex {v}");
                }
            }
        }
        assert!(Flags(marks[base(1) + 4]).intersects(Flags::CREASE));
        assert_eq!(marks[base(2) + 4], if thin { THIN } else { 0 });
        assert_eq!(
            marks[base(4) + 4],
            Flags::UNDEFINED_NORMAL | if thin { THIN } else { 0 }
        );
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn failed_reclassification_or_topology_change_disables_only_affected_locks() {
    let (device, queue) = app::device();
    let batch = Batch::build(&[MeshInput::new(5, &FAN), MeshInput::new(3, &[[0, 1, 2]])]).unwrap();
    let gpu = batch.upload(&device).unwrap();
    let p = [square(0., 0.25).as_slice(), &square(0., 0.)[..3]].concat();
    let a = gpu.positions(&storage(&device, "a", &p)).unwrap();
    let b = gpu.positions(&storage(&device, "b", &p)).unwrap();
    let options = Analysis::crease_angle_degrees(60.);
    let analysis = gpu.analyze(&a, options).unwrap();
    let short = gpu.analyze(&a, options.with_walk_limit(3)).unwrap();
    let kernel = gpu
        .smooth(&a, &b, Smoothing::laplacian(0.5).freeze_features(&analysis))
        .unwrap();
    let module = read_shader::read_shader(&device, "workgroup_analysis");
    let custom = |name| {
        Kernel::new(
            &device,
            &module,
            name,
            Some(WorkgroupConfig::linear(4).with_scratch_words(4)),
        )
    };
    let limit = storage(&device, "limit", &[4u32]);
    let locks = storage(&device, "locks", &[0u32; 8]);
    let gate = storage(&device, "gate", &[0u32; 2]);
    let inspect = custom("check_surface").bind(&[
        (0, gpu.mesh()),
        (2, a.reports()),
        (6, &gate),
        (7, analysis.reports()),
    ]);
    let record = || device.create_command_encoder(&Default::default());
    let check = |mut encoder: mopmesh::wgpu::CommandEncoder, first_ok: bool| {
        kernel.encode(&mut encoder);
        inspect.encode(&mut encoder, 2u32);
        let data = finish(
            &device,
            &queue,
            encoder,
            &[analysis.reports(), b.reports(), &gate],
        );
        let mut words = data.as_slice();
        let status = analyses(&mut words, 2);
        let result = vertices(&mut words, 2);
        assert_eq!(words, [if first_ok { 3 } else { 0 }, 3]);
        assert!(matches!(result[1], VertexReport::Positions(_)));
        if first_ok {
            assert!(matches!(result[0], VertexReport::Positions(_)));
        } else {
            assert_eq!(result[0], VertexReport::StaleFeatures);
        }
        status[0]
    };
    let mut encoder = record();
    // An analysis before publication may not drive a later step.
    gpu.publish_positions(&a, 1..2)
        .unwrap()
        .encode(&mut encoder);
    analysis.encode(&mut encoder);
    gpu.publish_positions(&a, 0..1)
        .unwrap()
        .encode(&mut encoder);
    assert_eq!(check(encoder, false), AnalysisReport::Stale);
    let mut encoder = record();
    short.encode(&mut encoder);
    let data = finish(&device, &queue, encoder, &[short.reports()]);
    let status = analyses(&mut data.as_slice(), 2);
    assert_eq!(status[0], AnalysisReport::Incomplete { failed: 1 });
    assert!(matches!(status[1], AnalysisReport::Ready { .. }));
    for name in ["classify", "protect_thin"] {
        let pass = custom(name).bind(&[
            (0, gpu.mesh()),
            (1, a.values()),
            (2, a.reports()),
            (3, &locks),
            (4, &limit),
            (5, analysis.faces()),
            (6, analysis.marks()),
            (7, analysis.reports()),
        ]);
        for bound in [4u32, 3, 4] {
            queue.write_buffer(&limit, 0, &bound.to_le_bytes());
            let mut encoder = record();
            pass.encode(&mut encoder, 2u32);
            let report = check(encoder, bound == 4);
            if bound == 3 {
                assert_eq!(report, AnalysisReport::Incomplete { failed: 1 });
            }
        }
    }
    // Change just mesh zero's topology revision and publish valid
    // positions for it. Its old analysis is now unusable even as locks.
    queue.write_buffer(
        gpu.mesh(),
        4 * (HEADER_WORDS + 12) as u64,
        &1u32.to_le_bytes(),
    );
    let mut encoder = record();
    gpu.publish_positions(&a, 0..1)
        .unwrap()
        .encode(&mut encoder);
    check(encoder, false);
    let mut encoder = record();
    analysis.encode(&mut encoder);
    check(encoder, true);
    assert!(matches!(
        gpu.analyze(&a, options.lock(a.values())),
        Err(SetupError::AliasedBuffers)
    ));
    assert!(matches!(
        gpu.analyze(&a, options.lock(&limit)),
        Err(SetupError::TooShort { .. })
    ));
    let other = batch.upload(&device).unwrap();
    assert!(matches!(
        other.analyze(&a, options),
        Err(SetupError::WrongBatch)
    ));
    let other_src = other.positions(&storage(&device, "other", &p)).unwrap();
    let wrong = other.analyze(&other_src, options).unwrap();
    assert!(matches!(
        gpu.smooth(&a, &b, Smoothing::laplacian(0.5).freeze_features(&wrong)),
        Err(SetupError::WrongBatch)
    ));
    for angle in [f32::NAN, f32::INFINITY, -1., 181.] {
        assert!(matches!(
            gpu.analyze(&a, Analysis::crease_angle_degrees(angle)),
            Err(SetupError::InvalidAngle)
        ));
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn crease_angle_uses_the_oriented_pair_and_excludes_equality() {
    let (device, queue) = app::device();
    let batch = Batch::build(&[MeshInput::new(4, &[[0, 1, 2], [1, 0, 3]])]).unwrap();
    let gpu = batch.upload(&device).unwrap();
    let p = [
        [0f32, 0., 0., 0.],
        [1., 0., 0., 0.],
        [0., 1., 0., 0.],
        [0., 0., 1., 0.],
    ];
    let a = gpu.positions(&storage(&device, "a", &p)).unwrap();
    for degrees in [0., 89., 90., 91., 180.] {
        let pass = gpu
            .analyze(&a, Analysis::crease_angle_degrees(degrees))
            .unwrap();
        let mut encoder = device.create_command_encoder(&Default::default());
        a.mark_written(&mut encoder);
        pass.encode(&mut encoder);
        let marks = finish(&device, &queue, encoder, &[pass.marks()]);
        let ends = if degrees < 90. {
            Flags::BOUNDARY | Flags::CREASE
        } else {
            Flags::BOUNDARY
        };
        assert_eq!(marks, [ends, ends, Flags::BOUNDARY, Flags::BOUNDARY]);
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn coplanar_tilted_grid_is_not_a_crease_at_zero_degrees() {
    let (device, queue) = app::device();
    const SIDE: u32 = 11;
    let mut faces = vec![];
    let mut p = vec![];
    for y in 0..SIDE {
        for x in 0..SIDE {
            p.push([x as f32, y as f32, x as f32, 1f32]);
            if x + 1 < SIDE && y + 1 < SIDE {
                let i = y * SIDE + x;
                faces.extend([[i, i + 1, i + SIDE + 1], [i, i + SIDE + 1, i + SIDE]]);
            }
        }
    }
    let batch = Batch::build(&[MeshInput::new(SIDE * SIDE, &faces)]).unwrap();
    let gpu = batch.upload(&device).unwrap();
    let a = gpu.positions(&storage(&device, "tilted grid", &p)).unwrap();
    let analysis = gpu.analyze(&a, Analysis::crease_angle_degrees(0.)).unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    a.mark_written(&mut encoder);
    analysis.encode(&mut encoder);
    let marks = finish(&device, &queue, encoder, &[analysis.marks()]);
    for (i, mark) in marks.into_iter().enumerate() {
        let x = i as u32 % SIDE;
        let y = i as u32 / SIDE;
        let edge = x == 0 || y == 0 || x + 1 == SIDE || y + 1 == SIDE;
        assert_eq!(mark, if edge { Flags::BOUNDARY } else { 0 }, "vertex {i}");
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn a_real_diagonal_flip_revokes_frozen_locks_even_after_republishing_positions() {
    use mopmesh::workgroup::LegalizationReport;
    let (device, queue) = app::device();
    let batch = Batch::build(&[MeshInput::new(4, &[[0, 1, 2], [0, 2, 3]])]).unwrap();
    let gpu = batch.upload(&device).unwrap();
    let points = [[0i32, 0], [2, 0], [3, 2], [0, 1]];
    let p = points.map(|[x, y]| [x as f32, y as f32, 0f32, 1.]);
    let a = gpu.positions(&storage(&device, "a", &p)).unwrap();
    let b = gpu.positions(&storage(&device, "b", &p)).unwrap();
    let analysis = gpu
        .analyze(&a, Analysis::crease_angle_degrees(30.))
        .unwrap();
    let step = gpu
        .smooth(&a, &b, Smoothing::laplacian(0.5).freeze_features(&analysis))
        .unwrap();
    let xy = storage(&device, "grid", &points);
    let edit = gpu.legalize(&xy).unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    a.mark_written(&mut encoder);
    analysis.encode(&mut encoder);
    edit.encode(&mut encoder);
    // This edit preserves the counts and all position rows.
    a.mark_written(&mut encoder);
    step.encode(&mut encoder);
    let data = finish(
        &device,
        &queue,
        encoder,
        &[edit.reports(), a.reports(), b.reports()],
    );
    let (legalization, mut words) = data.split_at(LegalizationReport::WORDS);
    assert!(
        matches!(LegalizationReport::from_words(legalization),Some(LegalizationReport::Converged(r)) if r.flips==1 && r.revision==1)
    );
    let reports = vertices(&mut words, 2);
    assert!(matches!(reports[0],VertexReport::Positions(s) if s.revision==1 && s.vertices==4));
    assert_eq!(reports[1], VertexReport::StaleFeatures);
    let mut encoder = device.create_command_encoder(&Default::default());
    analysis.encode(&mut encoder);
    step.encode(&mut encoder);
    let data = finish(&device, &queue, encoder, &[b.reports()]);
    assert!(
        matches!(VertexReport::from_words(&data),Some(VertexReport::Positions(s)) if s.revision==1)
    );
}

#[path = "support/device.rs"]
#[allow(dead_code)]
mod limits;

#[test]
#[ignore = "requires a GPU adapter"]
fn insufficient_bindings_refuse_analysis_before_pipeline_creation() {
    let (device, _queue) = limits::gpu_device_with_limits(mopmesh::wgpu::Limits {
        max_storage_buffers_per_shader_stage: 7,
        max_storage_buffers_in_vertex_stage: 7,
        max_storage_buffers_in_fragment_stage: 7,
        ..Default::default()
    });
    assert_eq!(device.limits().max_storage_buffers_per_shader_stage, 7);
    let batch = Batch::build(&[MeshInput::new(5, &FAN)]).unwrap();
    let gpu = batch.upload(&device).unwrap();
    let a = gpu
        .positions(&storage(&device, "a", &square(0., 0.25)))
        .unwrap();
    assert!(matches!(
        gpu.analyze(&a, Analysis::crease_angle_degrees(45.)),
        Err(SetupError::Limit {
            resource: "storage bindings",
            needed: 8,
            limit: 7
        })
    ));
}
