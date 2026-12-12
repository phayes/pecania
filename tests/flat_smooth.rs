//! The same consumers using public Rust and WESL APIs. No private mesh decoding.
#[path = "../examples/support/workgroup.rs"]
#[allow(dead_code)]
mod app;
use app::{Kernel, finish, storage, take};
use mopmesh::{
    wgpu,
    workgroup::{
        Batch, Counts, DESC_WORDS, HEADER_WORDS, MeshInput, VertexReport,
        gpu::{Positions, SetupError, Smoothing},
    },
};
use workgroup::config::WorkgroupConfig;

type Row = [f32; 4];
const FAN: [[u32; 3]; 4] = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]];
const SQUARE: [Row; 5] = [
    [-1., -1., 0., 5.],
    [1., -1., 0., 6.],
    [1., 1., 0., 7.],
    [-1., 1., 0., 8.],
    [0., 0., 0.25, 9.],
];

fn shader(device: &wgpu::Device) -> wgpu::ShaderModule {
    let mut resolver = wesl::resolver::StandardResolver::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/examples/shaders"
    ));
    for package in mopmesh::shader_packages() {
        resolver.add_package(package);
    }
    let mut compiler = wesl::Compiler::default();
    compiler.options.features.set("mesh_read_only", true);
    let wgsl = compiler
        .with_resolver(resolver)
        .compile_module(&"package::workgroup_smooth".parse().unwrap())
        .unwrap()
        .to_string();
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("application smoothing"),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    })
}

fn approx(actual: Row, expected: Row) {
    for i in 0..4 {
        assert!(
            (actual[i] - expected[i]).abs() < 2e-6,
            "{actual:?} vs {expected:?}"
        );
    }
}

// Face scatter in f64, independent of edge order, fan walks and Nibe.
fn normals(positions: &[Row], faces: &[[u32; 3]]) -> Vec<Row> {
    let mut sums = vec![[0f64; 3]; positions.len()];
    for face in faces {
        let [a, b, c] = face.map(|v| positions[v as usize].map(f64::from));
        let area = std::array::from_fn::<_, 3, _>(|i| {
            let j = (i + 1) % 3;
            let k = (i + 2) % 3;
            (b[j] - a[j]) * (c[k] - a[k]) - (b[k] - a[k]) * (c[j] - a[j])
        });
        for &v in face {
            for (sum, component) in sums[v as usize].iter_mut().zip(area) {
                *sum += component;
            }
        }
    }
    sums.iter()
        .map(|&s| {
            let length = s.into_iter().map(|x| x * x).sum::<f64>().sqrt();
            if length == 0. {
                return [0.; 4];
            }
            let [x, y, z] = s.map(|x| (x / length) as f32);
            [x, y, z, 0.]
        })
        .collect()
}

fn grid() -> Vec<[u32; 3]> {
    [0, 1, 2, 4, 5, 6]
        .into_iter()
        .flat_map(|v| [[v, v + 1, v + 5], [v, v + 5, v + 4]])
        .collect()
}

fn reports(data: &mut &[u32], n: usize) -> Vec<VertexReport> {
    take::<[u32; VertexReport::WORDS]>(data, n)
        .iter()
        .map(|r| VertexReport::from_words(r).unwrap())
        .collect()
}

#[derive(Clone, Copy, Debug)]
enum Policy {
    Rust,
    Default,
    Capped,
}

#[test]
#[ignore = "requires a GPU adapter"]
fn two_steps_and_fresh_normals_from_three_consumers() {
    let (device, queue) = app::device();
    let module = shader(&device);
    let cfg = WorkgroupConfig::linear(3).with_scratch_words(3);
    let kernel = |name| Kernel::new(&device, &module, name, Some(cfg));
    let grid = grid();
    let square = MeshInput::new(5, &FAN);
    let inputs = [
        square.with_spare(Counts {
            vertices: 2,
            ..Default::default()
        }),
        square,
        square,
        MeshInput::new(12, &grid),
        MeshInput::new(0, &[]),
        // One flat triangle and an isolated vertex after a lane stride.
        MeshInput::new(70, &[[0, 1, 2]]),
        // Opposite winds cancel at every vertex.
        MeshInput::new(3, &[[0, 1, 2], [0, 2, 1]]),
    ];
    let batch = Batch::build(&inputs).unwrap();
    let layout = batch.layout();
    let gpu = batch.upload(&device).unwrap();
    let base = |m: usize| layout.meshes()[m].vertex_base as usize;
    let n = inputs.len();
    let rows = layout.sizes().rows.vertices as usize;
    let mut values = vec![[0.; 4]; rows];
    for m in 0..3 {
        values[base(m)..base(m) + 5].copy_from_slice(&SQUARE);
    }
    values[base(2) + 4] = [3. / 32., 0., 1. / 8., 10.];
    for v in 0..12 {
        let z = match v {
            5 => 0.5,
            6 => -0.25,
            _ => 0.,
        };
        values[base(3) + v] = [(v % 4) as f32, (v / 4) as f32, z, 1.0];
    }
    values[base(5) + 1][0] = 1.;
    values[base(5) + 2][0] = 2.;
    values[base(5) + 69] = [3., 8., 1., 77.];
    values[base(6)..base(6) + 3].copy_from_slice(&SQUARE[..3]);
    let mut locked = vec![0u32; rows];
    locked[base(1) + 4] = 42;
    // A two-sided triangle has no boundary. Hold it for the cancellation test.
    locked[base(6)..base(6) + 3].fill(1);
    let locks = storage(&device, "locks", &locked);
    let limit = storage(&device, "limit", &[u32::MAX]);
    let drawable = storage(&device, "drawable", &vec![7u32; n]);
    let scratch = vec![[44f32; 4]; rows];

    for policy in [Policy::Rust, Policy::Default, Policy::Capped] {
        let field = |v: &[Row]| gpu.positions(&storage(&device, "positions", v)).unwrap();
        let source = field(&values);
        let temp = field(&scratch);
        let result = field(&scratch);
        let normals = gpu.vertex_normals(&result).unwrap();
        let draw = kernel("check_draw").bind(&[
            (0, gpu.mesh()),
            (2, result.reports()),
            (4, normals.reports()),
            (7, &drawable),
        ]);
        let step = kernel(if matches!(policy, Policy::Capped) {
            "capped_step"
        } else {
            "half_step"
        });
        let custom = |src: &Positions, dst: &Positions| {
            step.bind(&[
                (0, gpu.mesh()),
                (1, src.values()),
                (2, src.reports()),
                (3, dst.values()),
                (4, dst.reports()),
                (5, &limit),
                (6, &locks),
            ])
        };
        let refresh = kernel("refresh").bind(&[
            (0, gpu.mesh()),
            (1, result.values()),
            (2, result.reports()),
            (3, normals.values()),
            (4, normals.reports()),
            (5, &limit),
        ]);
        let first = custom(&source, &temp);
        let second = custom(&temp, &result);
        let rule = Smoothing::laplacian(0.5).lock(&locks);
        let rust_first = gpu.smooth(&source, &temp, rule).unwrap();
        let rust_second = gpu.smooth(&temp, &result, rule).unwrap();
        let short = gpu.smooth(&source, &temp, rule.with_walk_limit(3)).unwrap();
        let mut cached = Vec::new();
        for fail in [false, true, false] {
            let mut encoder = device.create_command_encoder(&Default::default());
            source.mark_written(&mut encoder);
            if matches!(policy, Policy::Rust) {
                if fail {
                    short.encode(&mut encoder);
                } else {
                    rust_first.encode(&mut encoder);
                }
                rust_second.encode(&mut encoder);
                normals.encode(&mut encoder);
            } else {
                let budget = if fail { 3u32 } else { u32::MAX };
                queue.write_buffer(&limit, 0, &budget.to_le_bytes());
                first.encode(&mut encoder, n as u32);
                second.encode(&mut encoder, n as u32);
                refresh.encode(&mut encoder, n as u32);
            }
            draw.encode(&mut encoder, n as u32);
            let data = finish(
                &device,
                &queue,
                encoder,
                &[
                    temp.reports(),
                    result.reports(),
                    normals.reports(),
                    &drawable,
                    temp.values(),
                    result.values(),
                    normals.values(),
                    gpu.mesh(),
                ],
            );
            let mut words = data.as_slice();
            let first_report = reports(&mut words, n);
            let second_report = reports(&mut words, n);
            let normal_report = reports(&mut words, n);
            let flags = take::<u32>(&mut words, n);
            let one = take::<Row>(&mut words, rows);
            let two = take::<Row>(&mut words, rows);
            let normals_gpu = take::<Row>(&mut words, rows);
            assert_eq!(words, batch.words());
            assert_eq!(one[5..7], scratch[5..7]);
            assert_eq!(two[5..7], scratch[5..7]);
            for (m, input) in inputs.iter().enumerate() {
                if fail && matches!(m, 0 | 2 | 3) {
                    assert_eq!(
                        first_report[m],
                        VertexReport::Incomplete {
                            failed: if m == 3 { 2 } else { 1 }
                        }
                    );
                    assert_eq!(second_report[m], VertexReport::Stale);
                    assert_eq!(normal_report[m], VertexReport::Stale);
                    assert_eq!(flags[m], 0);
                    continue;
                }
                let short_normal = fail && m == 1 && !matches!(policy, Policy::Rust);
                assert_eq!(flags[m], u32::from(!short_normal));
                if short_normal {
                    assert_eq!(normal_report[m], VertexReport::Incomplete { failed: 1 });
                    continue;
                }
                assert!(
                    matches!(first_report[m],VertexReport::Positions(stamp) if stamp.vertices == input.vertex_count && stamp.revision == 0)
                );
                assert!(second_report[m].normals_match(normal_report[m]));
                assert!(!first_report[m].normals_match(normal_report[m]));
                if !cached.is_empty() {
                    assert!(!second_report[m].normals_match(cached[m]));
                }
                let range = base(m)..base(m) + input.vertex_count as usize;
                let mut expected = values[range.clone()].to_vec();
                for (round, actual) in [one.as_slice(), two.as_slice()].into_iter().enumerate() {
                    match (m, matches!(policy, Policy::Capped)) {
                        (0, false) => expected[4][2] = [0.125, 0.0625][round],
                        (0, true) => expected[4][2] = [3. / 16., 1. / 8.][round],
                        (2, false) => {
                            expected[4][0] *= 0.5;
                            expected[4][2] *= 0.5;
                        }
                        (2, true) => {
                            expected[4][0] = [9. / 160., 9. / 320.][round];
                            expected[4][2] = [3. / 40., 3. / 80.][round];
                        }
                        (3, false) => {
                            expected[5][2] = [11. / 48., 31. / 288.][round];
                            expected[6][2] = [-1. / 12., -13. / 576.][round];
                        }
                        (3, true) => {
                            expected[5][2] -= 1. / 16.;
                            expected[6][2] += 1. / 16.;
                        }
                        _ => {}
                    }
                    for (&p, &q) in actual[range.clone()].iter().zip(&expected) {
                        approx(p, q);
                    }
                }
                for (&p, q) in normals_gpu[range]
                    .iter()
                    .zip(self::normals(&expected, input.triangles))
                {
                    approx(p, q);
                }
            }
            if cached.is_empty() {
                cached = normal_report;
            }
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn ping_pong_replay_and_external_writes_invalidate_cached_normals() {
    let (device, queue) = app::device();
    let batch = Batch::build(&[MeshInput::new(5, &FAN), MeshInput::new(5, &FAN)]).unwrap();
    let gpu = batch.upload(&device).unwrap();
    let a = gpu
        .positions(&storage(&device, "a", &SQUARE.repeat(2)))
        .unwrap();
    let b = gpu
        .positions(&storage(&device, "b", &[[99f32; 4]; 10]))
        .unwrap();
    let ab = gpu.smooth(&a, &b, Smoothing::laplacian(0.5)).unwrap();
    let ba = gpu.smooth(&b, &a, Smoothing::laplacian(0.5)).unwrap();
    let normals = gpu.vertex_normals(&b).unwrap();
    let flags = storage(&device, "flags", &[7u32; 2]);
    let module = shader(&device);
    let gate = Kernel::new(
        &device,
        &module,
        "check_draw",
        Some(WorkgroupConfig::linear(1)),
    )
    .bind(&[
        (0, gpu.mesh()),
        (2, b.reports()),
        (4, normals.reports()),
        (7, &flags),
    ]);
    let check = |mut encoder: wgpu::CommandEncoder, expected: [u32; 2]| {
        gate.encode(&mut encoder, 2u32);
        let data = finish(&device, &queue, encoder, &[&flags, b.reports(), b.values()]);
        assert_eq!(data[..2], expected);
        let mut words = &data[2..];
        (reports(&mut words, 2), take::<Row>(&mut words, 10))
    };
    let record = || device.create_command_encoder(&Default::default());
    let mut encoder = record();
    ab.encode(&mut encoder);
    normals.encode(&mut encoder);
    assert_eq!(check(encoder, [0, 0]).0, [VertexReport::Stale; 2]);
    let mut encoder = record();
    a.mark_written(&mut encoder);
    ab.encode(&mut encoder);
    normals.encode(&mut encoder);
    let (initial, values) = check(encoder, [1, 1]);
    assert_eq!(values[4][2], 0.125);
    let mut encoder = record();
    ba.encode(&mut encoder);
    ab.encode(&mut encoder);
    let (replayed, values) = check(encoder, [0, 0]);
    assert_ne!(initial, replayed);
    assert_eq!(values[4][2], 0.03125);
    let mut encoder = record();
    normals.encode(&mut encoder);
    check(encoder, [1, 1]);
    queue.write_buffer(b.values(), 0, bytemuck::cast_slice(&SQUARE));
    let mut encoder = record();
    b.mark_written(&mut encoder);
    check(encoder, [0, 0]);
    let mut encoder = record();
    normals.encode(&mut encoder);
    check(encoder, [1, 1]);
    // Simulate a published topology edit on just the second mesh.
    queue.write_buffer(
        gpu.mesh(),
        4 * (HEADER_WORDS + DESC_WORDS + 12) as u64,
        &1u32.to_le_bytes(),
    );
    check(record(), [1, 0]);
    let mut encoder = record();
    ba.encode(&mut encoder);
    let data = finish(&device, &queue, encoder, &[a.reports()]);
    assert_eq!(reports(&mut data.as_slice(), 2)[1], VertexReport::Stale);
    // A generation may never roll back to one and revive a cached normal.
    queue.write_buffer(b.reports(), 16, &u32::MAX.to_le_bytes());
    let mut encoder = record();
    b.mark_written(&mut encoder);
    let (result, _) = check(encoder, [0, 0]);
    assert_eq!(result[0], VertexReport::Exhausted);
    assert!(matches!(result[1],VertexReport::Positions(s) if s.revision==1));
}

#[test]
#[ignore = "requires a GPU adapter"]
fn refuses_bad_bindings_factors_and_short_scratch() {
    let (device, queue) = app::device();
    let batch = Batch::build(&[MeshInput::new(5, &FAN)]).unwrap();
    let gpu = batch.upload(&device).unwrap();
    let a = gpu.positions(&storage(&device, "a", &SQUARE)).unwrap();
    let b = gpu.positions(&storage(&device, "b", &SQUARE)).unwrap();
    let rule = Smoothing::laplacian(0.5);
    let short = storage(&device, "short", &[0u32]);
    assert!(matches!(
        gpu.positions(&short),
        Err(SetupError::TooShort { .. })
    ));
    assert!(matches!(
        gpu.positions(gpu.mesh()),
        Err(SetupError::AliasedBuffers)
    ));
    assert!(matches!(
        gpu.smooth(&a, &a, rule),
        Err(SetupError::AliasedBuffers)
    ));
    assert!(matches!(
        gpu.smooth(&a, &b, rule.lock(&short)),
        Err(SetupError::TooShort { .. })
    ));
    assert!(matches!(
        gpu.smooth(&a, &b, rule.lock(a.values())),
        Err(SetupError::AliasedBuffers)
    ));
    let other = batch.upload(&device).unwrap();
    assert!(matches!(
        other.vertex_normals(&a),
        Err(SetupError::WrongBatch)
    ));
    for factor in [f32::NAN, f32::INFINITY, -0.1, 1.1] {
        assert!(matches!(
            gpu.smooth(&a, &b, Smoothing::laplacian(factor)),
            Err(SetupError::InvalidFactor)
        ));
    }
    let locks = storage(&device, "locks", &[0u32; 5]);
    let limit = storage(&device, "limit", &[4u32]);
    let module = shader(&device);
    let pass = Kernel::new(
        &device,
        &module,
        "half_step",
        Some(WorkgroupConfig::linear(4).with_scratch_words(3)),
    )
    .bind(&[
        (0, gpu.mesh()),
        (1, a.values()),
        (2, a.reports()),
        (3, b.values()),
        (4, b.reports()),
        (5, &limit),
        (6, &locks),
    ]);
    let mut encoder = device.create_command_encoder(&Default::default());
    a.mark_written(&mut encoder);
    pass.encode(&mut encoder, 1u32);
    let normals = gpu.vertex_normals_with_limit(&a, 3).unwrap();
    normals.encode(&mut encoder);
    let data = finish(&device, &queue, encoder, &[b.reports(), normals.reports()]);
    assert_eq!(
        reports(&mut data.as_slice(), 2),
        [
            VertexReport::InsufficientScratch,
            VertexReport::Incomplete { failed: 1 }
        ]
    );
}

#[test]
#[ignore = "requires a GPU adapter"]
fn standalone_wesl_publication_and_short_report_bindings_preserve_data_pairs() {
    let (device, queue) = app::device();
    let module = shader(&device);
    let config = WorkgroupConfig::linear(8).with_scratch_words(8);
    let kernel = |name| Kernel::new(&device, &module, name, Some(config));
    let square = MeshInput::new(5, &FAN);
    let batch = Batch::build(&[square, square]).unwrap();
    // Only CPU packing from MOPMesh. The app owns all buffers and entry points.
    let mesh = storage(&device, "mesh", batch.words());
    let a = storage(&device, "a", &SQUARE.repeat(2));
    let b = storage(&device, "b", &[[9f32; 4]; 10]);
    let n = storage(&device, "normals", &[[9f32; 4]; 10]);
    let locks = storage(&device, "locks", &[0u32; 10]);
    let limit = storage(&device, "limit", &[4u32]);
    let slots = || storage(&device, "reports", &[[0u32; VertexReport::WORDS]; 2]);
    let ar = slots();
    let br = slots();
    let nr = slots();
    let prefix = storage(&device, "first report", &[0u32; VertexReport::WORDS]);
    let flags = storage(&device, "flags", &[0u32; 2]);
    let mut encoder = device.create_command_encoder(&Default::default());
    for (id, reports) in [(27u32, &ar), (28u32, &br)] {
        let identity = storage(&device, "field id", &[id]);
        kernel("initialize")
            .bind(&[(4, reports), (8, &identity)])
            .encode(&mut encoder, 2u32);
    }
    let publish = kernel("publish").bind(&[(0, &mesh), (1, &a), (4, &ar)]);
    let step = |name, report| {
        kernel(name).bind(&[
            (0, &mesh),
            (1, &a),
            (2, &ar),
            (3, &b),
            (4, report),
            (5, &limit),
            (6, &locks),
        ])
    };
    let refresh = |report| {
        kernel("refresh").bind(&[
            (0, &mesh),
            (1, &b),
            (2, &br),
            (3, &n),
            (4, report),
            (5, &limit),
        ])
    };
    let draw = kernel("check_draw").bind(&[(0, &mesh), (2, &br), (4, &nr), (7, &flags)]);
    publish.encode(&mut encoder, 2u32);
    step("half_step", &br).encode(&mut encoder, 2u32);
    refresh(&nr).encode(&mut encoder, 2u32);
    draw.encode(&mut encoder, 2u32);
    let data = finish(&device, &queue, encoder, &[&flags, &br, &n]);
    assert_eq!(data[..2], [1, 1]);
    let mut words = &data[2..];
    let old = reports(&mut words, 2);
    let old_normals = take::<Row>(&mut words, 10);
    assert!(matches!(old[1],VertexReport::Positions(s) if s.id==28 && s.generation==1));

    // Copy just the first report out and back so the other mesh's old
    // stamp survives. A step without a slot for mesh 1 must leave its
    // position rows intact even though this input now requests a move.
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(&br, 0, &prefix, 0, prefix.size());
    step("capped_step", &prefix).encode(&mut encoder, 2u32);
    encoder.copy_buffer_to_buffer(&prefix, 0, &br, 0, prefix.size());
    draw.encode(&mut encoder, 2u32);
    let data = finish(&device, &queue, encoder, &[&flags, &b, &br]);
    assert_eq!(data[..2], [0, 1]);
    let mut words = &data[2..];
    let rows = take::<Row>(&mut words, 10);
    assert_eq!([rows[4][2], rows[9][2]], [3. / 16., 1. / 8.]);
    assert_eq!(reports(&mut words, 2)[1], old[1]);

    // Restore full output and then truncate only the normal report array.
    let mut encoder = device.create_command_encoder(&Default::default());
    step("capped_step", &br).encode(&mut encoder, 2u32);
    refresh(&prefix).encode(&mut encoder, 2u32);
    encoder.copy_buffer_to_buffer(&prefix, 0, &nr, 0, prefix.size());
    draw.encode(&mut encoder, 2u32);
    let data = finish(&device, &queue, encoder, &[&flags, &n]);
    assert_eq!(data[..2], [1, 0]);
    let actual = take::<Row>(&mut &data[2..], 10);
    assert_ne!(actual[..5], old_normals[..5]);
    assert_eq!(actual[5..], old_normals[5..]);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn partial_publication_releases_only_repaired_meshes_and_keeps_attachments_unique() {
    let (device, queue) = app::device();
    let square = MeshInput::new(5, &FAN);
    let batch = Batch::build(&[square, square]).unwrap();
    let gpu = batch.upload(&device).unwrap();
    let src = storage(&device, "source", &SQUARE.repeat(2));
    let dst = storage(&device, "destination", &SQUARE.repeat(2));
    let a = gpu.positions(&src).unwrap();
    let b = gpu.positions(&dst).unwrap();
    assert!(matches!(
        gpu.positions(&src),
        Err(SetupError::AliasedBuffers)
    ));
    assert!(matches!(
        gpu.publish_positions(&b, 0..3),
        Err(SetupError::InvalidMeshRange)
    ));
    let first = gpu.publish_positions(&a, 0..1).unwrap();
    let repair = gpu.publish_positions(&b, 0..1).unwrap();
    let record = || device.create_command_encoder(&Default::default());
    let mut encoder = record();
    first.encode(&mut encoder);
    let data = finish(&device, &queue, encoder, &[a.reports()]);
    let slots = reports(&mut data.as_slice(), 2);
    assert!(matches!(slots[0],VertexReport::Positions(s) if s.generation==1));
    assert_eq!(slots[1], VertexReport::Unpublished);

    let short = gpu
        .smooth(&a, &b, Smoothing::laplacian(1.).with_walk_limit(2))
        .unwrap();
    let mut encoder = record();
    a.mark_written(&mut encoder);
    short.encode(&mut encoder);
    let data = finish(&device, &queue, encoder, &[b.reports()]);
    assert_eq!(
        reports(&mut data.as_slice(), 2),
        [VertexReport::Incomplete { failed: 1 }; 2]
    );
    queue.write_buffer(b.values(), 0, bytemuck::cast_slice(&SQUARE));
    let mut encoder = record();
    repair.encode(&mut encoder);
    let data = finish(&device, &queue, encoder, &[b.reports()]);
    let slots = reports(&mut data.as_slice(), 2);
    assert!(matches!(slots[0],VertexReport::Positions(s) if s.generation==1));
    assert_eq!(slots[1], VertexReport::Incomplete { failed: 1 });

    for factor in [0f32, 1.] {
        let full = gpu.smooth(&a, &b, Smoothing::laplacian(factor)).unwrap();
        let mut encoder = record();
        full.encode(&mut encoder);
        let data = finish(&device, &queue, encoder, &[full.values(), full.reports()]);
        let mut words = data.as_slice();
        let rows = take::<Row>(&mut words, 10);
        assert_eq!(rows[4][2], 0.25 * (1. - factor));
        assert_eq!(rows[9][2], rows[4][2]);
        assert!(
            reports(&mut words, 2)
                .iter()
                .all(|r| matches!(r, VertexReport::Positions(_)))
        );
    }
    drop((a, b, first, repair));
    assert!(matches!(
        gpu.positions(&src),
        Err(SetupError::AliasedBuffers)
    ));
    assert!(matches!(
        gpu.positions(&dst),
        Err(SetupError::AliasedBuffers)
    ));
    drop(short);
    gpu.positions(&src).unwrap();
    gpu.positions(&dst).unwrap();
}
