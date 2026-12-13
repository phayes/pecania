//! Independent stops, final-buffer selection and consumption without
//! any intervening host decisions. Compare with analytic square fans.
#[path = "../examples/support/workgroup.rs"]
#[allow(dead_code)]
mod app;
#[path = "support/read_shader.rs"]
mod read_shader;
use app::{Kernel, finish, storage, take};
use mopmesh::workgroup::{
    Batch, Counts, MeshInput, RelaxationReport as Progress, RelaxationStop as Stop, VertexReport,
    gpu::{Analysis, Relaxation, SetupError, Smoothing},
};
use workgroup::config::WorkgroupConfig;

type Row = [f32; 4];
const FAN: [[u32; 3]; 4] = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]];
const FIVE: [[u32; 3]; 5] = [[0, 1, 5], [1, 2, 5], [2, 3, 5], [3, 4, 5], [4, 0, 5]];

fn square(z: f32) -> [Row; 5] {
    [
        [-1., -1., 0., 1.],
        [1., -1., 0., 2.],
        [1., 1., 0., 3.],
        [-1., 1., 0., 4.],
        [0., 0., z, 17.],
    ]
}

fn vertices(words: &mut &[u32], count: usize) -> Vec<VertexReport> {
    take::<[u32; VertexReport::WORDS]>(words, count)
        .iter()
        .map(|r| VertexReport::from_words(r).unwrap())
        .collect()
}

fn progress(words: &mut &[u32], count: usize) -> Vec<Progress> {
    take::<[u32; Progress::WORDS]>(words, count)
        .iter()
        .map(|r| Progress::from_words(r).unwrap())
        .collect()
}

#[test]
#[ignore = "requires a GPU adapter"]
fn mixed_parity_and_refusals_feed_one_normal_pass() {
    let (device, queue) = app::device();
    let module = read_shader::read_shader(&device, "workgroup_relax");
    let kernel = |name| {
        Kernel::new(
            &device,
            &module,
            name,
            Some(WorkgroupConfig::linear(3).with_scratch_words(3)),
        )
    };
    let fan = MeshInput::new(5, &FAN);
    let inputs = [
        fan.with_spare(Counts {
            vertices: 1,
            ..Default::default()
        }),
        fan,
        fan,
        fan,
        fan,
        fan,
        MeshInput::new(6, &FIVE),
        MeshInput::new(0, &[]),
        MeshInput::new(73, &[]),
    ];
    let n = inputs.len();
    let batch = Batch::build(&inputs).unwrap();
    let base = |m: usize| batch.layout().meshes()[m].vertex_base as usize;
    let len = batch.layout().sizes().rows.vertices as usize;
    let mut src = vec![[0.; 4]; len];
    let heights = [0., 0.125, 0.25, 0.5, 1., 1.];
    for (m, z) in heights.into_iter().enumerate() {
        src[base(m)..base(m) + 5].copy_from_slice(&square(z));
    }
    src[base(8) + 72] = [1., 2., 3., 4.];
    let mut flags = vec![0u32; len];
    flags[base(5) + 4] = 9;
    let locks = storage(&device, "locks", &flags);
    let gpu = batch.upload(&device).unwrap();
    let a = gpu.positions(&storage(&device, "input", &src)).unwrap();
    let b = gpu
        .positions(&storage(&device, "output", &vec![[99f32; 4]; len]))
        .unwrap();
    let rule = Smoothing::laplacian(0.5).with_walk_limit(4).lock(&locks);
    let pass = gpu.relax(&a, &b, rule.until(0.0625, 3)).unwrap();
    let normals = gpu.vertex_normals(&b).unwrap();
    let odd = storage(&device, "odd", &vec![[88f32; 4]; len]);
    let init = kernel("start").bind(&[
        (0, gpu.mesh()),
        (1, a.values()),
        (2, a.reports()),
        (3, b.values()),
        (4, b.reports()),
        (5, pass.reports()),
    ]);
    let gather = kernel("finish").bind(&[
        (0, gpu.mesh()),
        (1, &odd),
        (3, b.values()),
        (4, b.reports()),
        (5, pass.reports()),
    ]);
    let before = storage(&device, "before", &vec![9u32; n]);
    let after = storage(&device, "after", &vec![9u32; n]);
    let decision = kernel("check_draw");
    let draw = |out| {
        decision.bind(&[
            (0, gpu.mesh()),
            (4, b.reports()),
            (5, pass.reports()),
            (9, out),
        ])
    };
    let damping = storage(
        &device,
        "damping",
        &[0.5f32, 1., 0., 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
    );
    let init_custom = kernel("start_per_mesh").bind(&[
        (0, gpu.mesh()),
        (1, a.values()),
        (2, a.reports()),
        (3, b.values()),
        (4, b.reports()),
        (5, pass.reports()),
        (8, &damping),
    ]);
    for name in ["rust", "half_step", "per_mesh", "rust"] {
        let custom = name == "per_mesh";
        let mut encoder = device.create_command_encoder(&Default::default());
        a.mark_written(&mut encoder);
        if name == "rust" {
            pass.encode(&mut encoder);
        } else {
            (if custom { &init_custom } else { &init }).encode(&mut encoder, n as u32);
            let advance = kernel(name);
            let step = |source, output, parity: u32| {
                let index = storage(&device, "parity", &[parity]);
                let mut bindings = vec![
                    (0, gpu.mesh()),
                    (1, source),
                    (3, output),
                    (5, pass.reports()),
                    (6, &locks),
                    (7, &index),
                ];
                if custom {
                    bindings.push((8, &damping));
                }
                advance.bind(&bindings)
            };
            let forward = step(b.values(), &odd, 0);
            let back = step(&odd, b.values(), 1);
            for round in [&forward, &back, &forward, &back] {
                round.encode(&mut encoder, n as u32);
            }
            gather.encode(&mut encoder, n as u32);
        }
        normals.encode(&mut encoder);
        draw(&before).encode(&mut encoder, n as u32);
        let mut prior = b.prepare_readback().unwrap();
        prior.encode(&mut encoder).unwrap();
        // Revoke one result by republishing identical rows after the draw.
        gpu.publish_positions(&b, 1..2)
            .unwrap()
            .encode(&mut encoder);
        draw(&after).encode(&mut encoder, n as u32);
        let mut reports = pass.prepare_readback().unwrap();
        reports.encode(&mut encoder).unwrap();
        let data = finish(
            &device,
            &queue,
            encoder,
            &[
                a.values(),
                pass.values(),
                b.reports(),
                normals.values(),
                normals.reports(),
                &before,
                &after,
            ],
        );
        let prior = pollster::block_on(prior.readback()).unwrap();
        let reports = pollster::block_on(reports.readback()).unwrap();
        let mut words = data.as_slice();
        assert_eq!(take::<Row>(&mut words, len), src);
        let output = take::<Row>(&mut words, len);
        assert_eq!(output[5], [99.; 4]);
        let now = vertices(&mut words, n);
        let rows = take::<Row>(&mut words, len);
        let ns = vertices(&mut words, n);
        let before = take::<u32>(&mut words, n);
        let after = take::<u32>(&mut words, n);
        for (m, &r) in reports.iter().enumerate() {
            assert_eq!(r.positions, prior[m]);
            if m == 6 {
                assert_eq!(r.stop, Stop::Failed);
                assert_eq!(r.positions, VertexReport::Incomplete { failed: 1 });
                assert_eq!(r.steps, 0);
                assert_eq!(ns[m], VertexReport::Stale);
                assert_eq!((before[m], after[m]), (0, 0));
                continue;
            }
            assert!(r.positions.normals_match(ns[m]));
            assert_eq!(r.matches(now[m]), m != 1);
            let mut h = heights.get(m).copied().unwrap_or(0.);
            let factor = if custom && m == 1 {
                1.
            } else if custom && m == 2 {
                0.
            } else {
                0.5
            };
            let mut steps = 0;
            let stop = loop {
                let residual = if m == 5 { 0. } else { h };
                if residual <= 0.0625 {
                    break Stop::Converged { residual };
                }
                if steps == 3 {
                    break Stop::Budget { residual };
                }
                let next = h * (1. - factor);
                if next == h {
                    break Stop::Stalled { residual };
                }
                h = next;
                steps += 1;
            };
            assert_eq!((r.stop, r.steps), (stop, steps), "{name} mesh {m}");
            let ready = matches!(stop, Stop::Converged { .. });
            assert_eq!(
                (before[m], after[m]),
                (u32::from(ready), u32::from(ready && m != 1))
            );
            if m < heights.len() {
                let positions = square(h);
                assert_eq!(output[base(m)..base(m) + 5], positions);
                for (v, [x, y, _, _]) in positions.into_iter().enumerate() {
                    // Sum the area vectors of the two incident boundary
                    // triangles. At the center all lateral terms cancel.
                    let length = ((x * h).powi(2) + (y * h).powi(2) + 4.).sqrt();
                    let expected = [x * h / length, y * h / length, 2. / length, 0.];
                    for (got, want) in rows[base(m) + v].into_iter().zip(expected) {
                        assert!(
                            (got - want).abs() < 2e-6,
                            "{name} mesh {m} vertex {v} normal {got} vs {want}"
                        );
                    }
                }
            }
        }
        assert_eq!(output[base(8) + 72], src[base(8) + 72]);
    }

    // Repeating the final dispatch after an incomplete walk must not
    // leak its failed-row count into a malformed refusal. Also omit the
    // last check and try reversing the buffers on the first round.
    let advance = kernel("half_step");
    let step = |from, to, parity: u32| {
        advance.bind(&[
            (0, gpu.mesh()),
            (1, from),
            (3, to),
            (5, pass.reports()),
            (6, &locks),
            (7, &storage(&device, "parity", &[parity])),
        ])
    };
    let forward = step(b.values(), &odd, 0);
    let back = step(&odd, b.values(), 1);
    for (sequence, m) in [
        (vec![&gather], 6),
        (vec![&init, &forward, &back, &forward, &gather], 4),
        (vec![&init, &back, &gather], 1),
    ] {
        let mut encoder = device.create_command_encoder(&Default::default());
        for stage in sequence {
            stage.encode(&mut encoder, n as u32);
        }
        let data = finish(&device, &queue, encoder, &[b.reports(), pass.reports()]);
        let mut words = data.as_slice();
        assert_eq!(vertices(&mut words, n)[m], VertexReport::Refused);
        let r = progress(&mut words, n)[m];
        assert_eq!(r.stop, Stop::Failed);
        assert_eq!(r.positions, VertexReport::Refused);
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn fixed_steps_zero_budget_and_replay_publish_once() {
    let (device, queue) = app::device();
    let gpu = Batch::build(&[MeshInput::new(5, &FAN)])
        .unwrap()
        .upload(&device)
        .unwrap();
    let a = gpu
        .positions(&storage(&device, "input", &square(1.)))
        .unwrap();
    let b = gpu
        .positions(&storage(&device, "result", &square(99.)))
        .unwrap();
    let rule = Smoothing::laplacian(0.5);
    let run = |plan, publish: bool| {
        let pass = gpu.relax(&a, &b, plan).unwrap();
        let mut encoder = device.create_command_encoder(&Default::default());
        if publish {
            a.mark_written(&mut encoder);
        }
        pass.encode(&mut encoder);
        let data = finish(
            &device,
            &queue,
            encoder,
            &[pass.values(), pass.reports(), b.reports()],
        );
        let mut words = data.as_slice();
        let rows = take::<Row>(&mut words, 5);
        let r = progress(&mut words, 1)[0];
        assert_eq!(r.positions, vertices(&mut words, 1)[0]);
        (r, rows)
    };
    let (stale, _) = run(rule.steps(1), false);
    assert_eq!(stale.stop, Stop::Failed);
    assert_eq!(stale.positions, VertexReport::Stale);
    for (i, (plan, steps, stop, h)) in [
        (rule.steps(0), 0, Stop::Fixed, 1.),
        (rule.steps(1), 1, Stop::Fixed, 0.5),
        (rule.steps(2), 2, Stop::Fixed, 0.25),
        (rule.steps(3), 3, Stop::Fixed, 0.125),
        (rule.until(0., 0), 0, Stop::Budget { residual: 1. }, 1.),
        (rule.until(1., 0), 0, Stop::Converged { residual: 1. }, 1.),
        (
            Smoothing::laplacian(0.).until(0., 2),
            0,
            Stop::Stalled { residual: 1. },
            1.,
        ),
        (
            Smoothing::laplacian(0.).with_walk_limit(0).steps(2),
            2,
            Stop::Fixed,
            1.,
        ),
        (
            rule.until(0.125, 3),
            3,
            Stop::Converged { residual: 0.125 },
            0.125,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let (r, rows) = run(plan, i == 0);
        assert_eq!((r.steps, r.stop), (steps, stop));
        let VertexReport::Positions(output) = r.positions else {
            panic!("{r:?}")
        };
        assert_eq!(output.generation, i as u32 + 1);
        assert_eq!(rows, square(h));
    }
    // Failing after a success must revoke that result without advancing
    // its generation. The next successful run must use a new stamp.
    let (failed, _) = run(rule.with_walk_limit(3).until(0., 2), false);
    assert_eq!(failed.stop, Stop::Failed);
    assert_eq!(failed.positions, VertexReport::Incomplete { failed: 1 });
    let (r, _) = run(rule.steps(2), false);
    let VertexReport::Positions(p) = r.positions else {
        panic!()
    };
    assert_eq!(p.generation, 10);
    let (r, _) = run(Smoothing::laplacian(1e-12).until(0., 2), false);
    assert_eq!(r.stop, Stop::Stalled { residual: 1. });
    queue.write_buffer(b.reports(), 16, bytemuck::bytes_of(&u32::MAX));
    let (r, _) = run(rule.steps(1), false);
    assert_eq!(r.stop, Stop::Failed);
    assert_eq!(r.positions, VertexReport::Exhausted);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn frozen_locks_and_setup_errors() {
    let (device, queue) = app::device();
    let batch = Batch::build(&[MeshInput::new(5, &FAN)]).unwrap();
    let gpu = batch.upload(&device).unwrap();
    let a = gpu
        .positions(&storage(&device, "input", &square(2.)))
        .unwrap();
    let b = gpu
        .positions(&storage(&device, "result", &square(99.)))
        .unwrap();
    let analysis = gpu
        .analyze(&a, Analysis::crease_angle_degrees(10.))
        .unwrap();
    let rule = Smoothing::laplacian(0.5);
    let plan = rule.freeze_features(&analysis).until(0., 2);
    let pass = gpu.relax(&a, &b, plan).unwrap();
    for ran in [false, true] {
        let mut encoder = device.create_command_encoder(&Default::default());
        a.mark_written(&mut encoder);
        if ran {
            analysis.encode(&mut encoder);
        }
        pass.encode(&mut encoder);
        let data = finish(&device, &queue, encoder, &[pass.values(), pass.reports()]);
        let mut words = data.as_slice();
        let rows = take::<Row>(&mut words, 5);
        let r = progress(&mut words, 1)[0];
        assert_eq!(r.steps, 0);
        if ran {
            assert_eq!(rows, square(2.));
            assert_eq!(r.stop, Stop::Converged { residual: 0. });
        } else {
            assert_eq!(r.stop, Stop::Failed);
            assert_eq!(r.positions, VertexReport::StaleFeatures);
        }
    }
    // Reuse the pass after a topology change and a fresh position
    // publication. Only rerunning the analysis can renew the locks.
    queue.write_buffer(
        gpu.mesh(),
        4 * (mopmesh::workgroup::HEADER_WORDS + 12) as u64,
        &1u32.to_le_bytes(),
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    a.mark_written(&mut encoder);
    pass.encode(&mut encoder);
    let data = finish(&device, &queue, encoder, &[pass.reports()]);
    assert_eq!(
        progress(&mut data.as_slice(), 1)[0].positions,
        VertexReport::StaleFeatures
    );
    for t in [-1., f32::NAN, f32::INFINITY] {
        assert_eq!(
            gpu.relax(&a, &b, rule.until(t, 1)).unwrap_err(),
            SetupError::InvalidTolerance
        );
    }
    assert_eq!(
        gpu.relax(&a, &a, plan).unwrap_err(),
        SetupError::AliasedBuffers
    );
    for flags in [a.values(), a.reports(), b.values(), b.reports(), gpu.mesh()] {
        assert_eq!(
            gpu.relax(&a, &b, rule.lock(flags).steps(1)).unwrap_err(),
            SetupError::AliasedBuffers
        );
    }
    let short = storage(&device, "short", &[0u32; 4]);
    assert!(matches!(
        gpu.relax(&a, &b, rule.lock(&short).steps(1)),
        Err(SetupError::TooShort { .. })
    ));
    let other = batch.upload(&device).unwrap();
    assert_eq!(
        other.relax(&a, &b, plan).unwrap_err(),
        SetupError::WrongBatch
    );
    assert_eq!(
        gpu.relax(&a, &b, Smoothing::laplacian(f32::NAN).steps(1))
            .unwrap_err(),
        SetupError::InvalidFactor
    );
}

// Both interior vertices move in all three axes. At step one the
// largest coordinate residual is 35/144, below 1/4, but the Euclidean
// norm exceeds 1/4. Updating either center in-place spoils the answer.
#[test]
#[ignore = "requires a GPU adapter"]
fn adjacent_free_vertices_test_the_undamped_coordinate_residual() {
    let (device, queue) = app::device();
    let faces: Vec<_> = [0, 1, 2, 4, 5, 6]
        .into_iter()
        .flat_map(|v| [[v, v + 1, v + 5], [v, v + 5, v + 4]])
        .collect();
    let gpu = Batch::build(&[MeshInput::new(12, &faces)])
        .unwrap()
        .upload(&device)
        .unwrap();
    let grid = |left: f32, right: f32| {
        (0..12)
            .map(|v| {
                let z = match v {
                    5 => left,
                    6 => right,
                    _ => 0.,
                };
                [
                    (v % 4) as f32 + z * 0.5,
                    (v / 4) as f32 + z * 0.25,
                    z,
                    v as f32,
                ]
            })
            .collect::<Vec<_>>()
    };
    let a = gpu
        .positions(&storage(&device, "input", &grid(0.5, -0.25)))
        .unwrap();
    let b = gpu
        .positions(&storage(&device, "output", &grid(9., 9.)))
        .unwrap();
    // An f64 scatter of the triangle cross products followed by
    // d - n * dot(d,n)/dot(n,n) gives these two-step positions.
    // Both tangent planes change after the first move.
    let mut tangent = grid(0.5, -0.25);
    tangent[5] = [1.087_257_5, 1.010_190_7, 0.509_087_1, 5.];
    tangent[6] = [1.945_566_5, 1.015_932, -0.255_557_78, 6.];
    for (plan, expected) in [
        (Smoothing::tangential(0.5).steps(2), tangent),
        (Relaxation::taubin(1), grid(1031. / 2880., -851. / 5760.)),
    ] {
        let pass = gpu.relax(&a, &b, plan).unwrap();
        let mut encoder = device.create_command_encoder(&Default::default());
        a.mark_written(&mut encoder);
        pass.encode(&mut encoder);
        let data = finish(&device, &queue, encoder, &[pass.values(), pass.reports()]);
        let mut words = data.as_slice();
        for (&actual, want) in take::<Row>(&mut words, 12).iter().zip(expected) {
            assert_close(actual, want);
        }
        let r = progress(&mut words, 1)[0];
        assert_eq!((r.steps, r.stop), (2, Stop::Fixed));
    }
    for (tolerance, steps, left, right) in [
        (0.25, 1, 11. / 48., -1. / 12.),
        (0.12, 2, 31. / 288., -13. / 576.),
    ] {
        let pass = gpu
            .relax(&a, &b, Smoothing::laplacian(0.5).until(tolerance, 4))
            .unwrap();
        let mut encoder = device.create_command_encoder(&Default::default());
        a.mark_written(&mut encoder);
        pass.encode(&mut encoder);
        let data = finish(&device, &queue, encoder, &[pass.values(), pass.reports()]);
        let mut words = data.as_slice();
        let rows = take::<Row>(&mut words, 12);
        let r = progress(&mut words, 1)[0];
        assert_eq!(r.steps, steps);
        let Stop::Converged { residual } = r.stop else {
            panic!("{r:?}")
        };
        assert!((residual - (left - right / 6.)).abs() < 1e-6);
        for (got, want) in rows
            .into_iter()
            .flatten()
            .zip(grid(left, right).into_iter().flatten())
        {
            assert!((got - want).abs() < 1e-6);
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn frozen_pin_and_last_lane_stride_control_multiple_components() {
    let (device, queue) = app::device();
    // A single mesh with more moving centers than lanes. The largest
    // unlocked residual is in the last row of the last lane stride.
    let mut faces = Vec::new();
    let mut rows = Vec::new();
    for i in 0..70 {
        faces.extend(FAN.map(|f| f.map(|v| 5 * i + v)));
        rows.extend(square(match i {
            0 => 1.,
            69 => 0.5,
            _ => 0.125,
        }));
    }
    let batch = Batch::build(&[MeshInput::new(rows.len() as u32, &faces)]).unwrap();
    let gpu = batch.upload(&device).unwrap();
    let a = gpu.positions(&storage(&device, "input", &rows)).unwrap();
    let b = gpu.positions(&storage(&device, "output", &rows)).unwrap();
    let mut flags = vec![0u32; rows.len()];
    flags[4] = 1;
    let locks = storage(&device, "motion locks", &flags);
    let frozen = gpu
        .analyze(&a, Analysis::crease_angle_degrees(180.).lock(&locks))
        .unwrap();
    let rule = Smoothing::laplacian(0.5).freeze_features(&frozen);
    let pass = gpu.relax(&a, &b, rule.until(0.0625, 4)).unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    a.mark_written(&mut encoder);
    frozen.encode(&mut encoder);
    pass.encode(&mut encoder);
    let data = finish(&device, &queue, encoder, &[pass.reports(), pass.values()]);
    let mut words = data.as_slice();
    let r = progress(&mut words, 1)[0];
    assert_eq!((r.steps, r.stop), (3, Stop::Converged { residual: 0.0625 }));
    for row in rows.iter_mut().skip(5) {
        row[2] *= 0.125;
    }
    assert_eq!(take::<Row>(&mut words, rows.len()), rows);
}

fn assert_close(actual: Row, expected: Row) {
    assert_eq!(actual[3], expected[3]);
    for (a, b) in actual.into_iter().zip(expected) {
        assert!(
            (a - b).abs() < 2e-6,
            "got {actual:?}, expected {expected:?}"
        );
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn tangent_planes_control_motion_degeneracy_and_residuals() {
    let (device, queue) = app::device();
    let fan = MeshInput::new(5, &FAN);
    let gpu = Batch::build(&[fan, fan, fan, fan, fan, MeshInput::new(5, &[])])
        .unwrap()
        .upload(&device)
        .unwrap();
    // Tilt the boundary into z = x. The center's projection onto the
    // normal line is (-1/4, 0, 1/4), independent of its motion in plane.
    let mut tilted = square(0.);
    for [x, _, z, _] in &mut tilted {
        *z = *x;
    }
    tilted[4] = [0.5, 0.25, 1., 17.];
    let line = square(0.).map(|[x, _, _, w]| [x, 0., 0., w]);
    let input = [square(1.), tilted, line, tilted, line, tilted].concat();
    let a = gpu.positions(&storage(&device, "source", &input)).unwrap();
    let b = gpu
        .positions(&storage(&device, "destination", &[[99f32; 4]; 30]))
        .unwrap();
    let mut flags = [0u32; 30];
    flags[19] = 1;
    flags[24] = 3;
    let flags = storage(&device, "flags", &flags);
    let rule = Smoothing::tangential(0.5).lock(&flags);
    let limit = storage(&device, "limit", &[4u32]);
    let module = read_shader::read_shader(&device, "workgroup_smooth");
    let custom = Kernel::new(
        &device,
        &module,
        "slide",
        Some(WorkgroupConfig::linear(3).with_scratch_words(3)),
    )
    .bind(&[
        (0, gpu.mesh()),
        (1, a.values()),
        (2, a.reports()),
        (3, b.values()),
        (4, b.reports()),
        (5, &limit),
        (6, &flags),
    ]);
    let step = gpu.smooth(&a, &b, rule).unwrap();
    let frozen = gpu
        .analyze(&a, Analysis::crease_angle_degrees(180.).lock(&flags))
        .unwrap();
    let pin = gpu.smooth(&a, &b, rule.freeze_features(&frozen)).unwrap();
    let bounded = gpu.relax(&a, &b, rule.until(0.2, 5)).unwrap();
    let normals = gpu.vertex_normals(&b).unwrap();
    for name in ["rust", "slide", "frozen", "until"] {
        let mut encoder = device.create_command_encoder(&Default::default());
        a.mark_written(&mut encoder);
        match name {
            "rust" => step.encode(&mut encoder),
            "slide" => custom.encode(&mut encoder, 6),
            "frozen" => {
                frozen.encode(&mut encoder);
                pin.encode(&mut encoder);
            }
            _ => bounded.encode(&mut encoder),
        }
        normals.encode(&mut encoder);
        let data = finish(
            &device,
            &queue,
            encoder,
            &[
                a.values(),
                b.values(),
                b.reports(),
                normals.reports(),
                bounded.reports(),
            ],
        );
        let mut words = data.as_slice();
        assert_eq!(take::<Row>(&mut words, input.len()), input);
        let rows = take::<Row>(&mut words, input.len());
        let result = vertices(&mut words, 6);
        let normal = vertices(&mut words, 6);
        let reports = (name == "until").then(|| progress(&mut words, 6));
        for m in 0..6 {
            if m == 2 && name != "frozen" {
                // A free vertex with a vanishing normal must not be
                // reported as converged, even at the neighbor mean.
                assert_eq!(result[m], VertexReport::Incomplete { failed: 1 });
                assert_eq!(normal[m], VertexReport::Stale);
                if let Some(r) = &reports {
                    assert_eq!(r[m].stop, Stop::Failed);
                    assert_eq!(r[m].steps, 0);
                }
                continue;
            }
            assert!(result[m].normals_match(normal[m]), "{name} mesh {m}");
            let base = m * 5;
            assert_eq!(rows[base..base + 4], input[base..base + 4]);
            if m == 1 {
                let expected = if reports.is_some() {
                    [-0.0625, 0.0625, 0.4375, 17.]
                } else {
                    [0.125, 0.125, 0.625, 17.]
                };
                assert_close(rows[base + 4], expected);
            } else {
                assert_eq!(rows[base + 4], input[base + 4]);
            }
            if let Some(r) = &reports {
                assert!(r[m].matches(result[m]));
                let Stop::Converged { residual } = r[m].stop else {
                    panic!("{:?}", r[m])
                };
                assert_eq!(r[m].steps, if m == 1 { 2 } else { 0 });
                let expected = if m == 1 { 0.1875 } else { 0. };
                assert!((residual - expected).abs() < 2e-6);
            }
        }
    }
    let copy = Smoothing::tangential(0.).lock(&flags);
    for (plan, fixed) in [(copy.steps(1), true), (copy.until(0.1, 0), false)] {
        let job = gpu.relax(&a, &b, plan).unwrap();
        let mut encoder = device.create_command_encoder(&Default::default());
        job.encode(&mut encoder);
        let data = finish(&device, &queue, encoder, &[job.reports(), b.values()]);
        let mut words = data.as_slice();
        let results = progress(&mut words, 6);
        if fixed {
            assert!(results.iter().all(|r| r.stop == Stop::Fixed));
            assert_eq!(take::<Row>(&mut words, input.len()), input);
        } else {
            let Stop::Budget { residual } = results[1].stop else {
                panic!("{:?}", results[1])
            };
            assert!((residual - 0.75).abs() < 2e-6);
            assert_eq!(results[2].positions, VertexReport::Incomplete { failed: 1 });
        }
    }
    for invalid in [-0.5, 1.1, f32::NAN, f32::INFINITY] {
        let rule = Smoothing::tangential(invalid);
        assert_eq!(
            gpu.smooth(&a, &b, rule).unwrap_err(),
            SetupError::InvalidFactor
        );
        assert_eq!(
            gpu.relax(&a, &b, rule.steps(2)).unwrap_err(),
            SetupError::InvalidFactor
        );
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn taubin_publishes_only_complete_pairs_with_live_constraints() {
    let (device, queue) = app::device();
    let gpu = Batch::build(&[MeshInput::new(5, &FAN); 6])
        .unwrap()
        .upload(&device)
        .unwrap();
    let input = square(1.).repeat(6);
    let a = gpu.positions(&storage(&device, "source", &input)).unwrap();
    let b = gpu
        .positions(&storage(&device, "destination", &input))
        .unwrap();
    let mut flags = [0u32; 30];
    flags[19] = 1;
    let locks = storage(&device, "locks", &flags);
    let mask = gpu
        .analyze(&a, Analysis::crease_angle_degrees(180.).lock(&locks))
        .unwrap();
    let plan = Relaxation::taubin(2).lock(&locks);
    let pass = gpu.relax(&a, &b, plan).unwrap();
    let frozen = gpu.relax(&a, &b, plan.freeze_features(&mask)).unwrap();
    let zero = gpu.relax(&a, &b, Relaxation::taubin(0)).unwrap();
    let short = gpu.relax(&a, &b, plan.with_walk_limit(3)).unwrap();

    let module = read_shader::read_shader(&device, "workgroup_relax");
    let kernel = |name| {
        Kernel::new(
            &device,
            &module,
            name,
            Some(WorkgroupConfig::linear(3).with_scratch_words(3)),
        )
    };
    let odd = storage(&device, "odd", &input);
    // Zero, one, two, pinned, overflow and a missing count.
    let pairs = storage(&device, "pairs", &[0u32, 1, 2, 2, 1 << 31]);
    let init = kernel("start_pairs").bind(&[
        (0, gpu.mesh()),
        (1, a.values()),
        (2, a.reports()),
        (3, b.values()),
        (4, b.reports()),
        (5, pass.reports()),
        (10, &pairs),
    ]);
    let advance = kernel("paired_step");
    let step = |from, to, parity: u32| {
        advance.bind(&[
            (0, gpu.mesh()),
            (1, from),
            (3, to),
            (5, pass.reports()),
            (6, &locks),
            (7, &storage(&device, "parity", &[parity])),
            (10, &pairs),
        ])
    };
    let forward = step(b.values(), &odd, 0);
    let back = step(&odd, b.values(), 1);
    let gather = kernel("finish").bind(&[
        (0, gpu.mesh()),
        (1, &odd),
        (3, b.values()),
        (4, b.reports()),
        (5, pass.reports()),
    ]);

    for name in [
        "zero",
        "rust",
        "short",
        "frozen",
        "custom",
        "interrupted",
        "custom",
    ] {
        let mut encoder = device.create_command_encoder(&Default::default());
        a.mark_written(&mut encoder);
        let job = match name {
            "zero" => &zero,
            "short" => &short,
            "frozen" => {
                mask.encode(&mut encoder);
                &frozen
            }
            _ => &pass,
        };
        let custom = matches!(name, "custom" | "interrupted");
        if custom {
            init.encode(&mut encoder, 6);
            for stage in [&forward, &back, &forward] {
                stage.encode(&mut encoder, 6);
            }
            if name == "custom" {
                back.encode(&mut encoder, 6);
            }
            gather.encode(&mut encoder, 6);
        } else {
            job.encode(&mut encoder);
        }
        let data = finish(
            &device,
            &queue,
            encoder,
            &[a.values(), b.values(), b.reports(), job.reports()],
        );
        let mut words = data.as_slice();
        assert_eq!(take::<Row>(&mut words, input.len()), input);
        let output = take::<Row>(&mut words, input.len());
        let results = vertices(&mut words, 6);
        let reports = progress(&mut words, 6);
        for m in 0..6 {
            let r = reports[m];
            assert_eq!(r.positions, results[m]);
            if custom && (m >= 4 || (name == "interrupted" && (2..4).contains(&m))) {
                assert_eq!(r.stop, Stop::Failed);
                assert_eq!(r.positions, VertexReport::Refused);
                continue;
            }
            if name == "short" && m != 3 {
                assert_eq!(r.stop, Stop::Failed);
                assert_eq!(r.positions, VertexReport::Incomplete { failed: 1 });
                continue;
            }
            let count = if name == "zero" {
                0
            } else if custom {
                m.min(2) as u32
            } else {
                2
            };
            assert_eq!(r.stop, Stop::Fixed, "{name} mesh {m}");
            assert_eq!(r.steps, 2 * count);
            assert!(r.matches(results[m]));
            let h = if m == 3 {
                1.
            } else {
                0.765f32.powi(count as i32)
            };
            for (&got, want) in output[m * 5..m * 5 + 5].iter().zip(square(h)) {
                assert_close(got, want);
            }
        }
    }
}

// On this periodic triangulation each vertex has two neighbors in the
// same ring and two on each adjacent ring. Two independent frequencies
// have closed-form gains, including slight low-frequency amplification.
#[test]
#[ignore = "requires a GPU adapter"]
fn taubin_recomputes_neighbors_on_a_closed_surface() {
    use std::f64::consts::TAU;
    const N: usize = 16;
    let id = |i: usize, j: usize| ((j % N) * N + i % N) as u32;
    let angle = |j| TAU * j as f64 / N as f64;
    let gain = |theta: f64| {
        let k = (2. / 3.) * (1. - theta.cos());
        ((1. - 0.5 * k) * (1. + 0.53 * k)).powi(4)
    };
    let low = gain(angle(1));
    let high = gain(angle(N / 2));
    assert!(low > 1.003 && high < 0.11);

    let mut faces = vec![];
    let mut input = vec![];
    let mut expected = vec![];
    for j in 0..N {
        let (z, c) = angle(j).sin_cos();
        let ripple = if j % 2 == 0 { 0.125 } else { -0.125 };
        for i in 0..N {
            let (y, x) = angle(i).sin_cos();
            input.push([
                ((3. + c) * x) as f32,
                ((3. + c) * y) as f32,
                (z + ripple) as f32,
                i as f32,
            ]);
            expected.push(z * low + ripple * high);
            let [a, b, c, d] = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
            faces.extend([[a, b, c], [a, c, d]]);
        }
    }
    let (device, queue) = app::device();
    let gpu = Batch::build(&[MeshInput::new(input.len() as u32, &faces)])
        .unwrap()
        .upload(&device)
        .unwrap();
    let a = gpu.positions(&storage(&device, "source", &input)).unwrap();
    let b = gpu
        .positions(&storage(&device, "destination", &input))
        .unwrap();
    let job = gpu.relax(&a, &b, Relaxation::taubin(4)).unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    a.mark_written(&mut encoder);
    job.encode(&mut encoder);
    let data = finish(&device, &queue, encoder, &[job.reports(), b.values()]);
    let mut words = data.as_slice();
    let r = progress(&mut words, 1)[0];
    assert_eq!((r.steps, r.stop), (8, Stop::Fixed));
    for (row, z) in take::<Row>(&mut words, input.len()).iter().zip(expected) {
        assert!((f64::from(row[2]) - z).abs() < 2e-6, "{row:?} vs {z}");
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn sub_ulp_motion_at_large_coordinates_stalls_instead_of_converging() {
    let (device, queue) = app::device();
    let gpu = Batch::build(&[MeshInput::new(5, &FAN)])
        .unwrap()
        .upload(&device)
        .unwrap();
    let x = 1_048_584.;
    let input: [Row; 5] = [
        [x - 2., -2., 0., 1.],
        [x + 2.125, -2., 0., 2.],
        [x + 2., 2., 0., 3.],
        [x - 2., 2., 0., 4.],
        [x, 0., 0., 5.],
    ];
    let a = gpu.positions(&storage(&device, "source", &input)).unwrap();
    let b = gpu
        .positions(&storage(&device, "destination", &input))
        .unwrap();
    for rule in [Smoothing::tangential(0.5), Smoothing::laplacian(0.5)] {
        let job = gpu.relax(&a, &b, rule.until(0.01, 2)).unwrap();
        let mut encoder = device.create_command_encoder(&Default::default());
        a.mark_written(&mut encoder);
        job.encode(&mut encoder);
        let data = finish(&device, &queue, encoder, &[job.reports(), b.values()]);
        let mut words = data.as_slice();
        let r = progress(&mut words, 1)[0];
        let Stop::Stalled { residual } = r.stop else {
            panic!("{rule:?}: {r:?}")
        };
        assert_eq!(r.steps, 0);
        assert!((residual - 0.03125).abs() < 1e-6);
        assert_eq!(take::<Row>(&mut words, 5), input);
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn full_laplacian_reaches_the_neighbor_plane_even_for_a_distant_center() {
    let (device, queue) = app::device();
    let gpu = Batch::build(&[MeshInput::new(5, &FAN)])
        .unwrap()
        .upload(&device)
        .unwrap();
    let mut input = square(67_108_864.);
    for p in &mut input[..4] {
        p[2] = 1.;
    }
    let a = gpu.positions(&storage(&device, "source", &input)).unwrap();
    let b = gpu
        .positions(&storage(&device, "destination", &input))
        .unwrap();
    let rule = Smoothing::laplacian(1.);
    let job = gpu.relax(&a, &b, rule.until(0., 1)).unwrap();
    let step = gpu.smooth(&a, &b, rule).unwrap();
    input[4][2] = 1.;
    for bounded in [false, true] {
        let mut encoder = device.create_command_encoder(&Default::default());
        a.mark_written(&mut encoder);
        if bounded {
            job.encode(&mut encoder);
        } else {
            step.encode(&mut encoder);
        }
        let data = finish(
            &device,
            &queue,
            encoder,
            &[b.values(), b.reports(), job.reports()],
        );
        let mut words = data.as_slice();
        assert_eq!(take::<Row>(&mut words, 5), input);
        assert!(matches!(
            vertices(&mut words, 1)[0],
            VertexReport::Positions(_)
        ));
        if bounded {
            let r = progress(&mut words, 1)[0];
            assert_eq!((r.steps, r.stop), (1, Stop::Converged { residual: 0. }));
        }
    }
}
