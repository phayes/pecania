//! Capture, edit, relax, project and check both sides of the surface
//! without an intervening readback. Keep the private results for inspection.
use super::{
    super::{ROOM, Stop},
    Batch, Case, INVALID, Kernel, Mesh, MeshInput, Reference, WorkgroupConfig, app, closed, edge,
    square, storage, take, trial, wgpu,
};

use mopmesh::workgroup::{DESC_WORDS, HEADER_WORDS};

const ACCEPTED: u32 = 3;
const STATIONARY: u32 = 4;
const NO_TRIAL: u32 = 5;
const BAD_REFERENCE: u32 = 6;
const SHORTAGE: u32 = 7;
const STALE: u32 = 8;
const UNSAFE: u32 = 9;
const DEVIATION: u32 = 10;
const LIMIT: u32 = 11;
const BAD_TOLERANCE: u32 = 12;

#[derive(Clone)]
struct Probe {
    case: Case,
    tolerance: Option<f32>,
    capture: u32,
    limit: u32,
    stop: Option<u32>,
    outcome: Option<(u32, u32)>,
    exact: bool,
}

impl Probe {
    fn expect(mut self, status: u32, attempts: u32) -> Self {
        self.outcome = Some((status, attempts));
        self
    }

    fn unchanged(mut self) -> Self {
        self.exact = true;
        self.expect(STATIONARY, 1)
    }
}

fn checked(case: Case, tolerance: f32) -> Probe {
    Probe {
        case,
        tolerance: Some(tolerance),
        capture: 100,
        limit: 100,
        stop: None,
        outcome: None,
        exact: false,
    }
}

fn probes() -> Vec<Probe> {
    let mut apex = Case::new(closed(), 1.5);
    apex.pins = vec![0, 1, 2, 3, 5];
    let mut coarse = Case::new(closed(), 1.);
    coarse.pins = vec![1];
    let mut diagonal = Case::new(square(), 1.);
    diagonal.segments.push(edge(0, 3));
    let base = checked(Case::new(square(), 1.), 0.001);
    let mut out = vec![
        checked(trial::split_then_move(), 0.001),
        checked(trial::folded(), 0.001),
        checked(diagonal, 0.001),
        base.clone(),
        Probe {
            tolerance: None,
            ..checked(coarse.clone(), 1.)
        },
        checked(coarse, 0.01).expect(ACCEPTED, 3),
        checked(apex.clone(), 1.).expect(ACCEPTED, 1),
        checked(apex.clone(), 0.04).expect(ACCEPTED, 2),
        checked(apex, 1e-5).expect(DEVIATION, 3),
    ];
    for delta in [0., 1e-6] {
        let fan = Mesh::new(
            &[
                [0., 0., 1.],
                [-1., -1., delta],
                [1., 1., 0.],
                [-1., 1., 0.],
                [1., -1., 0.],
            ],
            &[[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]],
        );
        out.push(checked(Case::new(fan, 2.), 1.).expect(UNSAFE, 1));
    }
    // Computing midpoints in world coordinates would round the z
    // component off the tilted face even though nothing has moved.
    let b = 2f64.powi(23);
    out.push(
        checked(
            Case::new(
                Mesh::new(&[[0., 0., b], [2., 0., b + 1.], [0., 2., b]], &[[0, 1, 2]]),
                1.,
            ),
            0.01,
        )
        .unchanged(),
    );
    // The diagonal splits exactly at (1,1,b+1). Sampling the new
    // half-edges still requires fractional z offsets from that point.
    out.push(
        checked(
            Case::new(
                Mesh::new(
                    &[[0., 0., b], [2., 0., b + 2.], [0., 2., b], [2., 2., b + 2.]],
                    &square().triangles(),
                ),
                2.,
            ),
            0.01,
        )
        .expect(ACCEPTED, 1),
    );
    // Directed one-ulp steps still count. At x=2^23 the middle
    // vertex must move from x+6 to x+5, and can move again.
    for (x, side, dx, y, h, status) in [
        (1024., 1., 0.5, 0.5, 1., STATIONARY),
        (1024., 1., 0.5 + 1. / 4096., 0.5, 1., ACCEPTED),
        (1024., 1., 0.5 + 1. / 4096., 0.501, 1., ACCEPTED),
        (b, 8., 6., 4., 6., ACCEPTED),
    ] {
        let ring = Mesh::new(
            &[
                [x, 0., 0.],
                [x + side, 0., 0.],
                [x + side, side, 0.],
                [x, side, 0.],
                [x + dx, y, 0.],
            ],
            &[[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
        );
        out.push(checked(Case::new(ring, h), 0.001).expect(status, 1));
    }
    // Even when squared distances underflow, a sample on the second
    // sheet should find itself instead of tying with the first.
    out.push(
        checked(
            Case::new(
                Mesh::new(
                    &[
                        [0., 0., 0.],
                        [1., 0., 0.],
                        [0., 1., 0.],
                        [0., 0., 1e-24],
                        [1., 0., 1e-24],
                        [0., 1., 1e-24],
                    ],
                    &[[0, 1, 2], [3, 4, 5]],
                ),
                1.,
            ),
            1e-25,
        )
        .unchanged(),
    );
    // The capture and the trial have independent face budgets.
    out.extend([
        Probe {
            capture: 1,
            stop: Some(BAD_REFERENCE),
            ..base.clone()
        },
        Probe {
            limit: 3,
            stop: Some(LIMIT),
            ..base.clone()
        },
        Probe {
            case: super::fixtures().swap_remove(4), // four original faces, two in the trial
            limit: 3,
            stop: Some(LIMIT),
            ..base.clone()
        },
        Probe {
            tolerance: Some(f32::NAN),
            stop: Some(BAD_TOLERANCE),
            ..base.clone()
        },
        Probe {
            tolerance: Some(0.),
            stop: Some(BAD_TOLERANCE),
            ..base.clone()
        },
        Probe {
            case: Case::new(square(), 0.),
            stop: Some(NO_TRIAL),
            ..base.clone()
        },
        base,
    ]);
    out
}

fn module(device: &wgpu::Device, name: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(name),
        source: wgpu::ShaderSource::Wgsl(
            app::shader_from(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/shaders"), name).into(),
        ),
    })
}

#[test]
#[ignore = "requires a GPU adapter"]
fn evaluate_private_trials_against_immutable_faces_before_publication() {
    let probes = probes();
    let n = probes.len();
    let faces: Vec<_> = probes.iter().map(|p| p.case.mesh.triangles()).collect();
    let inputs: Vec<_> = probes
        .iter()
        .zip(&faces)
        .map(|(p, ts)| MeshInput::new(p.case.mesh.points.len() as u32, ts).with_spare(trial::SPARE))
        .collect();
    let batch = Batch::build(&inputs).unwrap();
    let sizes = batch.layout().sizes();
    let mut points = vec![[f32::NAN; 4]; sizes.rows.vertices as usize];
    let mut ids = vec![INVALID; points.len()];
    let mut pins = vec![INVALID; points.len()];
    let mut segments = vec![INVALID; sizes.rows.edges as usize];
    let mut charts = vec![INVALID; sizes.rows.faces as usize];
    let mut stamps = vec![];
    let mut requests = vec![];
    let mut options = vec![];
    for (m, (d, p)) in batch.layout().meshes().iter().zip(&probes).enumerate() {
        let c = &p.case;
        for (&v, &point) in &c.mesh.points {
            let row = (d.vertex_base + v) as usize;
            let [x, y, z] = point.map(|x| x as f32);
            points[row] = [x, y, z, 7. + v as f32];
            ids[row] = v;
            pins[row] = u32::from(c.pins.contains(&v));
        }
        for (e, &[a, b]) in batch.mesh(m).unwrap().edges().iter().enumerate() {
            segments[d.edge_base as usize + e] = u32::from(c.segments.contains(&edge(a, b)));
        }
        for (f, row) in c.mesh.faces.iter().enumerate() {
            charts[d.face_base as usize + f] = row.chart;
        }
        stamps.push([1, d.revision, d.vertex_count, 7, 1, 0]);
        requests.push([c.h.to_bits(), d.revision, d.vertex_count, 0]);
        options.push([
            p.capture,
            p.limit,
            p.tolerance.unwrap_or(0.).to_bits(),
            u32::from(p.tolerance.is_some()),
        ]);
    }
    let (device, queue) = app::device();
    let topology = module(&device, "flat_remesh_trial");
    let motion = module(&device, "flat_remesh_motion");
    let groups = n as u32;
    let source = storage(&device, "source stamps", &stamps);
    let input = storage(&device, "requests", &requests);
    let rules = storage(&device, "motion settings", &options);
    for (lanes, short) in [(3, false), (64, false), (3, true)] {
        let config = WorkgroupConfig::linear(lanes).with_scratch_words(lanes);
        let op = |name: &str| Kernel::new(&device, &topology, name, Some(config));
        let mv = |name: &str| Kernel::new(&device, &motion, name, Some(config));
        let mesh = storage(&device, "topology", batch.words());
        let trials = storage(&device, "trials", &vec![[0u32; 14]; n]);
        let claims = storage(&device, "claims", &vec![0u32; sizes.claim_words as usize]);
        let pos = storage(&device, "working positions", &points);
        let origin = storage(&device, "stable IDs", &ids);
        let locks = storage(&device, "pins", &pins);
        let marks = storage(&device, "segments", &segments);
        let materials = storage(&device, "charts", &charts);
        let triangles = vec![[0u32; 16]; charts.len()];
        let original = storage(&device, "original faces", &triangles);
        let reports = storage(&device, "capture stamps", &vec![[0u32; 11]; n]);
        let moved = storage(
            &device,
            "candidate positions",
            &vec![[f32::NAN; 4]; points.len()],
        );
        let prepared = storage(&device, "candidate faces", &triangles);
        let decisions = storage(&device, "motion results", &vec![[0u32; 16]; n]);
        let capture = mv("capture").bind(&[
            (0, &mesh),
            (1, &pos),
            (10, &rules),
            (11, &original),
            (12, &reports),
            (13, &source),
        ]);
        let [init, choose, edit] = trial::bind(
            op,
            [
                &mesh, &trials, &claims, &pos, &origin, &locks, &marks, &materials, &input,
            ],
        );
        let start = mv("begin").bind(&[(4, &reports), (7, &decisions), (8, &trials), (10, &rules)]);
        let step = if short {
            Kernel::new(
                &device,
                &motion,
                "relax",
                Some(config.with_scratch_words(lanes - 1)),
            )
        } else {
            mv("relax")
        };
        let relax = step.bind(&[
            (0, &mesh),
            (1, &pos),
            (2, &locks),
            (3, &original),
            (4, &reports),
            (5, &moved),
            (6, &prepared),
            (7, &decisions),
        ]);
        let assess = mv("assess").bind(&[
            (3, &original),
            (4, &reports),
            (7, &decisions),
            (9, &prepared),
        ]);
        let mut encoder = device.create_command_encoder(&Default::default());
        capture.encode(&mut encoder, groups);
        init.encode(&mut encoder, groups);
        for _ in 0..3 {
            choose.encode(&mut encoder, groups);
            edit.encode(&mut encoder, groups);
        }
        start.encode(&mut encoder, groups);
        // Three attempts and an extra replay. Terminal slots stay inert.
        for _ in 0..4 {
            relax.encode(&mut encoder, groups);
            assess.encode(&mut encoder, groups);
        }
        let raw = app::finish(
            &device,
            &queue,
            encoder,
            &[&mesh, &origin, &decisions, &moved, &pos],
        );
        let mut words = raw.as_slice();
        let out = Batch::from_words(take(&mut words, batch.words().len())).unwrap();
        let labels = take::<u32>(&mut words, points.len());
        let progress = take::<[u32; 16]>(&mut words, n);
        let result = take::<[f32; 4]>(&mut words, points.len());
        let post_edit = take::<[f32; 4]>(&mut words, points.len());
        assert!(words.is_empty());
        for (m, (p, d)) in probes.iter().zip(out.layout().meshes()).enumerate() {
            let r = progress[m];
            if let Some(stop) = p.stop {
                assert_eq!([r[0], r[1]], [stop, 0], "preflight mesh {m}");
                continue;
            }
            if short {
                assert_eq!(r[0], SHORTAGE);
                continue;
            }
            let c = &p.case;
            let reference = Reference::new(c.mesh.clone(), &c.pins, &c.segments).unwrap();
            let expected = reference
                .run_checked(c.h.into(), ROOM, 1, p.tolerance.map(f64::from))
                .unwrap();
            let status = match expected.stop {
                Stop::Stationary => STATIONARY,
                Stop::Budget => ACCEPTED,
                Stop::UnsafeProjection => UNSAFE,
                Stop::Deviation => DEVIATION,
                Stop::NeedCapacity(_) => panic!("unexpected capacity refusal"),
            };
            let values = r[11..15]
                .iter()
                .map(|&x| f32::from_bits(x))
                .collect::<Vec<_>>();
            if lanes == 3 {
                eprintln!(
                    "mesh {m} status {} attempts {}, factor/motion/errors {values:?}",
                    r[0], r[1]
                );
            }
            assert_eq!(r[0], status, "mesh {m} at {lanes} lanes, {r:?}");
            assert_eq!(r[2], d.revision);
            assert!((1..=3).contains(&r[1]));
            if let Some(expected) = p.outcome {
                assert_eq!((status, r[1]), expected, "mesh {m}");
                assert_eq!(values[0], [0., 0.5, 0.25, 0.][r[1] as usize]);
            }
            if p.exact {
                assert_eq!(values[1..], [0.; 3], "mesh {m}");
            }
            let (before, _) = reference.trial(c.h.into(), ROOM).unwrap();
            for v in 0..d.vertex_count {
                let row = (d.vertex_base + v) as usize;
                let id = labels[row];
                assert_eq!(
                    post_edit[row][..3],
                    before.points[&id].map(|x| x as f32),
                    "post-edit position for mesh {m} vertex {id}"
                );
                if reference.pinned(id) {
                    assert_eq!(post_edit[row], result[row]);
                }
            }
            if expected.steps == 0 {
                continue;
            }
            assert_eq!(d.vertex_count, expected.mesh.counts().vertices);
            for v in 0..d.vertex_count {
                let row = (d.vertex_base + v) as usize;
                let id = labels[row];
                let point = expected.mesh.points[&id];
                let got = result[row];
                for k in 0..3 {
                    assert!(
                        (f64::from(got[k]) - point[k]).abs() < 1e-5,
                        "mesh {m} id {id}: {got:?} vs {point:?}"
                    );
                }
                let w = if c.mesh.points.contains_key(&id) {
                    7. + id as f32
                } else {
                    0.
                };
                assert_eq!(got[3], w);
                if reference.pinned(id) {
                    assert_eq!(got[..3], point.map(|x| x as f32));
                }
            }
            if p.tolerance.is_some() {
                for (a, b) in [
                    (values[2], expected.after.max_distance),
                    (values[3], expected.after.reverse_distance),
                ] {
                    assert!((f64::from(a) - b).abs() < 1e-5, "mesh {m} error {a} vs {b}");
                }
            }
        }
        if lanes != 3 || short {
            continue;
        }

        // Reuse the same slots after a successful run. Change only the
        // final mesh's bindings, topology revision or source generation.
        let last = n - 1;
        assert_eq!(progress[last][0], ACCEPTED);
        let status = |encoder| {
            let raw = app::finish(&device, &queue, encoder, &[&decisions]);
            take::<[u32; 16]>(&mut raw.as_slice(), n)
        };
        let assess_short = Kernel::new(
            &device,
            &motion,
            "assess",
            Some(config.with_scratch_words(lanes - 1)),
        )
        .bind(&[
            (3, &original),
            (4, &reports),
            (7, &decisions),
            (9, &prepared),
        ]);
        let mut encoder = device.create_command_encoder(&Default::default());
        start.encode(&mut encoder, groups);
        relax.encode(&mut encoder, groups);
        assess_short.encode(&mut encoder, groups);
        let refused = status(encoder);
        assert_eq!(refused[last][..2], [SHORTAGE, 1]);
        for (m, p) in probes.iter().enumerate() {
            if p.tolerance.is_none() {
                assert_eq!(refused[m], progress[m]);
            }
        }

        let revision = out.layout().meshes()[last].revision;
        let change = |buf: &wgpu::Buffer, word: usize, value: u32| {
            queue.write_buffer(buf, (word * 4) as u64, bytemuck::bytes_of(&value));
        };
        for (buf, word, value, after_relax) in [
            (
                &mesh,
                HEADER_WORDS + DESC_WORDS * last + 12,
                revision,
                false,
            ),
            (&reports, 11 * last + 9, 1, false),
            (&reports, 11 * last + 9, 1, true),
        ] {
            let mut encoder = device.create_command_encoder(&Default::default());
            start.encode(&mut encoder, groups);
            if after_relax {
                relax.encode(&mut encoder, groups);
            }
            queue.submit([encoder.finish()]);
            change(buf, word, value + 1);
            let mut encoder = device.create_command_encoder(&Default::default());
            if !after_relax {
                relax.encode(&mut encoder, groups);
            }
            assess.encode(&mut encoder, groups);
            let refused = status(encoder);
            assert_eq!(refused[last][..2], [STALE, u32::from(after_relax)]);
            change(buf, word, value);
        }

        // A missing request must clear a previous valid result.
        let truncated = storage(&device, "short options", &options[..last]);
        let mut encoder = device.create_command_encoder(&Default::default());
        start.encode(&mut encoder, groups);
        relax.encode(&mut encoder, groups);
        assess.encode(&mut encoder, groups);
        assert_eq!(status(encoder)[last][0], ACCEPTED);
        let mut encoder = device.create_command_encoder(&Default::default());
        mv("begin")
            .bind(&[
                (4, &reports),
                (7, &decisions),
                (8, &trials),
                (10, &truncated),
            ])
            .encode(&mut encoder, groups);
        relax.encode(&mut encoder, groups);
        assess.encode(&mut encoder, groups);
        mv("capture")
            .bind(&[
                (0, &mesh),
                (1, &pos),
                (10, &truncated),
                (11, &original),
                (12, &reports),
                (13, &source),
            ])
            .encode(&mut encoder, groups);
        let raw = app::finish(&device, &queue, encoder, &[&decisions, &reports]);
        let mut words = raw.as_slice();
        assert_eq!(take::<[u32; 16]>(&mut words, n)[last][..2], [SHORTAGE, 0]);
        assert_eq!(take::<[u32; 11]>(&mut words, n)[last], [0; 11]);

        // Isolate the distance pass. Two parallel reference sheets also
        // appear in the candidate, plus a smaller face above both. Its
        // samples have exact planar projections. Both squared distances
        // round to zero but the nearer sheet is the second, not the first.
        let z = 2.0_f32.powi(-80);
        let face = |z: f32, side: f32, unit: f32| {
            let mut row = [0.0; 16];
            row[2] = z;
            row[3] = unit;
            row[4] = side;
            row[6] = z;
            row[7] = f32::from_bits(1); // HIT
            row[9] = side;
            row[10] = z;
            row[14] = (side / unit).powi(2);
            row
        };
        let faces = [face(0., 8., 8.), face(z, 8., 8.), face(1.25 * z, 3., 2.)];
        queue.write_buffer(&original, 0, bytemuck::cast_slice(&faces[..2]));
        queue.write_buffer(&prepared, 0, bytemuck::cast_slice(&faces));
        let stamp = [1u32, 0, 2, 4, 2, 1, 0, 6, 7, 1, 0];
        queue.write_buffer(&reports, 0, bytemuck::cast_slice(&stamp));
        let check = [
            2u32,
            1,
            0,
            1,
            7,
            1,
            0,
            3,
            (0.5 * z).to_bits(),
            4,
            1f32.to_bits(),
            0.5f32.to_bits(),
            0,
            0,
            0,
            0,
        ];
        queue.write_buffer(&decisions, 0, bytemuck::cast_slice(&check));
        let mut encoder = device.create_command_encoder(&Default::default());
        assess.encode(&mut encoder, 1u32);
        let measured = status(encoder)[0];
        assert_eq!(measured[0], ACCEPTED);
        assert_eq!(measured[13..15], [(z * 0.25).to_bits(), 0]);
    }
}
