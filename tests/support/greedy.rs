//! Exercise serial and concurrent edits in a single workgroup. A single submission
//! includes strict validation at both ends, diagnostics and all edits.
use super::{
    ROAD, asymmetric,
    decimate::{Face, Outcome, Stop, Surface},
    disconnected, road_surface, seamed, sphere,
};
use mopmesh::{
    wgpu,
    workgroup::{
        Batch, Counts, INVALID, MeshInput, ValidationReport, ValidationRules,
        gpu::{GpuBatch, Validator},
    },
};
use std::collections::{BTreeMap, BTreeSet};
use workgroup::config::WorkgroupConfig;
#[path = "../../examples/support/workgroup.rs"]
#[allow(dead_code)]
mod app;
use app::{Kernel, storage, take};

const PAD: u32 = 0xdeadbeef;
const BAD_INPUT: u32 = 5;
const RESOURCE: u32 = 6;
const STALE: u32 = 7;

struct Case {
    s: Surface,
    goal: u32,
    limit: u32,
    weight: f32,
    refusal: Option<u32>,
}

impl Case {
    fn new(s: Surface, goal: u32, limit: u32, weight: f32) -> Self {
        Self {
            s,
            goal,
            limit,
            weight,
            refusal: None,
        }
    }

    fn refuse(mut self, code: u32) -> Self {
        self.refusal = Some(code);
        self
    }
}

fn fixtures() -> Vec<Case> {
    let mut pinned = sphere();
    for v in &mut pinned.vertices {
        v.pinned = true;
    }
    let seam = |material| {
        let mut s = seamed(material);
        for (i, v) in s.vertices.iter_mut().enumerate() {
            v.scalar = (i * i + i) as f32;
        }
        s.vertices[16].pinned = true;
        s
    };
    let mut flat = sphere();
    flat.vertices[1].position = flat.vertices[2].position;
    let mut uv = sphere();
    uv.faces.get_mut(&2).unwrap().uv[1][0] = f32::INFINITY;
    let mut turn = Surface::new(
        &[
            [0., 0., 0.],
            [1., 1., 1.],
            [0., 1., 0.],
            [-1., 1., 0.],
            [-1., -1., 0.],
            [1., -1., 0.],
        ],
        &[[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5], [0, 5, 1]],
    );
    for v in &mut turn.vertices[2..] {
        v.scalar = 1.;
    }
    turn.vertices[2].scalar = 0.5;
    vec![
        Case::new(asymmetric(), 5, 5, 0.),
        Case::new(asymmetric(), 0, 5, 0.),
        Case::new(asymmetric(), 6, 1, 1.),
        Case::new(asymmetric(), 5, 1, 0.),
        Case::new(pinned, 0, 1, 0.),
        Case::new(sphere(), 8, 0, 0.),
        Case::new(sphere(), 5, 0, 0.),
        Case::new(seam(false), 0, 20, 0.0078125),
        Case::new(seam(true), 35, 10, 0.0078125),
        Case::new(turn, 3, 1, 100.),
        Case::new(Surface::new(&[[0.; 3]], &[]), 0, 0, 0.),
        Case::new(flat, 8, 0, 0.).refuse(BAD_INPUT),
        Case::new(uv, 0, 2, 0.).refuse(BAD_INPUT),
        Case::new(sphere(), 0, 3, -1.).refuse(BAD_INPUT),
        Case::new(sphere(), 0, 3, 0.).refuse(STALE),
        // The final mesh's history allocation is one row short.
        Case::new(sphere(), 0, 3, 0.).refuse(RESOURCE),
    ]
}

fn compare_cost(bits: u32, expected: f64) {
    let got = f64::from(f32::from_bits(bits));
    assert!(
        (got - expected).abs() <= 1e-5 * (1. + expected),
        "{got} vs {expected}"
    );
}

#[test]
#[ignore = "requires a GPU adapter"]
fn greedy_winners_match_reference_across_compaction_and_mixed_stops() {
    run(false);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn simultaneous_winners_match_sorted_claims_budgets_and_reverse_replay() {
    run(true);
}

fn run(parallel: bool) {
    let mut cases = fixtures();
    if parallel {
        cases.splice(
            0..0,
            [
                Case::new(disconnected(), 0, 8, 0.125),
                Case::new(disconnected(), 31, 8, 0.125),
                Case::new(disconnected(), 0, 3, 0.125),
            ],
        );
    }
    // The first mesh gets its request and pins from the WESL consumer.
    let mut contour = road_surface(false);
    for v in &mut contour.vertices {
        v.pinned = v.position[1] == 2.;
    }
    cases.insert(0, Case::new(contour, 24, 12, 0.));
    let control = cases.len() - 1;
    let road = control + 1;
    cases.insert(control, Case::new(road_surface(false), 0, 20, 0.));
    cases.insert(road, Case::new(road_surface(true), 0, 20, 0.));
    // These two jobs pass initialization and fail the batch step.
    // Keep the separate short-history case last in the allocation.
    let mut zero_cap = None;
    let mut short_maps = None;
    if parallel {
        zero_cap = Some(cases.len() - 1);
        cases.insert(cases.len() - 1, Case::new(asymmetric(), 0, 2, 0.));
        short_maps = Some(cases.len() - 1);
        cases.insert(cases.len() - 1, Case::new(asymmetric(), 0, 2, 0.));
    }
    let triangles: Vec<Vec<_>> = cases
        .iter()
        .map(|c| c.s.faces.values().map(|f| f.tri).collect())
        .collect();
    let inputs: Vec<_> = cases
        .iter()
        .zip(&triangles)
        .map(|(c, t)| {
            MeshInput::new(c.s.vertices.len() as u32, t).with_spare(Counts {
                vertices: 1,
                edges: 2,
                faces: 1,
            })
        })
        .collect();
    let batch = Batch::build(&inputs).unwrap();
    // Use the public helper on the padded batch. The CPU oracle set
    // the expected pins independently from the original vertex IDs.
    let mut marks = batch.constraints().unwrap();
    marks.protect_polyline(road, &ROAD).unwrap();
    // The diagonal across the last bend is not part of the path.
    let chord = batch.mesh(road).unwrap().edge_between(17, 25).unwrap();
    assert_eq!(*marks.protected_edges().get(road, chord).unwrap(), 0);
    let sizes = batch.layout().sizes();
    let n = sizes.rows.vertices as usize;
    let Packed {
        points,
        pins: _,
        faces,
        mut controls,
        mut temporary_words,
    } = pack(&batch, &cases);
    for (m, c) in cases.iter().enumerate().skip(1) {
        if m == road {
            continue;
        }
        for (v, p) in c.s.vertices.iter().enumerate() {
            if p.pinned {
                marks.pin_vertex(m, v as u32).unwrap();
            }
        }
    }
    if let Some(m) = short_maps {
        // End this allocation one word early, with no following job.
        let d = &batch.layout().meshes()[m];
        controls[m][8] = temporary_words;
        temporary_words += 3 * d.vertex_count + 8 * d.edge_count + 2 * d.face_count - 1;
    }
    let (device, queue) = app::device();
    let module = module(&device);
    let input = storage(&device, "points", &points);
    let groups = cases.len() as u32;
    let limit = cases.iter().map(|c| c.limit).max().unwrap();
    let ne = sizes.rows.edges as usize;
    let schedules: &[(u32, u32, bool, u32)] = if parallel {
        &[
            (3, 3, false, 1),
            (3, 3, false, 2),
            (64, 64, false, 2),
            (1, 1, false, INVALID),
            (3, 3, false, INVALID),
            (64, 64, false, INVALID),
            (3, 3, true, INVALID),
            (3, 2, false, INVALID),
        ]
    } else {
        &[
            (1, 1, false, 0),
            (3, 3, false, 0),
            (64, 64, false, 0),
            (3, 2, false, 0),
            (3, 3, true, 0),
        ]
    };
    for &(lanes, scratch, late_short, cap) in schedules {
        for job in &mut controls {
            job[7] = cap;
        }
        if let Some(m) = zero_cap {
            controls[m][7] = 0;
        }
        let workspace = storage(
            &device,
            "order and compaction",
            &vec![PAD; temporary_words as usize],
        );
        let gpu = GpuBatch::upload(&device, &batch).unwrap();
        let strict = Validator::with_rules(&device, lanes, ValidationRules::simplicial()).unwrap();
        let check = strict.for_batch(&gpu).unwrap();
        let attrs = storage(&device, "material and corners", &faces);
        let state = storage(&device, "clusters", &vec![[PAD; 24]; n]);
        let pins = storage(&device, "pins", marks.pinned_vertices().as_slice());
        let mut requests = controls.clone();
        requests[0][..7].fill(PAD);
        requests[0][4] = 0;
        requests[0][11] = PAD;
        let jobs = storage(&device, "jobs", &requests);
        let history = storage(&device, "history", &vec![[PAD; 4]; n - 1]);
        let proposals = storage(&device, "offers", &vec![[PAD; 4]; ne]);
        let kernel = |name| {
            Kernel::new(
                &device,
                &module,
                name,
                Some(WorkgroupConfig::linear(lanes).with_scratch_words(scratch)),
            )
        };
        let policy =
            kernel("mark_contour").bind(&[(0, gpu.mesh()), (2, &input), (5, &jobs), (10, &pins)]);
        let init = kernel("initialize").bind(&[
            (0, gpu.mesh()),
            (9, &pins),
            (2, &input),
            (3, &attrs),
            (4, &state),
            (5, &jobs),
            (6, check.reports()),
            (7, &history),
        ]);
        let inspect =
            kernel("inspect").bind(&[(0, gpu.mesh()), (4, &state), (5, &jobs), (7, &proposals)]);
        let mut edit_buffers = vec![
            (0, gpu.mesh()),
            (1, gpu.claims()),
            (3, &attrs),
            (4, &state),
            (5, &jobs),
            (7, &history),
        ];
        let operation = if parallel {
            edit_buffers.push((8, &workspace));
            "step_batch"
        } else {
            "step"
        };
        let step = kernel(operation).bind(&edit_buffers);
        let short_step = late_short.then(|| {
            Kernel::new(
                &device,
                &module,
                operation,
                Some(WorkgroupConfig::linear(lanes).with_scratch_words(lanes - 1)),
            )
            .bind(&edit_buffers)
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        check.encode(&mut encoder);
        policy.encode(&mut encoder, 1);
        init.encode(&mut encoder, groups);
        inspect.encode(&mut encoder, groups);
        for round in 0..limit {
            // Fail only the second round. Later healthy dispatches must
            // leave completed and refused jobs alone.
            let pass = if round == 1 {
                short_step.as_ref().unwrap_or(&step)
            } else {
                &step
            };
            pass.encode(&mut encoder, groups);
        }
        check.encode(&mut encoder);
        let data = app::finish(
            &device,
            &queue,
            encoder,
            &[
                gpu.mesh(),
                &attrs,
                &state,
                &jobs,
                &history,
                &proposals,
                check.reports(),
                &workspace,
            ],
        );
        let mut words = data.as_slice();
        let out = Batch::from_words(take(&mut words, batch.words().len())).unwrap();
        let rows = take::<[u32; 8]>(&mut words, faces.len());
        let states = take::<[u32; 24]>(&mut words, n);
        let reports = take::<[u32; 12]>(&mut words, cases.len());
        let log = take::<[u32; 4]>(&mut words, n - 1);
        let bids = take::<[u32; 4]>(&mut words, ne);
        for slot in take::<[u32; ValidationReport::WORDS]>(&mut words, cases.len()) {
            assert!(ValidationReport::from_words(&slot).unwrap().valid());
        }
        let temporary = take::<u32>(&mut words, temporary_words as usize);
        for job in &controls {
            assert_eq!(temporary[job[8] as usize - 1], PAD);
        }
        assert!(words.is_empty());
        ValidationRules::simplicial()
            .validate_packed(out.words(), sizes.claim_words, sizes.edit_words, &[])
            .unwrap();
        let mut offers = 0;
        let mut edits = 0;
        let mut rounds = 0;
        let mut widest = 0;
        let mut totals = [0u32; 2];
        for (m, c) in cases.iter().enumerate() {
            let initial = &batch.layout().meshes()[m];
            let d = &out.layout().meshes()[m];
            let vb = d.vertex_base as usize;
            let fb = d.face_base as usize;
            let eb = d.edge_base as usize;
            let job = reports[m];
            assert_eq!(&job[..3], &controls[m][..3]);
            assert_eq!(job[6], d.face_count);
            assert_eq!(job[7..9], controls[m][7..9]);
            assert_eq!(job[11], controls[m][11]);
            totals[0] += job[9];
            totals[1] += job[10];
            assert_eq!(rows[fb + initial.face_count as usize], [PAD; 8]);
            assert_eq!(states[vb + initial.vertex_count as usize], [PAD; 24]);
            assert_eq!(bids[eb + initial.edge_count as usize], [PAD; 4]);
            let unused = vb + job[5] as usize..vb + initial.vertex_count as usize;
            assert!(log[unused].iter().all(|&r| r == [PAD; 4]));
            let step_refusal = Some(m) == zero_cap || Some(m) == short_maps;
            let refusal = if scratch < lanes || Some(m) == short_maps {
                Some(RESOURCE)
            } else if Some(m) == zero_cap {
                Some(BAD_INPUT)
            } else {
                c.refusal
            };
            if let Some(code) = refusal {
                assert_eq!(job[4], code, "mesh {m}, {lanes} lanes");
                assert_eq!(job[5], 0);
                assert_eq!(d, initial);
                assert!(
                    bids[eb..eb + d.edge_count as usize]
                        .iter()
                        .all(|&b| (b != [PAD; 4]) == (step_refusal && scratch >= lanes))
                );
                assert_eq!(job[9..11], [0, 0]);
                let fr = fb..fb + d.face_count as usize;
                assert_eq!(rows[fr.clone()], faces[fr]);
                assert_eq!(out.mesh(m).unwrap().edges(), batch.mesh(m).unwrap().edges());
                for f in 0..d.face_count {
                    assert_eq!(
                        out.mesh(m).unwrap().face_vertices(f).unwrap(),
                        triangles[m][f as usize]
                    );
                }
                continue;
            }
            let allowed = c.s.first_offers(c.weight);
            for (e, &[a, b]) in batch.mesh(m).unwrap().edges().iter().enumerate() {
                let [x, y, left, right] = bids[eb + e];
                assert_eq!([a, b], [x, y]);
                for (remove, keep, price) in [(b, a, left), (a, b, right)] {
                    if let Some(offer) = allowed
                        .iter()
                        .find(|o| (o.remove, o.keep) == (remove, keep))
                    {
                        compare_cost(price, offer.cost);
                    } else {
                        assert_eq!(price, INVALID, "{m}: {remove}→{keep}");
                    }
                    offers += 1;
                }
            }
            let allowed_steps = if late_short { c.limit.min(1) } else { c.limit };
            let (expected, revisions) = if parallel {
                let trial =
                    c.s.parallel(c.goal as usize, c.limit as usize, c.weight, cap, late_short);
                assert_eq!(job[9..11], [trial.offered, trial.won], "mesh {m} cap {cap}");
                if cap == 1 {
                    let serial =
                        c.s.simplify(c.goal as usize, allowed_steps as usize, c.weight)
                            .unwrap();
                    assert_eq!(serial.edits, trial.result.edits);
                    assert_eq!(serial.faces, trial.result.faces);
                }
                (trial.result, trial.revisions)
            } else {
                let serial =
                    c.s.simplify(c.goal as usize, allowed_steps as usize, c.weight)
                        .unwrap();
                let revisions = (1..=serial.edits.len() as u32).collect::<Vec<_>>();
                (serial, revisions)
            };
            let status = match expected.stop {
                Stop::Budget if late_short && expected.edits.len() < c.limit as usize => RESOURCE,
                Stop::Reached => 2,
                Stop::Constrained => 3,
                Stop::Budget => 4,
            };
            assert_eq!(job[4], status, "mesh {m}, {lanes} lanes");
            assert_eq!(job[5] as usize, expected.edits.len(), "mesh {m}");
            assert_eq!(job[3], revisions.last().copied().unwrap_or(0));
            rounds += job[3];
            for group in revisions.chunk_by(|a, b| a == b) {
                widest = widest.max(group.len() as u32);
            }
            assert_eq!(job[3], d.revision);
            edits += job[5];
            let ids = Readback {
                out: &out,
                rows: &rows,
                states: &states,
                log: &log,
            }
            .verify(m, &c.s, &expected, &revisions);
            let live = &states[vb..vb + d.vertex_count as usize];
            if m == 0 && !late_short {
                // Without the contour the free grid can reach 24 faces.
                assert_eq!(d.face_count, 28);
                assert!((14..21).all(|v| ids.contains(&v)));
            } else if m == road {
                assert!(d.face_count < initial.face_count);
                // Dense rows can change. Match the actual surviving edges
                // by original vertex ID and the positions checked above.
                // Pins also preserve the unmarked chord in this policy.
                for &[a, b] in ROAD.array_windows().chain([&[17, 25]]) {
                    assert!(out.mesh(m).unwrap().edges().iter().any(|pair| {
                        let ends = pair.map(|v| live[v as usize][20]);
                        ends == [a, b] || ends == [b, a]
                    }));
                }
            } else if m == control && !late_short {
                assert!(ROAD.iter().all(|v| !ids.contains(v)));
            }
        }
        if lanes == 1 {
            // A previously completed request now holds the latest revision.
            // Repeating initialization must still refuse its stale inputs.
            let mut encoder = device.create_command_encoder(&Default::default());
            check.encode(&mut encoder);
            policy.encode(&mut encoder, 1);
            init.encode(&mut encoder, groups);
            step.encode(&mut encoder, groups);
            let replay = app::finish(
                &device,
                &queue,
                encoder,
                &[gpu.mesh(), &attrs, &state, &jobs, &history],
            );
            let mut replay = replay.as_slice();
            assert_eq!(take::<u32>(&mut replay, out.words().len()), out.words());
            assert_eq!(take::<[u32; 8]>(&mut replay, rows.len()), rows);
            assert_eq!(take::<[u32; 24]>(&mut replay, n), states);
            let retried = take::<[u32; 12]>(&mut replay, cases.len());
            for (before, after) in reports.iter().zip(retried) {
                if (2..=4).contains(&before[4]) {
                    assert_eq!(after[4], STALE);
                    assert_eq!(after[5..], before[5..]);
                }
            }
            assert_eq!(take::<[u32; 4]>(&mut replay, n - 1), log);

            // Restart the contour job on its compacted geometry, without
            // touching the other meshes. Refresh all the live point rows.
            let d = &out.layout().meshes()[0];
            let live = d.vertex_count as usize;
            let current: Vec<[u32; 4]> = states[..live]
                .iter()
                .map(|s| s[..4].try_into().unwrap())
                .collect();
            queue.write_buffer(&input, 0, bytemuck::cast_slice(&current));
            queue.write_buffer(&jobs, 0, bytemuck::bytes_of(&requests[0]));
            let mut encoder = device.create_command_encoder(&Default::default());
            policy.encode(&mut encoder, 1);
            init.encode(&mut encoder, 1);
            step.encode(&mut encoder, 1);
            let fresh = app::finish(&device, &queue, encoder, &[&jobs, &state]);
            let mut fresh = fresh.as_slice();
            let job = take::<[u32; 12]>(&mut fresh, cases.len())[0];
            assert_eq!(&job[3..7], &[d.revision, 3, 0, d.face_count]);
            for (v, row) in take::<[u32; 24]>(&mut fresh, live).iter().enumerate() {
                assert_eq!(row[..4], current[v]);
                assert_eq!(row[20], v as u32);
                assert_eq!(row[21] & 1, u32::from(f32::from_bits(row[1]) == 2.));
            }

            // Start again just below revision exhaustion. The last legal
            // round must commit, then a second round must not wrap.
            let mut source = batch.words().to_vec();
            source[mopmesh::workgroup::HEADER_WORDS + 12] = u32::MAX - 1;
            queue.write_buffer(gpu.mesh(), 0, bytemuck::cast_slice(&source));
            queue.write_buffer(&input, 0, bytemuck::cast_slice(&points));
            queue.write_buffer(&attrs, 0, bytemuck::cast_slice(&faces));
            queue.write_buffer(&jobs, 0, bytemuck::bytes_of(&requests[0]));
            let mut encoder = device.create_command_encoder(&Default::default());
            check.encode(&mut encoder);
            policy.encode(&mut encoder, 1);
            init.encode(&mut encoder, 1);
            // Give the step a short claims buffer after a healthy init.
            let mut short_inputs = edit_buffers.clone();
            let short = storage(&device, "one claim", &[PAD]);
            short_inputs[1].1 = &short;
            kernel(operation)
                .bind(&short_inputs)
                .encode(&mut encoder, 1);
            let denied = app::finish(&device, &queue, encoder, &[gpu.mesh(), &jobs, &history]);
            let mut denied = denied.as_slice();
            assert_eq!(take::<u32>(&mut denied, source.len()), source);
            assert_eq!(
                take::<[u32; 12]>(&mut denied, cases.len())[0][4..6],
                [RESOURCE, 0]
            );
            assert_eq!(take::<[u32; 4]>(&mut denied, n - 1), log);

            queue.write_buffer(&jobs, 0, bytemuck::bytes_of(&requests[0]));
            let mut encoder = device.create_command_encoder(&Default::default());
            policy.encode(&mut encoder, 1);
            init.encode(&mut encoder, 1);
            step.encode(&mut encoder, 1);
            let buffers = [&jobs, gpu.mesh(), &attrs, &state, &history];
            let last = app::finish(&device, &queue, encoder, &buffers);
            assert_eq!(&last[3..5], &[u32::MAX, 1]);
            assert!(last[5] > 0);
            let mut encoder = device.create_command_encoder(&Default::default());
            step.encode(&mut encoder, 1);
            let refused = app::finish(&device, &queue, encoder, &buffers);
            assert_eq!(refused[4], STALE);
            assert_eq!(refused[..4], last[..4]);
            assert_eq!(refused[5..], last[5..]);
        }
        if parallel {
            assert_eq!(widest, if scratch < lanes { 0 } else { cap.min(4) });
            assert!(totals[0] >= totals[1] && totals[1] >= edits);
        }
        eprintln!(
            "{lanes} lanes, cap {cap}, {scratch} scratch words, late refusal {late_short}, {offers} directed offers, {edits} edits in {rounds} rounds, widest {widest}, bids/winners {totals:?}"
        );
    }
}

struct Packed {
    points: Vec<[u32; 4]>,
    pins: Vec<u32>,
    faces: Vec<[u32; 8]>,
    controls: Vec<[u32; 12]>,
    temporary_words: u32,
}

fn pack<'a>(batch: &Batch, cases: impl IntoIterator<Item = &'a Case>) -> Packed {
    let sizes = batch.layout().sizes();
    let n = sizes.rows.vertices as usize;
    let mut points = vec![[PAD; 4]; n];
    let mut pins = vec![PAD; n];
    let mut faces = vec![[PAD; 8]; sizes.rows.faces as usize];
    let mut controls = vec![];
    let mut temporary_words = 1u32;
    for (c, d) in cases.into_iter().zip(batch.layout().meshes()) {
        for (v, p) in c.s.vertices.iter().enumerate() {
            let row = &mut points[d.vertex_base as usize + v];
            row[..3].copy_from_slice(&p.position.map(f32::to_bits));
            row[3] = p.scalar.to_bits();
            pins[d.vertex_base as usize + v] = u32::from(p.pinned);
        }
        for (&id, f) in &c.s.faces {
            let row = &mut faces[(d.face_base + id) as usize];
            for (dst, &src) in row.iter_mut().zip(f.uv.iter().flatten()) {
                *dst = src.to_bits();
            }
            row[6] = f.material;
            row[7] = id;
        }
        let words = 3 * d.vertex_count + 8 * d.edge_count + 2 * d.face_count;
        controls.push([
            c.goal,
            c.limit,
            c.weight.to_bits(),
            u32::from(c.refusal == Some(STALE)),
            0,
            PAD,
            PAD,
            0,
            temporary_words,
            PAD,
            PAD,
            words,
        ]);
        // Exact initial live counts plus one guard between jobs.
        temporary_words += words + 1;
    }

    assert_eq!(controls.len(), batch.layout().meshes().len());
    Packed {
        points,
        pins,
        faces,
        controls,
        temporary_words,
    }
}

fn module(device: &wgpu::Device) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("greedy control"),
        source: wgpu::ShaderSource::Wgsl(
            app::shader_from(
                concat!(env!("CARGO_MANIFEST_DIR"), "/tests/shaders"),
                "flat_greedy",
            )
            .into(),
        ),
    })
}

struct Readback<'a> {
    out: &'a Batch,
    rows: &'a [[u32; 8]],
    states: &'a [[u32; 24]],
    log: &'a [[u32; 4]],
}

impl Readback<'_> {
    fn verify(
        &self,
        m: usize,
        source: &Surface,
        expected: &Outcome,
        revisions: &[u32],
    ) -> BTreeSet<u32> {
        let Self {
            out,
            rows,
            states,
            log,
        } = self;
        let d = &out.layout().meshes()[m];
        let vb = d.vertex_base as usize;
        let fb = d.face_base as usize;
        assert_eq!(d.face_count as usize, expected.faces.len());
        for (i, edit) in expected.edits.iter().enumerate() {
            let [remove, keep, cost, rev] = log[vb + i];
            assert_eq!(
                (remove, keep),
                (edit.remove, edit.keep),
                "mesh {m}, step {i}"
            );
            compare_cost(cost, edit.cost);
            assert_eq!(rev, revisions[i]);
        }
        let live = &states[vb..vb + d.vertex_count as usize];
        // Count original vertex and plane samples independently.
        // A last edit into the tail can look correct even if the
        // merged cluster was lost when that row moved.
        let mut members = vec![[0u32; 2]; source.vertices.len()];
        for &id in &expected.owner {
            members[id as usize][0] += 1;
        }
        for v in source.faces.values().flat_map(|f| f.tri) {
            members[expected.owner[v as usize] as usize][1] += 1;
        }
        let mut ids = BTreeSet::new();
        for row in live {
            let id = row[20];
            assert!(ids.insert(id));
            let original = source.vertices[id as usize];
            assert_eq!(row[..3], original.position.map(f32::to_bits));
            assert_eq!(row[3], original.scalar.to_bits());
            assert_eq!(
                row[16..18],
                members[id as usize],
                "mesh {m}, original ID {id}"
            );
            assert_eq!(row[21] & 1, u32::from(original.pinned));
        }
        assert_eq!(ids, expected.owner.iter().copied().collect());
        let mut actual = BTreeMap::new();
        for f in 0..d.face_count {
            let row = rows[fb + f as usize];
            let tri = out
                .mesh(m)
                .unwrap()
                .face_vertices(f)
                .unwrap()
                .map(|v| live[v as usize][20]);
            let uv = std::array::from_fn(|i| {
                [f32::from_bits(row[2 * i]), f32::from_bits(row[2 * i + 1])]
            });
            assert!(
                actual
                    .insert(
                        row[7],
                        Face {
                            tri,
                            uv,
                            material: row[6]
                        }
                    )
                    .is_none()
            );
        }
        assert_eq!(actual, expected.faces, "mesh {m}");
        ids
    }
}

#[path = "comparison.rs"]
mod comparison;

#[path = "simplify.rs"]
mod simplify;
