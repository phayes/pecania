//! Targeted comparisons for caller-selected work. One pair, no sweep.
//! Timing ends at a blocking read of the terminal report for each output.
//! The first pass additionally audits geometry after the timer has stopped.
use super::super::super::super::{Sample, Timer};
use super::{Lab, Model, Op, PairJob, Shape, app, prepare, sat};
use crate::trials::Operands;
use mopmesh::{
    wgpu,
    workgroup::{
        BooleanReport, BooleanStatus as Status, Checks, MeshCheckReport, RefinementReport,
        RefinementStatus as R, SplitLayout,
        gpu::{BooleanOptions, BooleanTriangulation, IndexedMesh, PreparedPair},
    },
};
use std::path::Path;

#[path = "profile.rs"]
mod profile;

const OPS: [Op; 4] = [
    Op::Difference,
    Op::Intersection,
    Op::Union,
    Op::ReverseDifference,
];
#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Stale,
    Fast,
    Late,
    Rebuild,
    Verified,
    Topology,
    Three,
    Solid,
    Trim,
}

struct Fixture<'a> {
    lab: &'a Lab,
    timer: &'a Timer,
    name: &'static str,
    source: Operands,
    profile: Option<&'a [Shape; 2]>,
    cap: u32,
    layout: SplitLayout,
}
fn read(lab: &Lab, buffers: &[&wgpu::Buffer]) -> Vec<u32> {
    let e = lab.d.create_command_encoder(&Default::default());
    app::finish(&lab.d, &lab.q, e, buffers)
}

fn evidence(lab: &Lab, pair: &PreparedPair) -> Vec<u32> {
    // Ignore padding, inactive pieces, diagnostic counters and the
    // construction status. Include all active weights and origin keys.
    let raw = read(
        lab,
        &[pair.faces(), pair.links(), pair.labels(), pair.sides()],
    );
    let (faces, raw) = raw.split_at(pair.faces().size() as usize / 4);
    let (links, raw) = raw.split_at(pair.links().size() as usize / 4);
    let (labels, sides) = raw.split_at(pair.labels().size() as usize / 4);
    live_rows(pair.layout(), faces, links, labels, sides)
}

fn live_rows(
    layout: SplitLayout,
    faces: &[u32],
    links: &[u32],
    labels: &[u32],
    sides: &[u32],
) -> Vec<u32> {
    let stride = layout.face_bytes() as usize / 4;
    let mut record = vec![];
    for (i, row) in faces.chunks_exact(stride).enumerate() {
        let first = i * layout.pieces() as usize;
        let vertices = row[stride - 4] as usize;
        let n = row[stride - 3] as usize;
        assert!((3..=layout.corners() as usize).contains(&vertices));
        assert!((1..=layout.pieces() as usize).contains(&n));
        record.extend_from_slice(&row[stride - 4..stride - 1]);
        record.extend_from_slice(&row[..vertices * 8]);
        record.extend_from_slice(&row[8 * layout.corners() as usize..][..4 * n]);
        record.extend_from_slice(&links[4 * first..][..4 * n]);
        record.extend_from_slice(&labels[first..][..n]);
        record.extend_from_slice(&sides[first..][..n]);
    }
    record
}

fn audit(lab: &Lab, mesh: &IndexedMesh, op: Op) -> (Vec<u32>, Shape, MeshCheckReport) {
    let flags = mesh.validate(Checks::ALL).unwrap();
    let mut e = lab.d.create_command_encoder(&Default::default());
    flags.encode(&mut e);
    let raw = app::finish(
        &lab.d,
        &lab.q,
        e,
        &[
            mesh.reports(),
            flags.reports(),
            mesh.positions(),
            mesh.triangles(),
            mesh.origins(),
        ],
    );
    let r = BooleanReport::from_bytes_with_layout(bytemuck::cast_slice(&raw[..16]), mesh.layout())
        .unwrap();
    assert!(BooleanReport::mesh_ready(&[r]), "{op:?} {r:?}");
    let check = MeshCheckReport::from_bytes(bytemuck::cast_slice(&raw[16..42])).unwrap();
    let (xyz, rest) = raw[42..].split_at(12 * r.capacity as usize);
    let (indices, origins) = rest.split_at(3 * r.capacity as usize);
    let xyz = &xyz[..4 * r.vertices as usize];
    let indices = &indices[..3 * r.faces as usize];
    let shape = Shape {
        xyz: xyz
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| p.map(f32::from_bits))
            .collect(),
        faces: indices.as_chunks::<3>().0.to_vec(),
    };
    sat::check(&shape);
    let record = [&raw[..16], xyz, indices, &origins[..r.faces as usize]].concat();
    (record, shape, check)
}

fn stats(s: &Sample) -> [f64; 6] {
    let total = s.search
        + s.cuts
        + s.split
        + s.verify
        + s.classify
        + s.select
        + s.index
        + s.cleanup
        + s.repack
        + s.build
        + s.check;
    [
        s.wall,
        total,
        s.verify,
        s.check + s.build,
        s.cleanup + s.repack,
        s.select + s.index,
    ]
}

struct Trial {
    stages: [f64; 9],
    first: [f64; 6],
    later: [f64; 6],
    retained: u64,
    scratch: u64,
    record: Vec<u32>,
    terminal: Vec<u32>,
}
impl Fixture<'_> {
    fn attempt(&self, mode: Mode, n: usize, inspect: bool) -> Trial {
        self.attempt_ops(mode, &OPS[..n], inspect)
    }

    fn attempt_ops(&self, mode: Mode, ops: &[Op], inspect: bool) -> Trial {
        self.attempt_order(mode, ops, inspect, BooleanTriangulation::default())
    }

    // Prior experiments compare the original active records exactly,
    // including interior diagonals, piece IDs and queue witnesses.
    fn ordered(&self, mode: Mode, n: usize, inspect: bool) -> Trial {
        self.attempt_order(
            mode,
            &OPS[..n],
            inspect,
            BooleanTriangulation::Lexicographic,
        )
    }

    fn attempt_order(
        &self,
        mode: Mode,
        ops: &[Op],
        inspect: bool,
        triangulation: BooleanTriangulation,
    ) -> Trial {
        let lab = self.lab;
        let src = &self.source;
        let fast = matches!(mode, Mode::Fast | Mode::Late | Mode::Rebuild | Mode::Stale);
        let options = BooleanOptions {
            effort: if fast { 0. } else { 0.5 },
            triangulation,
            layout: Some(self.layout),
            tolerance: if mode == Mode::Trim { 1. / 4096. } else { 0. },
            ..Default::default()
        };
        let mut scratch = 0;
        let start = self.timer.start();
        let mut e = lab.d.create_command_encoder(&Default::default());
        let epoch = if mode == Mode::Stale { 2 } else { 1 };
        let jobs = app::storage(&lab.d, "one pair", &PairJob::new(0, 1, epoch, 1).words());
        let cuts = src.solid.intersections(&jobs, 1, src.candidates).unwrap();
        let split = cuts.corefine_with_options(src.slots, options).unwrap();
        let pair = split.classify().unwrap();
        cuts.encode(&mut e);
        split.encode(&mut e);
        pair.encode(&mut e);
        let mut outputs = vec![];
        let mut reports = vec![];
        for op in ops {
            let mesh = pair.construct(*op, self.cap).unwrap().encode(&mut e);
            let row = match mode {
                Mode::Solid | Mode::Trim => mesh
                    .prepare_geometry()
                    .unwrap()
                    .validate_solid()
                    .unwrap()
                    .encode(&mut e)
                    .reports()
                    .clone(),
                Mode::Topology | Mode::Three => {
                    let mut mask = Checks::MANIFOLD | Checks::CLOSED;
                    if mode == Mode::Three {
                        mask |= Checks::SELF_INTERSECTION;
                    }
                    scratch += mesh.validation_scratch_bytes(mask);
                    let pass = mesh.validate(mask).unwrap();
                    pass.encode(&mut e);
                    pass.reports().clone()
                }
                _ => mesh.reports().clone(),
            };
            reports.push(row);
            outputs.push(mesh);
        }
        let prior = split.reports().clone();
        let terminal = app::finish(&lab.d, &lab.q, e, &reports.iter().collect::<Vec<_>>());
        let timing = self.timer.stop(lab, start, false);
        let first = stats(&timing);
        let mut record = vec![];
        let mut verdicts = vec![];
        let refine = |row: &[u32]| {
            RefinementReport::from_bytes_with_layout(bytemuck::cast_slice(row), self.layout)
                .unwrap()
        };
        if inspect {
            let r = refine(&read(lab, &[&prior]));
            assert_eq!(
                r.status,
                if fast { R::Linked } else { R::Verified },
                "{} {r:?}",
                self.name
            );
            record = evidence(lab, &pair);
            if self.profile.is_some() {
                profile::inspect(lab, &cuts, &split, &r, &pair, &record);
                // Wider workgroups must preserve both the candidate order
                // and the queue's terminal membership evidence.
                let report = read(lab, &[cuts.reports()]);
                let count = report[5] as usize;
                record.extend_from_slice(&report);
                record.extend_from_slice(&read(lab, &[cuts.faces()])[..2 * count]);
                record.extend_from_slice(&read(lab, &[pair.reports()]));
            }
            for (mesh, op) in outputs.iter().zip(ops.iter().copied()) {
                let (live, shape, row) = audit(lab, mesh, op);
                if let Some([a, b]) = self.profile {
                    assert_eq!(row.failed, Checks::empty(), "{row:?}");
                    let unavailable = if self.name == "separated" && op == Op::Intersection {
                        assert!(shape.faces.is_empty() && shape.xyz.is_empty());
                        Checks::ORIENTATION | Checks::QUALITY
                    } else {
                        Checks::empty()
                    };
                    assert_eq!(row.unresolved, unavailable, "{row:?}");
                    let check = sat::audit::audit(a, b, &shape, op).unwrap();
                    assert!(check.agrees_at_far_samples(), "{check:?}");
                    println!(
                        "REGION,{op:?},{},{},{},{},{}",
                        check.probes,
                        check.missed,
                        check.near_probes,
                        check.near_missed,
                        check.ambiguous
                    );
                }
                if let Some(edits) = mesh.edits() {
                    let mut e = lab.d.create_command_encoder(&Default::default());
                    let baseline = pair
                        .construct_with_cleanup(op, self.cap, Default::default(), None)
                        .unwrap()
                        .encode(&mut e);
                    lab.q.submit([e.finish()]);
                    let (prior, untrimmed, _) = audit(lab, &baseline, op);
                    let old_ids = &prior[prior.len() - untrimmed.faces.len()..];
                    let new_ids = &live[live.len() - shape.faces.len()..];
                    let travel = super::effort::contraction_bound(
                        &untrimmed,
                        old_ids,
                        &shape,
                        new_ids,
                        options.tolerance,
                    );
                    println!("MOTION,{travel:.12}");
                    let data = read(lab, &[edits.reports()]);
                    let r = mopmesh::workgroup::gpu::CleanupReport::from_bytes(
                        bytemuck::cast_slice(&data),
                    )
                    .unwrap();
                    println!("CLEANUP,{},{},{}", self.name, r.short_collapses, r.max_move);
                    assert_eq!(r.short_collapses, 1);
                    assert!((f64::from(r.max_move) - travel).abs() <= travel * 1e-6);
                }
                record.extend(live);
                verdicts.push(row);
                println!(
                    "AUDIT,{},{mode:?},{op:?},{},{},{},{},{}",
                    self.name,
                    shape.xyz.len(),
                    shape.faces.len(),
                    row.failed.bits(),
                    row.unresolved.bits(),
                    row.issues
                );
            }
        }
        for (i, mesh) in outputs.iter().enumerate() {
            if matches!(mode, Mode::Three | Mode::Topology) {
                let row =
                    MeshCheckReport::from_bytes(bytemuck::cast_slice(&terminal[26 * i..][..26]))
                        .unwrap();
                assert_eq!(row.generation, mesh.generation());
                assert_eq!(row.passed(), row.requested, "{row:?}");
                if inspect {
                    assert!(verdicts[i].passed().contains(row.requested));
                }
            } else {
                let row = BooleanReport::from_bytes_with_layout(
                    bytemuck::cast_slice(&terminal[16 * i..][..16]),
                    self.layout,
                )
                .unwrap();
                let expected = match mode {
                    Mode::Stale => Status::NoPair,
                    Mode::Solid if matches!(self.name, "sliver" | "seam") => Status::Resource,
                    Mode::Solid | Mode::Trim => Status::Valid,
                    _ => Status::Indexed,
                };
                assert_eq!(row.status, expected, "{} {row:?}", self.name);
                if inspect && (mode == Mode::Solid || mode == Mode::Trim) {
                    let check = verdicts[i];
                    assert_eq!(check.unresolved, Checks::empty(), "{check:?}");
                    assert_eq!(
                        check.failed,
                        if expected == Status::Valid {
                            Checks::empty()
                        } else {
                            Checks::QUALITY
                        },
                        "{check:?}"
                    );
                }
            }
        }
        let keep = (mode == Mode::Late).then(|| split.benchmark_retain());
        // Release the remaining plans.
        // Keep a first mesh available for inspection across a late veto.
        drop((cuts, prior, pair));
        let mut retained = 0;
        let mut later = [0.; 6];
        if let Some(keep) = keep {
            retained = keep.bytes();
            scratch += keep.neighbor_bytes();
            let start = self.timer.start();
            let mut e = lab.d.create_command_encoder(&Default::default());
            let verify = keep.diagnose(&src.solid).unwrap();
            verify.encode(&mut e);
            let raw = app::finish(&lab.d, &lab.q, e, &[verify.reports()]);
            later = stats(&self.timer.stop_stages(lab, start, 0, 1));
            assert_eq!(refine(&raw).status, R::Verified);
            if inspect {
                assert_eq!(read(lab, &[outputs[0].reports()]), terminal[..16]);
            }
        }
        if mode == Mode::Rebuild {
            let full = self.attempt_order(Mode::Verified, ops, inspect, triangulation);
            later = full.first;
            assert!(record == full.record, "reconstruction changed geometry");
        }
        Trial {
            stages: [
                timing.wall,
                timing.search,
                timing.cuts,
                timing.split,
                timing.verify,
                timing.classify,
                timing.select,
                timing.index,
                timing.wall - first[1],
            ],
            first,
            later,
            retained,
            scratch,
            record,
            terminal,
        }
    }
    fn compare(&self, n: usize, modes: &[Mode]) {
        let mut reference = vec![];
        let mut samples = vec![vec![]; modes.len()];
        let mut controls = vec![];
        for &mode in modes {
            let trial = self.attempt(mode, n, true);
            if reference.is_empty() {
                reference = trial.record.clone();
            }
            assert_eq!(
                reference == trial.record,
                mode != Mode::Trim,
                "{} {mode:?}",
                self.name
            );
            println!(
                "SPACE,{},{n},{mode:?},{},{}",
                self.name, trial.retained, trial.scratch
            );
            controls.push(trial.terminal);
        }
        for round in 0..5 {
            for j in 0..modes.len() {
                let i = (j + round) % modes.len();
                let mode = modes[i];
                let r = self.attempt(mode, n, false);
                // The generation tag changes on every construction.
                if !matches!(mode, Mode::Three | Mode::Topology) {
                    assert_eq!(r.terminal, controls[i]);
                }
                let a = r.first;
                let b = r.later;
                samples[i].push([
                    a[0],
                    a[0] + b[0],
                    a[1],
                    a[1] + b[1],
                    a[2],
                    a[3],
                    a[4],
                    b[0],
                    b[1],
                    a[5],
                ]);
            }
        }
        for (mode, rows) in modes.iter().zip(samples) {
            let median = |i: usize| {
                let mut values = rows.iter().map(|r| r[i]).collect::<Vec<_>>();
                values.sort_by(f64::total_cmp);
                values[values.len() / 2]
            };
            let times = (0..10)
                .map(|i| format!("{:.5}", median(i)))
                .collect::<Vec<_>>()
                .join(",");
            let spread = |i: usize| {
                let lo = rows.iter().map(|r| r[i]).fold(f64::INFINITY, f64::min);
                let hi = rows.iter().map(|r| r[i]).fold(0., f64::max);
                format!("{lo:.5},{hi:.5}")
            };
            println!(
                "DESIGN,{},{n},{mode:?},{times},{},{}",
                self.name,
                spread(0),
                spread(1)
            );
        }
    }
}

fn real(root: &Path, second: &'static str, offset: [f64; 3]) -> [Shape; 2] {
    let a = Model::read(root, "bunny");
    let b = Model::read(root, second);
    let delta = [0, 1, 2].map(|k| offset[k] * 3. * (a.extent[k] + b.extent[k]) * 0.5);
    [a.place(3., [0.; 3]), b.place(3., delta)]
}
#[test]
#[ignore = "strict Metal, opt-in design timings"]
fn focused_design() {
    use Mode::*;
    let (d, q) = super::super::super::super::device();
    let lab = Lab {
        runtime: mopmesh::workgroup::gpu::Runtime::new(&d),
        d,
        q,
    };
    let timer = Timer::new(&lab.d);
    let fixture = |name, shapes: [Shape; 2], layout, cap| {
        println!(
            "INPUT,{name},{},{},{},{},{}",
            shapes[0].xyz.len(),
            shapes[1].xyz.len(),
            shapes[0].faces.len(),
            shapes[1].faces.len(),
            cap
        );
        Fixture {
            lab: &lab,
            profile: None,
            timer: &timer,
            name,
            source: prepare(&lab, &shapes, &[PairJob::new(0, 1, 1, 1)]),
            layout,
            cap,
        }
    };
    let cube = |low, high| Shape::default().block([low; 3], [high; 3], false);
    let modes = [Verified, Fast, Topology, Three, Solid];
    let boxes = fixture(
        "boxes",
        [cube(8., 10.), cube(9., 11.)],
        SplitLayout::Compact,
        96,
    );
    boxes.compare(1, &modes);
    let h = 1. / 4096.;
    let sliver = fixture(
        "sliver",
        [
            cube(8., 16.),
            Shape::default().block(
                [16. - h, 10. - h, 13. - h],
                [16. + h, 10. + h, 13. + h],
                false,
            ),
        ],
        SplitLayout::Compact,
        96,
    );
    sliver.compare(1, &modes);
    if let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    {
        let root = Path::new(&root);
        let pair = fixture(
            "teapot",
            real(root, "teapot", [0.47, 0.043, -0.029]),
            SplitLayout::Wide,
            4096,
        );
        pair.retry();
        pair.compare(1, &[Verified, Fast, Topology, Three, Solid, Late, Rebuild]);
        pair.compare(4, &[Verified, Fast, Late, Rebuild]);
        let seam = fixture(
            "seam",
            real(root, "cable", [-0.029, 0.47, 0.043]),
            SplitLayout::Wide,
            4096,
        );
        seam.compare(1, &[Solid, Trim]);
    } else {
        boxes.compare(1, &[Verified, Late, Rebuild]);
        boxes.compare(4, &[Verified, Late, Rebuild]);
    }
}

#[test]
#[ignore = "strict Metal"]
fn diagnostic_guards() {
    use mopmesh::workgroup::RefinementFault;
    let lab = Lab::new();
    let shapes = [
        Shape::default().block([8.; 3], [10.; 3], false),
        Shape::default().block([11.; 3], [13.; 3], false),
    ];
    let job = PairJob::new(0, 1, 1, 1);
    let jobs = app::storage(&lab.d, "input", &job.words());
    let src = prepare(&lab, &shapes, &[job]);
    let fresh = prepare(&lab, &shapes, &[job]);
    let cut = src.solid.intersections(&jobs, 1, 144).unwrap();
    let mut e = lab.d.create_command_encoder(&Default::default());
    cut.encode(&mut e);
    let fast = cut
        .corefine_with_options(
            24,
            BooleanOptions {
                effort: 0.,
                ..Default::default()
            },
        )
        .unwrap();
    let full = cut
        .corefine_with_options(24, BooleanOptions::default())
        .unwrap();
    fast.benchmark_split(&mut e);
    full.benchmark_split(&mut e);
    let mut rows = app::finish(&lab.d, &lab.q, e, &[fast.faces()]);
    // Fault injection before linking. Translate all of B onto A's
    // corner without introducing the required cuts. Both verifiers
    // see identical split rows. This is not an observed corpus failure.
    for face in rows.as_chunks_mut::<368>().0.iter_mut().skip(12) {
        assert_eq!(face[364], 3);
        for corner in face[..24].as_chunks_mut::<8>().0 {
            for x in &mut corner[..3] {
                *x = (f32::from_bits(*x) - 2.).to_bits();
            }
        }
    }
    for s in [&fast, &full] {
        lab.q
            .write_buffer(s.faces(), 0, bytemuck::cast_slice(&rows));
    }
    let mut e = lab.d.create_command_encoder(&Default::default());
    fast.benchmark_verify(&mut e);
    full.benchmark_verify(&mut e);
    let pair = fast.classify().unwrap();
    pair.encode(&mut e);
    let mesh = pair.construct(Op::Difference, 96).unwrap().encode(&mut e);
    let raw = app::finish(
        &lab.d,
        &lab.q,
        e,
        &[
            fast.reports(),
            full.reports(),
            mesh.reports(),
            mesh.positions(),
            mesh.triangles(),
        ],
    );
    let decode = |s: &[u32]| RefinementReport::from_bytes(bytemuck::cast_slice(&s[..16])).unwrap();
    let immediate = decode(&raw[16..]);
    let indexed = BooleanReport::from_bytes(bytemuck::cast_slice(&raw[32..48])).unwrap();
    assert_eq!(indexed.status, Status::Indexed, "{indexed:?}");
    assert_eq!(decode(&raw).status, R::Linked);
    assert_eq!(immediate.status, R::Failed, "{immediate:?}");
    assert_eq!(immediate.failure.unwrap().1, RefinementFault::Intersection);
    let keep = fast.benchmark_retain();
    assert!(keep.diagnose(&fresh.solid).is_err());
    let late = keep.diagnose(&src.solid).unwrap();
    let mut e = lab.d.create_command_encoder(&Default::default());
    late.encode(&mut e);
    let after = app::finish(
        &lab.d,
        &lab.q,
        e,
        &[
            late.reports(),
            mesh.reports(),
            mesh.positions(),
            mesh.triangles(),
        ],
    );
    let diagnostic = decode(&after);
    assert_eq!(diagnostic.status, immediate.status);
    assert_eq!(diagnostic.failure, immediate.failure);
    assert_eq!(after[16..], raw[32..]);
    let mut e = lab.d.create_command_encoder(&Default::default());
    src.solid.surface().encode(&mut e);
    late.encode(&mut e);
    let after = app::finish(&lab.d, &lab.q, e, &[late.reports()]);
    assert_eq!(decode(&after).status, R::Stale);
}

// A correct set, a missing cavity and a translated cavity all pass the
// mesh tests. The second has excess volume and the third has none.
#[test]
#[ignore = "strict Metal"]
fn region_evidence() {
    let (d, q) = super::super::super::super::device();
    let lab = Lab {
        runtime: mopmesh::workgroup::gpu::Runtime::new(&d),
        d,
        q,
    };
    let timer = Timer::new(&lab.d);
    let a = Shape::default().block([8.; 3], [12.; 3], false);
    let b = Shape::default().block([9.; 3], [10.; 3], false);
    let job = PairJob::new(0, 1, 1, 1);
    let src = prepare(&lab, &[a.clone(), b.clone()], &[job]);
    let jobs = app::storage(&lab.d, "jobs", &job.words());
    let cuts = src.solid.intersections(&jobs, 1, 144).unwrap();
    let split = cuts.corefine_with_options(24, Default::default()).unwrap();
    let pair = split.classify().unwrap();
    let mut e = lab.d.create_command_encoder(&Default::default());
    cuts.encode(&mut e);
    split.encode(&mut e);
    pair.encode(&mut e);
    let output = pair.construct(Op::Difference, 24).unwrap().encode(&mut e);
    let _ = app::finish(&lab.d, &lab.q, e, &[output.reports()]);
    let (_, difference, _) = audit(&lab, &output, Op::Difference);
    let mut times = vec![];
    let mut intersection = Shape::default();
    for i in 0..6 {
        let start = timer.start();
        let mut e = lab.d.create_command_encoder(&Default::default());
        let out = pair.construct(Op::Intersection, 24).unwrap().encode(&mut e);
        let _ = app::finish(&lab.d, &lab.q, e, &[out.reports()]);
        let sample = timer.stop(&lab, start, true);
        if i == 0 {
            intersection = audit(&lab, &out, Op::Intersection).1;
        } else {
            times.push(sample.select + sample.index);
        }
    }
    times.sort_by(f64::total_cmp);
    println!("EXTRA_SELECTION_MS,{:.6}", times[2]);
    let mut moved = a.clone().block([10.5; 3], [11.5; 3], false);
    for f in &mut moved.faces[12..] {
        f.swap(1, 2);
    }
    let shapes = [&a, &intersection, &difference, &a, &moved];
    let mut positions = vec![[0f32; 4]; 16 * 5];
    let mut triangles = vec![[0u32; 3]; 24 * 5];
    let mut sizes = vec![];
    for (i, s) in shapes.iter().enumerate() {
        assert!(s.xyz.len() <= 16 && s.faces.len() <= 24);
        positions[16 * i..][..s.xyz.len()].copy_from_slice(&s.xyz);
        triangles[24 * i..][..s.faces.len()].copy_from_slice(&s.faces);
        sizes.push([s.xyz.len() as u32, s.faces.len() as u32]);
    }
    let positions = app::storage(&lab.d, "points", &positions);
    let triangles = app::storage(&lab.d, "triangles", &triangles);
    let sizes = app::storage(&lab.d, "counts", &sizes);
    let outputs = app::storage(&lab.d, "volumes", &[0f32; 5]);
    let imported = lab
        .runtime
        .indexed_mesh(&positions, &triangles, &sizes, 5, 16, 24)
        .unwrap();
    let all = imported.validate(Checks::ALL).unwrap();
    let mut e = lab.d.create_command_encoder(&Default::default());
    all.encode(&mut e);
    for row in app::finish(&lab.d, &lab.q, e, &[all.reports()])
        .as_chunks::<26>()
        .0
    {
        let check = MeshCheckReport::from_bytes(bytemuck::cast_slice(row)).unwrap();
        assert_eq!(check.passed(), Checks::ALL, "{check:?}");
    }
    let source = app::shader_from(
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/shaders"),
        "volume_identity",
    );
    let module = lab.d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("shell volumes"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pass = app::Kernel::new(&lab.d, &module, "volumes_of_shells", None).bind(&[
        (0, &positions),
        (1, &triangles),
        (2, &sizes),
        (3, &outputs),
    ]);
    let mut e = lab.d.create_command_encoder(&Default::default());
    pass.encode(&mut e, 5);
    let raw = app::finish(&lab.d, &lab.q, e, &[&outputs]);
    let v = raw.into_iter().map(f32::from_bits).collect::<Vec<_>>();
    // Diagnostic slack for this well-conditioned dyadic fixture only.
    // Compare the determinant reduction against a separate f64 sum.
    let slack = 64. * f32::EPSILON * v[0].abs();
    for (s, &volume) in shapes.iter().zip(&v) {
        assert!((crate::trials::volume(s) - f64::from(volume)).abs() <= f64::from(slack));
    }
    for i in 2..5 {
        let residual = (v[0] - v[i] - v[1]).abs();
        let check = sat::audit::audit(&a, &b, shapes[i], Op::Difference).unwrap();
        println!(
            "REGION,{i},{},{residual},{slack},{},{},{},{},{}",
            v[i], check.missed, check.probes, check.near_missed, check.near_probes, check.ambiguous
        );
        assert!(check.embedded() && check.probes > 0);
        assert_eq!(residual > slack, i == 3);
        assert_eq!(check.missed > 0, i != 2);
    }
}

#[test]
#[ignore = "strict Metal"]
fn retained_limit() {
    let lab = Lab::new();
    let mut large = Shape::default().block([8.; 3], [10.; 3], false);
    for _ in 0..5 {
        large = crate::booleans::subdivide(large);
    }
    let n = large.faces.len() as u32;
    assert_eq!(n, 12288);
    let job = PairJob::new(0, 1, 1, 1);
    let src = prepare(&lab, &[large, Shape::default()], &[job]);
    let jobs = app::storage(&lab.d, "jobs", &job.words());
    let cuts = src.solid.intersections(&jobs, 1, 1).unwrap();
    let split = cuts
        .corefine_with_options(
            n,
            BooleanOptions {
                effort: 0.,
                ..Default::default()
            },
        )
        .unwrap();
    let immediate = cuts
        .corefine_with_options(n, BooleanOptions::default())
        .unwrap();
    let mut e = lab.d.create_command_encoder(&Default::default());
    cuts.encode(&mut e);
    split.encode(&mut e);
    let prior = split.reports().clone();
    let keep = split.benchmark_retain();
    let late = keep.diagnose(&src.solid).unwrap();
    immediate.encode(&mut e);
    late.encode(&mut e);
    let raw = app::finish(
        &lab.d,
        &lab.q,
        e,
        &[&prior, immediate.reports(), late.reports()],
    );
    for row in raw.as_chunks::<16>().0 {
        let r = RefinementReport::from_bytes(bytemuck::cast_slice(row)).unwrap();
        assert_eq!(r.status, R::WorkLimit, "{r:?}");
    }
}

impl Fixture<'_> {
    // A caller-directed retry can keep cuts on the GPU. No implicit
    // fallback and no motion permission. This setup is outside the timer.
    fn retry(&self) {
        use mopmesh::workgroup::{CheckResult, RefinementFault};
        let lab = self.lab;
        let src = &self.source;
        let jobs = app::storage(&lab.d, "jobs", &PairJob::new(0, 1, 1, 1).words());
        let cuts = src.solid.intersections(&jobs, 1, src.candidates).unwrap();
        let mut e = lab.d.create_command_encoder(&Default::default());
        cuts.encode(&mut e);
        let first = cuts
            .corefine_with_options(src.slots, Default::default())
            .unwrap();
        first.encode(&mut e);
        let raw = app::finish(&lab.d, &lab.q, e, &[first.reports()]);
        let rejected = RefinementReport::from_bytes(bytemuck::cast_slice(&raw)).unwrap();
        assert_eq!(
            rejected.failure.map(|(_, f)| f),
            Some(RefinementFault::TooManyVertices)
        );
        drop(first);
        let mut e = lab.d.create_command_encoder(&Default::default());
        let retry = cuts
            .corefine_with_options(
                src.slots,
                BooleanOptions {
                    effort: 1.,
                    ..Default::default()
                },
            )
            .unwrap();
        let pair = retry.classify().unwrap();
        retry.encode(&mut e);
        pair.encode(&mut e);
        let mesh = pair
            .construct(Op::Difference, self.cap)
            .unwrap()
            .encode(&mut e);
        assert_eq!(mesh.policy().layout, SplitLayout::Wide);
        assert!(mesh.policy().verify_contacts);
        let wanted = Checks::MANIFOLD | Checks::CLOSED | Checks::SELF_INTERSECTION;
        let pass = mesh.validate(wanted).unwrap();
        pass.encode(&mut e);
        let mut reader = pass.prepare_readback().unwrap();
        reader.encode(&mut e).unwrap();
        let raw = app::finish(&lab.d, &lab.q, e, &[mesh.reports()]);
        let r = BooleanReport::from_bytes_with_layout(bytemuck::cast_slice(&raw), mesh.layout())
            .unwrap();
        assert!(BooleanReport::mesh_ready(&[r]));
        let checked = pollster::block_on(reader.readback()).unwrap();
        assert_eq!(checked[0].result(wanted), CheckResult::Passed);
        assert_eq!(checked[0].result(Checks::QUALITY), CheckResult::Unrequested);
        assert_eq!(checked[0].generation, mesh.generation());
        println!("RETRY,TooManyVertices,Wide,{},{}", r.vertices, r.faces);
    }
}

#[test]
#[ignore = "strict Metal"]
fn spacing_report() {
    let lab = Lab::new();
    let job = PairJob::new(0, 1, 1, 1);
    let jobs = app::storage(&lab.d, "jobs", &job.words());
    let tolerance = 2f32.powi(-21);
    let source = app::shader_from(
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/shaders"),
        "cleanup_limits",
    );
    let module = lab.d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("distance limits"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    // The second move is longer by a tiny amount. Squaring and
    // summing in f32 alone would round it back to the exact limit.
    let input = app::storage(
        &lab.d,
        "moves",
        &[
            [9f32, 8., 8., 1.],
            [8., 8., 8., 0.],
            [9., 8.000001, 8., 1.],
            [8., 8., 8., 0.],
            [9., 8.000001, 8., 1.25],
            [8., 8., 8., 0.],
            [1., 0., 0., 1.],
            [-1e-9, 0., 0., 0.],
        ],
    );
    let results = app::storage(&lab.d, "guards", &[2u32; 4]);
    let pass =
        app::Kernel::new(&lab.d, &module, "test_travel", None).bind(&[(0, &input), (1, &results)]);
    let mut e = lab.d.create_command_encoder(&Default::default());
    pass.encode(&mut e, 4);
    assert_eq!(app::finish(&lab.d, &lab.q, e, &[&results]), [1, 0, 1, 0]);
    // At exactly 8 the nearer neighbor is one half of a step towards
    // zero. Seven outer vertices have an 8, one is (12,12,12).
    for (k, expected) in [(0.5, 0), (1., 9), (-1., 9), (2., 16)] {
        let block = |a: f32, b: f32| {
            Shape::default().block([(a * k).min(b * k); 3], [(a * k).max(b * k); 3], false)
        };
        let src = prepare(&lab, &[block(8., 12.), block(9., 10.)], &[job]);
        let cuts = src.solid.intersections(&jobs, 1, 144).unwrap();
        let mut e = lab.d.create_command_encoder(&Default::default());
        cuts.encode(&mut e);
        let mut outputs = vec![];
        for limit in [0., tolerance] {
            let split = cuts
                .corefine_with_options(
                    24,
                    BooleanOptions {
                        tolerance: limit,
                        ..Default::default()
                    },
                )
                .unwrap();
            let pair = split.classify().unwrap();
            split.encode(&mut e);
            pair.encode(&mut e);
            outputs.push(pair.construct(Op::Difference, 24).unwrap().encode(&mut e));
        }
        let raw = app::finish(&lab.d, &lab.q, e, &[outputs[1].edits().unwrap().reports()]);
        let report =
            mopmesh::workgroup::gpu::CleanupReport::from_bytes(bytemuck::cast_slice(&raw)).unwrap();
        assert_eq!(report.input_vertices, 16);
        assert_eq!(report.below_spacing, expected);
        assert_eq!(report.short_collapses, 0);
        let a = audit(&lab, &outputs[0], Op::Difference);
        let b = audit(&lab, &outputs[1], Op::Difference);
        assert_eq!(a.0, b.0);
    }
}
