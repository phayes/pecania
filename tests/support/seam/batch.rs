//! Compare repeated encodes and permuted pair slots against singleton runs.
use super::{
    Batch, BooleanReport, ClassificationReport, Lab, Op, PairJob, R, RefinementReport, S,
    SeamReport, SeamStatus, Shape, adaptive, app, cleanup, make, rounds, sat, wgpu, whole,
};
use super::{BooleanCleanup, early, volume};
use crate::trials::Operands;
use mopmesh::workgroup::{
    PairReport, PairStatus,
    gpu::{CheckedMesh, Intersections, Refinement, SeamPair},
};

#[path = "batch/corpus.rs"]
mod corpus;
#[path = "batch/profile.rs"]
mod profile;
#[path = "batch/shared.rs"]
mod shared;

#[derive(Debug, PartialEq)]
struct Row {
    seam: SeamReport,
    fallback: RefinementReport,
    labels: ClassificationReport,
    output: BooleanReport,
    positions: Vec<[u32; 4]>,
    faces: Vec<[u32; 3]>,
    origins: Vec<u32>,
}

impl Row {
    fn audit(&self) {
        if self.output.status != S::Valid {
            assert!(self.faces.is_empty() && self.positions.is_empty());
            return;
        }
        sat::check(&self.mesh());
    }
    fn mesh(&self) -> Shape {
        Shape {
            faces: self.faces.clone(),
            xyz: self
                .positions
                .iter()
                .map(|v| v.map(f32::from_bits))
                .collect(),
        }
    }

    fn same(&self, other: &Self) {
        assert_eq!(self.seam, other.seam);
        self.same_result(other);
    }
    fn same_result(&self, other: &Self) {
        assert_eq!(self.fallback, other.fallback);
        assert_eq!(self.labels, other.labels);
        assert_eq!(self.output, other.output);
        assert!(self.positions == other.positions, "position bits");
        assert!(self.faces == other.faces, "triangle indices");
        assert!(self.origins == other.origins, "piece origins");
    }
}

fn read(
    lab: &Lab,
    e: wgpu::CommandEncoder,
    plan: &SeamPair,
    out: &CheckedMesh,
    jobs: &[PairJob],
) -> Vec<Row> {
    let raw = app::finish(
        &lab.d,
        &lab.q,
        e,
        &[
            plan.reports(),
            plan.fallback_reports(),
            plan.pair().reports(),
            out.reports(),
            out.positions().values(),
            out.batch().mesh(),
            out.origins(),
        ],
    );
    let (reports, body) = raw.split_at(64 * jobs.len());
    let (points, rest) = body.split_at(out.positions().values().size() as usize / 4);
    let (words, origins) = rest.split_at(out.batch().mesh().size() as usize / 4);
    let batch = Batch::from_words(words.to_vec()).unwrap();
    jobs.iter()
        .enumerate()
        .map(|(i, &job)| {
            let at = |k: usize| {
                bytemuck::cast_slice::<u32, u8>(&reports[16 * (k * jobs.len() + i)..][..16])
            };
            let seam = SeamReport::from_bytes(at(0)).unwrap();
            let mut fallback = RefinementReport::from_bytes(at(1)).unwrap();
            let mut labels = ClassificationReport::from_bytes(at(2)).unwrap();
            let mut output = BooleanReport::from_bytes(at(3)).unwrap();
            let layout = batch.layout().meshes()[i];
            let mesh = batch.mesh(i).unwrap();
            assert_eq!((fallback.job, labels.job, output.job), (job, job, job));
            if output.status == S::Valid {
                let base = i as u32 * fallback.capacity;
                assert_eq!(
                    (fallback.base, labels.base, output.source_base),
                    (base, base, base)
                );
                assert_eq!(
                    (output.faces, output.vertices),
                    (layout.face_count, layout.vertex_count)
                );
                assert_eq!(mesh.surface_topology().unwrap().boundary_loops(), 0);
            }
            // These three offsets alone change with a job's slot.
            fallback.base = 0;
            labels.base = 0;
            output.source_base = 0;
            let positions = (0..layout.vertex_count)
                .map(|v| {
                    let j = 4 * (layout.vertex_base + v) as usize;
                    points[j..j + 4].try_into().unwrap()
                })
                .collect();
            let faces = (0..layout.face_count)
                .map(|f| mesh.face_vertices(f).unwrap())
                .collect();
            let origins =
                origins[layout.face_base as usize..][..layout.face_count as usize].to_vec();
            Row {
                seam,
                fallback,
                labels,
                output,
                positions,
                faces,
                origins,
            }
        })
        .collect()
}

fn prepare(lab: &Lab, shapes: &[Shape], jobs: &[PairJob]) -> Operands {
    let ids = jobs.iter().map(|j| (j.a, j.b)).collect::<Vec<_>>();
    let src = lab.operands(shapes, &ids, CANDIDATES);
    let mut e = lab.d.create_command_encoder(&Default::default());
    src.positions.mark_written(&mut e);
    src.solid.encode_capture(&mut e);
    src.solid.encode_validation(&mut e);
    lab.q.submit([e.finish()]);
    src
}

const CANDIDATES: u32 = 1024;

enum Schedule<'a> {
    Local,
    Mixed(&'a rounds::Loops, Box<(Intersections, Refinement)>),
    Shared(shared::Shared<'a>),
}

struct Attempt<'a> {
    input: wgpu::Buffer,
    plan: SeamPair,
    extra: Schedule<'a>,
}

impl<'a> Attempt<'a> {
    fn new(
        lab: &Lab,
        src: &Operands,
        jobs: &[PairJob],
        policy: BooleanCleanup,
        loops: Option<&'a rounds::Loops>,
    ) -> Self {
        let words = jobs.iter().map(|j| j.words()).collect::<Vec<_>>();
        let input = app::storage(&lab.d, "seam jobs", &words);
        let intersections = || {
            src.solid
                .intersections(&input, jobs.len() as u32, src.candidates)
                .unwrap()
        };
        let plan = intersections()
            .match_seams(src.slots, rounds::SNAP, policy, None)
            .unwrap();
        let extra = loops.map_or(Schedule::Local, |passes| {
            let cuts = intersections();
            let split = cuts.corefine(src.slots).unwrap();
            assert!(!split.benchmark_index_bound());
            Schedule::Mixed(passes, Box::new((cuts, split)))
        });
        Self { input, plan, extra }
    }

    fn shared(
        lab: &Lab,
        src: &Operands,
        jobs: &[PairJob],
        policy: BooleanCleanup,
        passes: &'a shared::Passes,
    ) -> Self {
        Self {
            extra: Schedule::Shared(shared::Shared::new(
                lab,
                jobs.len() as u32,
                src.candidates,
                passes,
            )),
            ..Self::new(lab, src, jobs, policy, None)
        }
    }

    fn encode(&self, e: &mut wgpu::CommandEncoder, src: &Operands, op: Op) -> CheckedMesh {
        let pair = match &self.extra {
            Schedule::Local => self.plan.encode(e),
            Schedule::Mixed(passes, buffers) => self.plan.benchmark_loops(e, |e, buffers_in| {
                passes.encode(e, buffers_in, &buffers.0, &buffers.1);
            }),
            Schedule::Shared(work) => {
                work.encode(e, &self.plan);
                self.plan.pair()
            }
        };
        pair.construct(op, src.slots + 1400)
            .unwrap()
            .encode(e)
            .prepare_geometry()
            .unwrap()
            .validate_solid()
            .unwrap()
            .encode(e)
    }

    fn run(&self, lab: &Lab, src: &Operands, jobs: &[PairJob], op: Op) -> Vec<Row> {
        let mut e = lab.d.create_command_encoder(&Default::default());
        let out = self.encode(&mut e, src, op);
        read(lab, e, &self.plan, &out, jobs)
    }

    // Read the extra reports outside timing. Check both strides, even
    // for masked slots that cannot publish any residual rows.
    fn residual(
        &self,
        lab: &Lab,
        src: &Operands,
        rows: &[Row],
    ) -> Vec<(PairReport, RefinementReport)> {
        let Schedule::Mixed(_, buffers) = &self.extra else {
            unreachable!()
        };
        let (cuts, split) = &**buffers;
        let e = lab.d.create_command_encoder(&Default::default());
        let raw = app::finish(&lab.d, &lab.q, e, &[cuts.reports(), split.reports()]);
        let at = |i: usize| bytemuck::cast_slice::<u32, u8>(&raw[16 * i..][..16]);
        rows.iter()
            .enumerate()
            .map(|(i, row)| {
                let c = PairReport::from_bytes(at(i)).unwrap();
                let v = RefinementReport::from_bytes(at(rows.len() + i)).unwrap();
                assert_eq!((c.job, v.job), (row.output.job, row.output.job));
                assert_eq!(
                    (c.base, c.capacity),
                    (i as u32 * src.candidates, src.candidates)
                );
                assert_eq!((v.base, v.capacity), (i as u32 * src.slots, src.slots));
                if v.status == R::NoPair {
                    assert_eq!(c.status, PairStatus::Resource);
                } else {
                    assert_eq!(c.status, PairStatus::Intersections);
                    assert!(c.count > 0 && c.count < row.seam.candidates);
                    if v.status == R::Verified {
                        assert_eq!(row.seam.status, SeamStatus::Matched);
                        assert_eq!(row.fallback.status, R::NoPair);
                        assert_eq!(v.checks, row.seam.contact_checks);
                        assert_eq!(v.pieces.iter().sum::<u32>(), row.labels.pieces);
                        assert!(row.seam.max_move <= rounds::SNAP);
                    } else {
                        assert_eq!(row.seam.status, SeamStatus::Incomplete);
                        assert_eq!(row.fallback.status, R::Verified);
                    }
                }
                (c, v)
            })
            .collect()
    }
}

#[test]
#[ignore = "strict Metal"]
fn public_slots() {
    let x = super::Experiment::new();
    let lab = &x.lab;
    let mut shapes = Vec::new();
    let mut jobs = Vec::new();
    for (name, s) in whole::combined_cases().into_iter().chain([(
        "seven",
        cleanup::shifted(adaptive::chains(make(4, 3, false), 7)),
    )]) {
        if !matches!(name, "offset_uneven" | "dual" | "offset_gap" | "seven") {
            continue;
        }
        let a = shapes.len() as u32;
        jobs.push(PairJob::new(a, a + 1, 1, 1));
        shapes.extend(s);
    }
    // Interleave invalid slots and a disjoint pair between working jobs.
    let [a, mut b] = make(4, 3, false);
    for p in &mut b.xyz {
        p[0] += 16.;
    }
    let id = shapes.len() as u32;
    shapes.extend([a, b]);
    jobs.insert(1, PairJob::new(0, 1, 1, 2));
    jobs.insert(3, PairJob::new(id, id + 1, 1, 1));
    jobs.insert(5, PairJob::new(0, 0, 1, 1));
    let src = prepare(lab, &shapes, &jobs);
    let expected = jobs
        .iter()
        .map(|&job| {
            let plan = Attempt::new(lab, &src, &[job], whole::policy(), None);
            let row = plan.run(lab, &src, &[job], Op::Difference).pop().unwrap();
            row.audit();
            row
        })
        .collect::<Vec<_>>();
    let mut edits = expected
        .iter()
        .filter(|row| row.seam.status == SeamStatus::Matched)
        .map(|row| (row.seam.inserted, row.seam.short_collapses))
        .collect::<Vec<_>>();
    edits.sort_unstable();
    assert_eq!(edits, [(0, 0), (2, 30), (28, 0)]);
    assert!(
        expected
            .iter()
            .any(|row| row.seam.status == SeamStatus::Incomplete
                && row.fallback.status == R::Verified)
    );
    assert_eq!(
        expected
            .iter()
            .filter(|row| row.seam.status == SeamStatus::NoCandidate)
            .count(),
        3
    );
    for reverse in [false, true] {
        if reverse {
            jobs.reverse();
        }
        let plan = Attempt::new(lab, &src, &jobs, whole::policy(), None);
        for _ in 0..2 {
            for (i, row) in plan
                .run(lab, &src, &jobs, Op::Difference)
                .iter()
                .enumerate()
            {
                row.same(&expected[if reverse { jobs.len() - 1 - i } else { i }]);
            }
        }
    }
}

fn collision() -> [Shape; 2] {
    let [a, b] = early::cavity();
    [a, b.block([9.125, 7.75, 7.75], [9.5, 8.25, 8.25], false)]
}

#[test]
#[ignore = "strict Metal"]
fn mixed_slots() {
    let mut x = super::Experiment::new();
    let lab = &mut x.lab;
    let passes = rounds::Loops::new(&lab.d);
    let together = shared::Passes::new(&lab.d);
    let mixed = whole::variant(&lab.d, &["bench_loops"], None);
    let mut policy = whole::policy();
    policy.max_normal_change_degrees = 10.;
    let mut shapes = Vec::new();
    let mut jobs = Vec::new();
    let mut cases = whole::strips::cases();
    cases.push(("collision", collision()));
    let [a, mut b] = make(4, 3, false);
    for p in &mut b.xyz {
        p[0] += 16.;
    }
    cases.push(("disjoint", [a, b]));
    let names = [
        "self",
        "dual",
        "collision",
        "dual_gap",
        "stale",
        "disjoint",
        "opposite",
        "offset_uneven",
        "dual_chain",
        "nearby",
    ];
    for name in names {
        if name == "self" {
            jobs.push(PairJob::new(0, 0, 1, 1));
            continue;
        }
        if name == "stale" {
            jobs.push(PairJob::new(0, 1, 1, 2));
            continue;
        }
        let a = shapes.len() as u32;
        jobs.push(PairJob::new(a, a + 1, 1, 1));
        shapes.extend(
            cases
                .swap_remove(cases.iter().position(|(n, _)| *n == name).unwrap())
                .1,
        );
    }
    let original = prepare(lab, &shapes, &jobs);
    let baseline = Attempt::new(lab, &original, &jobs, policy, None);
    lab.runtime = mixed;
    let src = prepare(lab, &shapes, &jobs);
    for op in [Op::Difference, Op::Union, Op::Intersection] {
        let control = baseline.run(lab, &original, &jobs, op);
        let expected = jobs
            .iter()
            .enumerate()
            .map(|(i, &job)| {
                let attempt = Attempt::new(lab, &src, &[job], policy, Some(&passes));
                let mut rows = attempt.run(lab, &src, &[job], op);
                let (_, v) = attempt.residual(lab, &src, &rows)[0];
                let row = rows.pop().unwrap();
                row.audit();
                let name = names[i];
                assert_eq!(
                    row.output.status == S::Valid,
                    !matches!(name, "stale" | "self"),
                    "{name} {op:?} {:?}",
                    row.output
                );
                match name {
                    "dual" | "dual_gap" => {
                        assert_eq!(v.status, R::Verified);
                        assert_eq!(control[i].fallback.status, R::Verified);
                        assert_eq!(control[i].output.status, S::Valid);
                        assert!(row.labels.pieces < control[i].labels.pieces);
                        assert!((volume(&row.mesh()) - volume(&control[i].mesh())).abs() < 1e-6);
                    }
                    _ => {
                        assert_eq!(
                            v.status,
                            if name == "collision" {
                                R::Failed
                            } else {
                                R::NoPair
                            },
                            "{name}"
                        );
                        assert_eq!(
                            row.seam.status == SeamStatus::Matched,
                            matches!(name, "opposite" | "offset_uneven"),
                            "{name}"
                        );
                        row.same_result(&control[i]);
                    }
                }
                row
            })
            .collect::<Vec<_>>();
        // Rewrite the caller-owned job table after completion. A slot
        // changes from a partial weld to a full one and back, so stale
        // header tags and piece counts cannot hide on a repeated job.
        let attempt = Attempt::new(lab, &src, &jobs, policy, Some(&passes));
        let shared = Attempt::shared(lab, &src, &jobs, policy, &together);
        for reverse in [false, true, false] {
            let mut order = jobs.clone();
            if reverse {
                order.reverse();
            }
            let words = order.iter().map(|j| j.words()).collect::<Vec<_>>();
            for plan in [&attempt, &shared] {
                lab.q
                    .write_buffer(&plan.input, 0, bytemuck::cast_slice(&words));
            }
            for _ in 0..2 {
                let rows = attempt.run(lab, &src, &order, op);
                let residual = attempt.residual(lab, &src, &rows);
                let same = shared.run(lab, &src, &order, op);
                shared.check_shared(lab, &src, &same, &residual);
                shared::compare_rows(lab, &attempt.plan, &shared.plan, &same);
                for (a, b) in rows.iter().zip(&same) {
                    a.same(b);
                }
                for (i, row) in rows.iter().enumerate() {
                    let j = if reverse { order.len() - 1 - i } else { i };
                    row.same(&expected[j]);
                    assert_eq!(
                        residual[i].1.status,
                        match names[j] {
                            "dual" | "dual_gap" => R::Verified,
                            "collision" => R::Failed,
                            _ => R::NoPair,
                        }
                    );
                }
            }
        }
    }
}

// A refused ordinary full split must keep its original verdict instead
// of publishing NoPair from the masked pass or consuming the old weld.
#[test]
#[ignore = "strict Metal"]
fn shared_capacity() {
    let mut x = super::Experiment::new();
    let lab = &mut x.lab;
    let passes = rounds::Loops::new(&lab.d);
    let together = shared::Passes::new(&lab.d);
    lab.runtime = whole::variant(&lab.d, &["bench_loops"], None);
    let mut shapes = rounds::two_loops(4).to_vec();
    let slots = shapes.iter().map(|s| s.faces.len() as u32).sum::<u32>();
    shapes.extend(rounds::two_loops(8));
    let mut jobs = [PairJob::new(0, 1, 1, 1), PairJob::new(2, 3, 1, 1)];
    let mut src = prepare(lab, &shapes, &jobs);
    assert!(src.slots > slots);
    src.slots = slots + 1; // Force alignment padding at slot one.
    assert_ne!(src.slots % 4, 0, "slot one must require alignment padding");
    let separate = Attempt::new(lab, &src, &jobs, whole::policy(), Some(&passes));
    let shared = Attempt::shared(lab, &src, &jobs, whole::policy(), &together);
    for big in [1, 0] {
        let words = jobs.map(|j| j.words());
        for attempt in [&separate, &shared] {
            lab.q
                .write_buffer(&attempt.input, 0, bytemuck::cast_slice(&words));
        }
        let reference = separate.run(lab, &src, &jobs, Op::Difference);
        let residual = separate.residual(lab, &src, &reference);
        let rows = shared.run(lab, &src, &jobs, Op::Difference);
        shared.check_shared(lab, &src, &rows, &residual);
        for (a, b) in reference.iter().zip(&rows) {
            a.same(b);
            b.audit();
        }
        assert_eq!(rows[big].seam.status, SeamStatus::Limit);
        assert_eq!(rows[big].fallback.status, R::Capacity);
        assert_ne!(rows[big].output.status, S::Valid);
        assert_eq!(residual[1 - big].1.status, R::Verified);
        assert_eq!(rows[1 - big].output.status, S::Valid);
        jobs.reverse();
    }
}
