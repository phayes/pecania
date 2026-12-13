//! Compare repeated encodes and permuted pair slots against singleton runs.
use super::{
    Batch, BooleanReport, ClassificationReport, Lab, Op, PairJob, R, RefinementReport, S,
    SeamReport, SeamStatus, Shape, adaptive, app, cleanup, make, rounds, sat, wgpu, whole,
};
use crate::trials::Operands;
use mopmesh::workgroup::gpu::{BooleanOutput, SeamPair};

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
        let mesh = Shape {
            faces: self.faces.clone(),
            xyz: self
                .positions
                .iter()
                .map(|v| v.map(f32::from_bits))
                .collect(),
        };
        sat::check(&mesh);
    }

    fn same(&self, other: &Self) {
        assert_eq!(self.seam, other.seam);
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
    out: &BooleanOutput,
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
    let src = lab.operands(shapes, &ids, 4096);
    let mut e = lab.d.create_command_encoder(&Default::default());
    src.positions.mark_written(&mut e);
    src.solid.encode(&mut e);
    lab.q.submit([e.finish()]);
    src
}

fn plan(lab: &Lab, src: &Operands, jobs: &[PairJob]) -> SeamPair {
    let words = jobs.iter().map(|j| j.words()).collect::<Vec<_>>();
    let input = app::storage(&lab.d, "seam jobs", &words);
    src.solid
        .intersections(&input, jobs.len() as u32, 4096)
        .unwrap()
        .match_seams(src.slots, rounds::SNAP, whole::policy(), None)
        .unwrap()
}

fn run(lab: &Lab, plan: &SeamPair, src: &Operands, jobs: &[PairJob]) -> Vec<Row> {
    let mut e = lab.d.create_command_encoder(&Default::default());
    let pair = plan.encode(&mut e);
    let out = pair
        .select(Op::Difference, src.slots + 1400)
        .unwrap()
        .encode(&mut e);
    read(lab, e, plan, &out, jobs)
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
            let plan = plan(lab, &src, &[job]);
            let row = run(lab, &plan, &src, &[job]).pop().unwrap();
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
        let plan = plan(lab, &src, &jobs);
        for _ in 0..2 {
            for (i, row) in run(lab, &plan, &src, &jobs).iter().enumerate() {
                row.same(&expected[if reverse { jobs.len() - 1 - i } else { i }]);
            }
        }
    }
}
