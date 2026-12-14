//! Common A minus B cases, controls and timing window for the split studies.
use super::super::super::super::{Sample, Timer};
use super::{Lab, Op, PairJob, Shape, app, placements, prepare, sat};
use crate::trials::{Operands, Output};
use mopmesh::workgroup::{BooleanReport, SplitPolicy, gpu::Runtime};

pub(super) type Case = (String, [Shape; 2], u32);

const CAPTURE_REFUSALS: [&str; 2] = ["oloid", "gear"];

// Guard the two exclusions directly. A change in input acceptance
// should reopen the matrix instead of silently changing the sample.
#[test]
#[ignore = "opt-in real meshes and strict Metal"]
fn capture_refusals() {
    use super::{PairStatus, S, SolidReport, SolidStatus};
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let mut lab = Lab::new();
    lab.runtime = Runtime::with_adaptive_verification(&lab.d);
    let mut checked = Vec::new();
    placements(|shapes, tags| {
        let name = tags[0].split(',').next().unwrap();
        if tags.len() != 1 || !CAPTURE_REFUSALS.contains(&name) {
            return;
        }
        let src = prepare(&lab, shapes, &[PairJob::new(0, 1, 1, 1)]);
        let e = lab.d.create_command_encoder(&Default::default());
        let raw = app::finish(&lab.d, &lab.q, e, &[src.solid.reports()]);
        let first = SolidReport::from_bytes(bytemuck::cast_slice(&raw[..8])).unwrap();
        assert_eq!(first.status, SolidStatus::CaptureFailed, "{name}");
        for policy in [
            SplitPolicy::Compact,
            SplitPolicy::Wide,
            SplitPolicy::Adaptive,
        ] {
            let o = difference(&lab, &src, src.slots, policy);
            assert!(matches!(
                o.pairs.status,
                PairStatus::NotSolid | PairStatus::Stale
            ));
            assert_ne!(o.boolean.status, S::Valid);
            assert!(o.shape.faces.is_empty() && o.shape.xyz.is_empty());
        }
        checked.push(name.to_owned());
    });
    assert_eq!(checked, CAPTURE_REFUSALS);
}

pub(super) fn corpus_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    placements(|shapes, tags| {
        if !tags[0].contains(",3,") || tags.len() != 3 {
            return;
        }
        for (tag, b) in tags.iter().zip(&shapes[1..]) {
            // The two original solid capture refusals are outside the study.
            if tag
                .split(',')
                .take(2)
                .any(|name| CAPTURE_REFUSALS.contains(&name))
            {
                continue;
            }
            let a = &shapes[0];
            let (n, contacts, _) = sat::contacts(a, b);
            if contacts != 0 {
                cases.push((tag.clone(), [a.clone(), b.clone()], n));
            }
        }
    });
    cases
}

pub(super) fn for_batches(
    cases: &[Case],
    mut run: impl FnMut(usize, &[Case], bool, Vec<Shape>, Vec<PairJob>),
) {
    let a = Shape::default().block([0.; 3], [2.; 3], false);
    let b = Shape::default().block([1., 0.5, 0.25], [3., 2.5, 2.25], false);
    let (n, _, _) = sat::contacts(&a, &b);
    let small = vec![(String::from("control,boxes,2,x"), [a, b], n); 32];
    for (batch, chunk) in cases.chunks(8).chain([small.as_slice()]).enumerate() {
        let boxes = chunk.len() == small.len();
        let shapes: Vec<_> = chunk.iter().flat_map(|(_, ab, _)| ab.clone()).collect();
        let jobs: Vec<_> = (0..chunk.len() as u32)
            .map(|i| PairJob::new(2 * i, 2 * i + 1, 1, 1))
            .collect();
        run(batch, chunk, boxes, shapes, jobs);
    }
}

pub(super) fn controls(
    lab: &mut Lab,
    runtimes: &[Runtime; 2],
    shapes: &[Shape],
    jobs: &[PairJob],
    candidates: u32,
) -> [Operands; 2] {
    runtimes.each_ref().map(|runtime| {
        lab.runtime = runtime.clone();
        let mut src = prepare(lab, shapes, jobs);
        src.candidates = candidates;
        src
    })
}

pub(super) fn singleton(
    lab: &mut Lab,
    runtimes: &[Runtime; 2],
    shapes: &[Shape],
    candidates: u32,
) -> [Operands; 2] {
    controls(
        lab,
        runtimes,
        shapes,
        &[PairJob::new(0, 1, 1, 1)],
        candidates,
    )
}

pub(super) fn measure(
    lab: &Lab,
    timer: &Timer,
    src: &Operands,
    cap: u32,
    expected: &[Output],
    policy: SplitPolicy,
) -> Sample {
    let start = timer.start();
    let mut e = lab.d.create_command_encoder(&Default::default());
    let classified = lab.classify_with(src, policy, &mut e);
    let out = classified
        .pair
        .construct(Op::Difference, cap)
        .unwrap()
        .encode(&mut e)
        .prepare_geometry()
        .unwrap()
        .validate_solid()
        .unwrap()
        .encode(&mut e);
    let raw = app::finish(&lab.d, &lab.q, e, &[out.reports()]);
    let sample = timer.stop(lab, start, false);
    assert_eq!(raw.len(), 16 * expected.len());
    for (words, result) in raw.as_chunks::<16>().0.iter().zip(expected) {
        let report =
            BooleanReport::from_bytes_with_layout(bytemuck::cast_slice(words), policy.layout())
                .unwrap();
        assert_eq!(report, result.boolean);
    }
    sample
}

pub(super) fn same_mesh(old: &Shape, new: &Shape) {
    assert_eq!(new.faces, old.faces);
    assert!(
        new.xyz
            .iter()
            .map(|p| p.map(f32::to_bits))
            .eq(old.xyz.iter().map(|p| p.map(f32::to_bits)))
    );
}

pub(super) fn difference(lab: &Lab, src: &Operands, cap: u32, policy: SplitPolicy) -> Output {
    let mut e = lab.d.create_command_encoder(&Default::default());
    let c = lab.classify_with(src, policy, &mut e);
    lab.select(&c, Op::Difference, cap, e).pop().unwrap()
}
