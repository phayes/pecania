//! Production GPU routes share exact cuts and a single verification per pair.
use super::super::super::super::Timer;
use super::diagonals::{corpus_cases, for_batches, same_mesh};
use super::{Lab, Op, PairStatus, R, S, app, prepare, sat};
use crate::trials::{Operands, Output};
use mopmesh::workgroup::{BooleanReport, RefinementFault, SplitPolicy as Policy};

const POLICIES: [Policy; 3] = [Policy::Compact, Policy::Wide, Policy::Adaptive];

#[test]
#[ignore = "strict Metal"]
fn reject_compact_experiment_with_wide_storage() {
    use super::super::super::super::{experiment, schedule};
    use mopmesh::workgroup::{
        PairJob,
        gpu::{Runtime, SetupError},
    };
    let mut lab = super::super::super::Experiment::new().lab;
    let job = PairJob::new(0, 1, 1, 1);
    let jobs = app::storage(&lab.d, "layout guard", &job.words());
    for runtime in [
        experiment(&lab.d, false),
        schedule(Runtime::new(&lab.d), "counts"),
    ] {
        lab.runtime = runtime;
        let src = prepare(&lab, &super::super::make(4, 3, false), &[job]);
        let handle = src.solid.intersections(&jobs, 1, 1).unwrap();
        for policy in [Policy::Wide, Policy::Adaptive] {
            assert!(matches!(
                handle.corefine_with_policy(src.slots, policy),
                Err(SetupError::IncompatibleBenchmarkLayout)
            ));
        }
    }
}

fn warm(lab: &Lab, src: &Operands, policy: Policy, cap: u32, retry: &mut Vec<bool>) -> Vec<Output> {
    let mut e = lab.d.create_command_encoder(&Default::default());
    let c = lab.classify_with(src, policy, &mut e);
    let (out, _) = lab.publish(&c, Op::Difference, cap, e, true);
    let rows = u64::from(src.slots) * out.len() as u64;
    let layout = policy.layout();
    assert_eq!(c.split.layout(), layout);
    assert_eq!(c.split.faces().size(), rows * layout.face_bytes());
    assert_eq!(c.split.links().size(), rows * layout.link_bytes());
    assert_eq!(
        c.pair.labels().size(),
        rows * u64::from(layout.pieces()) * 4
    );
    if policy == Policy::Adaptive {
        let mut e = lab.d.create_command_encoder(&Default::default());
        let first = c.split.benchmark_first_attempt(&mut e);
        let raw = app::finish(&lab.d, &lab.q, e, &[first]);
        for row in raw.as_chunks::<16>().0 {
            assert!(row[15] <= 1);
            if row[15] != 0 {
                assert_eq!((row[4], row[12]), (6, 2));
            }
            retry.push(row[15] == 1);
        }
    }
    out
}

fn compare(a: &Output, b: &Output) {
    assert_eq!(a.pairs, b.pairs);
    assert_eq!(a.split, b.split);
    assert_eq!(a.labels, b.labels);
    assert_eq!(a.boolean, b.boolean);
    same_mesh(&a.shape, &b.shape);
    assert_eq!(a.origins, b.origins);
    assert_eq!(a.weights, b.weights);
}

#[test]
#[ignore = "strict Metal"]
fn retry_gate() {
    use super::{PairJob, Shape};
    let lab = Lab::new();
    // Each through-hole adds eight corners to the same source face.
    // Three fit only wide, four overflow both widths. The close pair
    // is still disjoint but leaves a thin strip after subdivision.
    let slab = Shape::default().block([0., 0., 0.], [32., 32., 1.], false);
    let holes = |n, gap: f32| {
        let mut tools = Shape::default();
        for k in 0..n {
            let x = 8. + (2. + gap) * k as f32;
            tools = tools.block([x, 1., -1.], [x + 2., 3., 3.], false);
        }
        tools
    };
    let shapes = [
        slab,
        holes(4, 3.),
        holes(3, 3.),
        holes(3, 1. / 16384.),
        holes(2, 3.),
    ];
    let jobs = [1, 2, 3, 4].map(|b| PairJob::new(0, b, 1, 1));
    let src = prepare(&lab, &shapes, &jobs);
    let mut retry = Vec::new();
    let [small, large, auto] = POLICIES.map(|p| warm(&lab, &src, p, 400, &mut retry));
    for i in 0..4 {
        eprintln!(
            "GATE,{i},{:?},{:?},{:?},{}",
            small[i].split.failure, large[i].split.failure, auto[i].split.failure, retry[i]
        );
        compare(if retry[i] { &large[i] } else { &small[i] }, &auto[i]);
    }
    assert_eq!(retry, [false, true, true, false]);
    assert_eq!(
        auto[0].split.failure.unwrap().1,
        RefinementFault::TooManyVertices
    );
    assert_eq!(auto[2].split.failure.unwrap().1, RefinementFault::Precision);
    for i in [1, 3] {
        assert_eq!(auto[i].boolean.status, S::Valid);
        sat::check(&auto[i].shape);
    }
}

#[test]
#[ignore = "opt-in real meshes and strict Metal"]
fn batched_width() {
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let lab = super::super::super::Experiment::new().lab;
    let timer = Timer::new(&lab.d);
    let cases = corpus_cases();
    let repeats = std::env::var("MOPMESH_WIDTH").map_or(0, |x| x.parse::<usize>().unwrap());
    println!("WIDTH,batch,pairs,mode,repeat,wall,cuts,split,verify,classify");
    for_batches(&cases, |batch, chunk, boxes, shapes, jobs| {
        let mut src = prepare(&lab, &shapes, &jobs);
        src.candidates = chunk.iter().map(|c| c.2).max().unwrap();
        let cap = if boxes { 96 } else { src.slots + 1400 };
        let mut retry = Vec::new();
        let outputs = POLICIES.map(|p| warm(&lab, &src, p, cap, &mut retry));
        let [small, large, auto] = &outputs;
        assert_eq!(auto[0].pair_bytes, large[0].pair_bytes);
        println!(
            "RESERVED,{batch},{},{},{}",
            src.slots, small[0].pair_bytes, auto[0].pair_bytes
        );
        for (i, (tag, _, n)) in chunk.iter().enumerate() {
            let (a, b, r) = (&small[i], &large[i], &auto[i]);
            assert_eq!(r.pairs.status, PairStatus::Intersections);
            assert_eq!(r.pairs.count, *n);
            assert_eq!(r.split.base, i as u32 * src.slots);
            assert_eq!(r.split.capacity, src.slots);
            if retry[i] {
                assert!(matches!(
                    a.split.failure,
                    Some((_, RefinementFault::TooManyVertices))
                ));
                compare(b, r);
            } else {
                compare(a, r);
            }
            if b.boolean.status == S::Valid {
                compare(b, r);
                sat::check(&r.shape);
            } else {
                assert!(!boxes);
                assert_eq!(r.split.status, R::Failed);
                assert!(r.shape.faces.is_empty() && r.shape.xyz.is_empty());
            }
            println!(
                "ROUTE,{batch},{tag},{},{},{},{}",
                a.boolean.faces,
                b.boolean.faces,
                r.boolean.faces,
                u32::from(retry[i])
            );
        }
        // All six orders to balance position and the preceding mode.
        for round in 0..repeats {
            for k in 0..3 {
                let m = (round + k * (1 + round / 3 % 2)) % 3;
                let p = POLICIES[m];
                let start = timer.start();
                let mut e = lab.d.create_command_encoder(&Default::default());
                let c = lab.classify_with(&src, p, &mut e);
                let out = c.pair.select(Op::Difference, cap).unwrap().encode(&mut e);
                let raw = app::finish(&lab.d, &lab.q, e, &[out.reports()]);
                let t = timer.stop(&lab, start, false);
                assert_eq!(raw.len(), 16 * chunk.len());
                for (words, expected) in raw.as_chunks::<16>().0.iter().zip(&outputs[m]) {
                    assert_eq!(
                        BooleanReport::from_bytes_with_layout(
                            bytemuck::cast_slice(words),
                            p.layout()
                        ),
                        Some(expected.boolean)
                    );
                }
                println!(
                    "WIDTH,{batch},{},{p:?},{round},{:.6},{:.6},{:.6},{:.6},{:.6}",
                    chunk.len(),
                    t.wall,
                    t.cuts,
                    t.split,
                    t.verify,
                    t.classify
                );
            }
        }
    });
}

// Group the recovered jobs together, with a known compact success in
// slot zero. Every recovery therefore uses a nonzero base. Exercise
// adaptive verification, reuse and typed readback on the same split.
#[test]
#[ignore = "opt-in real meshes and strict Metal"]
fn wide_operations() {
    use crate::trials::volume;
    use mopmesh::workgroup::{PairJob, gpu::Runtime};
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let mut lab = super::super::super::Experiment::new().lab;
    lab.runtime = Runtime::with_adaptive_verification(&lab.d);
    let mut selected = Vec::new();
    for (tag, ab, n) in corpus_cases() {
        let faces = match tag.as_str() {
            "bunny,teapot,3,x" => 1562,
            "bunny,spacer,3,y" => 1104,
            "spot,cable,3,x" => 1256,
            "spot,roller,3,x" => 914,
            "holder,spacer,3,z" => 1142,
            _ => continue,
        };
        selected.push((tag, ab, n, faces));
    }
    let bunny = std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1");
    assert_eq!(selected.len(), if bunny { 5 } else { 3 });
    let a = super::Shape::default().block([0.; 3], [2.; 3], false);
    let b = super::Shape::default().block([1., 0.5, 0.25], [3., 2.5, 2.25], false);
    let candidates = sat::contacts(&a, &b).0;
    selected.insert(0, ("boxes".to_string(), [a, b], candidates, 48));
    let shapes: Vec<_> = selected
        .iter()
        .flat_map(|(_, ab, _, _)| ab.clone())
        .collect();
    let jobs: Vec<_> = (0..selected.len() as u32)
        .map(|i| PairJob::new(2 * i, 2 * i + 1, 1, 1))
        .collect();
    let mut src = prepare(&lab, &shapes, &jobs);
    src.candidates = selected.iter().map(|s| s.2).max().unwrap();
    let cap = src.slots + 1400;
    let mut e = lab.d.create_command_encoder(&Default::default());
    let c = lab.classify_with(&src, Policy::Adaptive, &mut e);
    assert!(c.split.benchmark_index_bound());
    let mut split = c.split.prepare_readback().unwrap();
    let mut labels = c.pair.prepare_readback().unwrap();
    split.encode(&mut e).unwrap();
    labels.encode(&mut e).unwrap();
    lab.q.submit([e.finish()]);
    let results = [
        Op::Union,
        Op::Intersection,
        Op::Difference,
        Op::ReverseDifference,
    ]
    .map(|op| {
        let e = lab.d.create_command_encoder(&Default::default());
        lab.select(&c, op, cap, e)
    });
    let splits = split.try_readback().unwrap().unwrap();
    let reports = labels.try_readback().unwrap().unwrap();
    for (i, (tag, [a, b], _, faces)) in selected.iter().enumerate() {
        assert_eq!(results[2][i].boolean.faces, *faces, "{tag}");
        let [u, intersection, ab, ba] = results.each_ref().map(|batch| {
            let r = &batch[i];
            assert_eq!(r.split, splits[i]);
            assert_eq!(r.labels, reports[i]);
            assert_eq!(r.boolean.status, S::Valid, "{tag}");
            sat::check(&r.shape);
            r.volume
        });
        let va = volume(a);
        let vb = volume(b);
        let residual = (u + intersection - va - vb)
            .abs()
            .max((ab + intersection - va).abs())
            .max((ba + intersection - vb).abs());
        println!(
            "ALL,{tag},{},{},{},{},{residual:e}",
            results[0][i].boolean.faces,
            results[1][i].boolean.faces,
            faces,
            results[3][i].boolean.faces
        );
        assert!(residual <= 1e-6 * (va + vb));
    }
    // A second run sees old success bytes in the suffix of each lane.
    let mut e = lab.d.create_command_encoder(&Default::default());
    c.split.encode(&mut e);
    c.pair.encode(&mut e);
    for (a, b) in lab
        .select(&c, Op::Difference, cap, e)
        .iter()
        .zip(&results[2])
    {
        compare(a, b);
    }
    let mut e = lab.d.create_command_encoder(&Default::default());
    src.solid.surface().encode(&mut e);
    c.split.encode(&mut e);
    c.pair.encode(&mut e);
    for o in lab.select(&c, Op::Difference, cap, e) {
        assert_eq!(o.split.status, R::Stale);
        assert_ne!(o.boolean.status, S::Valid);
        assert!(o.shape.faces.is_empty() && o.shape.xyz.is_empty());
    }
}
