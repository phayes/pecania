//! Read only the compact result and split report to decide on a second
//! submission. Every retry uses the same exact cuts and live captures.
use super::super::super::super::{Sample, Timer};
use super::diagonals::{measure, same_mesh, splitter, wider};
use super::{Lab, Op, PairJob, PairStatus, R, RefinementReport, S, app, placements, prepare, sat};
use crate::trials::{Operands, Output};
use mopmesh::workgroup::{BooleanReport, RefinementFault, gpu::Runtime};

fn dense(r: RefinementReport) -> bool {
    r.status == R::Failed && matches!(r.failure, Some((_, RefinementFault::TooManyVertices)))
}

fn retry(r: RefinementReport) -> bool {
    if !dense(r) {
        return false;
    }
    // Normal compact reports have zero checks at this point. In the
    // hint variant these two bits are the per-lane veto observations.
    assert!(r.checks < 4);
    r.checks == 0
}

struct Choice {
    first: RefinementReport,
    output: Output,
}

fn audit(lab: &Lab, src: &Operands, wide: &Runtime, cap: u32) -> Choice {
    let mut e = lab.d.create_command_encoder(&Default::default());
    let compact = lab.classify(src, false, &mut e);
    let result = lab.select(&compact, Op::Difference, cap, e).pop().unwrap();
    let first = result.split;
    let output = if retry(first) {
        assert!(result.shape.faces.is_empty() && result.shape.xyz.is_empty());
        let mut e = lab.d.create_command_encoder(&Default::default());
        let expanded = compact.retry_wide(wide, src.slots, &mut e);
        let out = lab.select(&expanded, Op::Difference, cap, e).pop().unwrap();
        assert_eq!(result.pairs, out.pairs);
        out
    } else {
        result
    };
    Choice { first, output }
}

fn timed(
    lab: &Lab,
    timer: &Timer,
    src: &Operands,
    wide: &Runtime,
    cap: u32,
    reference: &Choice,
) -> Sample {
    let start = timer.start();
    let mut e = lab.d.create_command_encoder(&Default::default());
    let compact = lab.classify(src, false, &mut e);
    let out = compact
        .pair
        .select(Op::Difference, cap)
        .unwrap()
        .encode(&mut e);
    let raw = app::finish(&lab.d, &lab.q, e, &[out.reports(), compact.split.reports()]);
    let first = RefinementReport::from_bytes(bytemuck::cast_slice(&raw[16..])).unwrap();
    let again = retry(first);
    let report = if again {
        drop(out);
        let mut e = lab.d.create_command_encoder(&Default::default());
        let expanded = compact.retry_wide(wide, src.slots, &mut e);
        let out = expanded
            .pair
            .select(Op::Difference, cap)
            .unwrap()
            .encode(&mut e);
        app::finish(&lab.d, &lab.q, e, &[out.reports()])
    } else {
        raw[..16].to_vec()
    };
    let sample = timer.stop_attempts(lab, start, 1 + usize::from(again));
    assert_eq!(first, reference.first);
    if again {
        let failed = BooleanReport::from_bytes(bytemuck::cast_slice(&raw[..16])).unwrap();
        assert_eq!(failed.status, S::NoPair);
        assert_eq!(failed.faces, 0);
    }
    assert_eq!(
        BooleanReport::from_bytes(bytemuck::cast_slice(&report)).unwrap(),
        reference.output.boolean
    );
    sample
}

#[test]
#[ignore = "opt-in real meshes and strict Metal"]
fn compare_retries() {
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let mut lab = super::super::super::Experiment::new().lab;
    let timer = Timer::new(&lab.d);
    let repeats = std::env::var("MOPMESH_RETRIES").map_or(0, |s| s.parse::<usize>().unwrap());
    let runtimes = [
        lab.runtime.clone(),
        wider(&lab),
        splitter(&lab, "bench_width_hint"),
    ];
    let expanded = &runtimes[1];
    let modes = ["compact", "wide", "retry", "hint"];
    println!("ROUTE,a,b,extent,axis,slots,veto,compact,wide,retry,hint,small_bytes,large_bytes");
    println!("RETRY,a,b,extent,axis,mode,round,faces,wall,cuts,split,verify,classify");
    placements(|shapes, tags| {
        if tags.len() != 3 || !tags[0].contains(",3,") {
            return;
        }
        for (tag, b) in tags.iter().zip(&shapes[1..]) {
            let (boxes, contacts, _) = sat::contacts(&shapes[0], b);
            if contacts == 0 {
                continue;
            }
            let inputs = [shapes[0].clone(), b.clone()];
            let mut src = runtimes.each_ref().map(|rt| {
                lab.runtime = rt.clone();
                let mut s = prepare(&lab, &inputs, &[PairJob::new(0, 1, 1, 1)]);
                s.candidates = boxes;
                s
            });
            let slots = src[0].slots;
            let cap = slots + 1400;
            let old = lab.run(&src[0], Op::Difference, cap, false).pop().unwrap();
            if old.pairs.status != PairStatus::Intersections {
                continue;
            }
            src[1].slots = (slots * 59).div_ceil(43);
            let always = lab.run(&src[1], Op::Difference, cap, false).pop().unwrap();
            let plain = audit(&lab, &src[0], expanded, cap);
            let hint = audit(&lab, &src[2], expanded, cap);
            assert_eq!(plain.first, old.split);
            let mut ordinary = hint.first;
            let mut veto = 0;
            if dense(old.split) {
                assert_eq!(old.split.checks, 0);
                veto = ordinary.checks;
                ordinary.checks = 0;
            }
            assert_eq!(ordinary, old.split, "{tag}");
            for path in [&plain, &hint] {
                let result = &path.output;
                let control = if retry(path.first) { &always } else { &old };
                assert_eq!(result.pairs, control.pairs);
                if retry(path.first) {
                    assert_eq!(result.split, control.split);
                } else {
                    assert_eq!(result.split, path.first);
                }
                assert_eq!(result.labels, control.labels);
                assert_eq!(result.boolean, control.boolean);
                assert_eq!(result.pair_bytes, control.pair_bytes);
                same_mesh(&result.shape, &control.shape);
            }
            let results = [&old, &always, &plain.output, &hint.output];
            for r in results {
                assert_eq!(r.pairs, old.pairs);
                assert_eq!(r.split.base, 0);
                assert!(r.split.capacity >= slots);
                assert!(matches!(r.split.status, R::Failed | R::Verified));
                assert!(r.labels.first.is_none());
                assert_eq!(r.split.status == R::Verified, r.boolean.status == S::Valid);
                if r.boolean.status == S::Valid {
                    sat::check(&r.shape);
                } else {
                    assert!(r.shape.faces.is_empty() && r.shape.xyz.is_empty());
                }
            }
            if old.boolean.status == S::Valid {
                assert_eq!(always.boolean.status, S::Valid);
                same_mesh(&old.shape, &always.shape);
            }
            for r in [&plain.output, &hint.output] {
                assert_eq!(
                    r.boolean.status, always.boolean.status,
                    "lost recovery {tag}"
                );
                same_mesh(&r.shape, &always.shape);
            }
            println!(
                "ROUTE,{tag},{slots},{veto},{},{},{},{},{},{}",
                old.boolean.faces,
                always.boolean.faces,
                plain.output.boolean.faces,
                hint.output.boolean.faces,
                old.pair_bytes,
                always.pair_bytes
            );
            for round in 0..repeats {
                for j in 0..4 {
                    let m = (round + j) % 4;
                    let t = match m {
                        0 | 1 => {
                            measure(&lab, &timer, &src[m], cap, std::slice::from_ref(results[m]))
                        }
                        2 => timed(&lab, &timer, &src[0], expanded, cap, &plain),
                        _ => timed(&lab, &timer, &src[2], expanded, cap, &hint),
                    };
                    println!(
                        "RETRY,{tag},{},{round},{},{:.6},{:.6},{:.6},{:.6},{:.6}",
                        modes[m],
                        results[m].boolean.faces,
                        t.wall,
                        t.cuts,
                        t.split,
                        t.verify,
                        t.classify
                    );
                }
            }
        }
    });
}

// Independent of the timed study. Exercise the five recoveries from
// docs/boolean_capacity.csv without re-cutting or reclassifying per op.
#[test]
#[ignore = "opt-in real meshes and strict Metal"]
fn recovered_operations() {
    use crate::trials::volume;
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let mut lab = super::super::super::Experiment::new().lab;
    let expanded = wider(&lab);
    lab.runtime = splitter(&lab, "bench_width_hint");
    let mut tested = 0;
    placements(|shapes, tags| {
        for (tag, b) in tags.iter().zip(&shapes[1..]) {
            let expected = match tag.as_str() {
                "bunny,teapot,3,x" => 1562,
                "bunny,spacer,3,y" => 1104,
                "spot,cable,3,x" => 1256,
                "spot,roller,3,x" => 914,
                "holder,spacer,3,z" => 1142,
                _ => continue,
            };
            let a = &shapes[0];
            let mut src = prepare(&lab, &[a.clone(), b.clone()], &[PairJob::new(0, 1, 1, 1)]);
            src.candidates = sat::contacts(a, b).0;
            let cap = src.slots + 1400;
            let mut e = lab.d.create_command_encoder(&Default::default());
            let compact = lab.classify(&src, false, &mut e);
            let report = app::finish(&lab.d, &lab.q, e, &[compact.split.reports()]);
            assert!(retry(
                RefinementReport::from_bytes(bytemuck::cast_slice(&report)).unwrap()
            ));
            let mut e = lab.d.create_command_encoder(&Default::default());
            let wide = compact.retry_wide(&expanded, src.slots, &mut e);
            lab.q.submit([e.finish()]);
            let result = [
                Op::Union,
                Op::Intersection,
                Op::Difference,
                Op::ReverseDifference,
            ]
            .map(|op| {
                let e = lab.d.create_command_encoder(&Default::default());
                let o = lab.select(&wide, op, cap, e).pop().unwrap();
                assert_eq!(o.split.status, R::Verified, "{tag}");
                assert_eq!(o.boolean.status, S::Valid, "{tag} {op:?}");
                sat::check(&o.shape);
                (o.boolean.faces, o.volume)
            });
            let [u, i, ab, ba] = result.map(|(_, v)| v);
            assert_eq!(result[2].0, expected);
            let va = volume(a);
            let vb = volume(b);
            let residual = (u + i - va - vb)
                .abs()
                .max((ab + i - va).abs())
                .max((ba + i - vb).abs());
            println!(
                "FOUR,{tag},{},{},{},{},{residual:e}",
                result[0].0, result[1].0, result[2].0, result[3].0
            );
            assert!(residual <= 1e-6 * (va + vb), "{tag} {residual}");
            // Recapture invalidates even a previously successful retry.
            let mut e = lab.d.create_command_encoder(&Default::default());
            src.solid.surface().encode(&mut e);
            wide.split.encode(&mut e);
            wide.pair.encode(&mut e);
            let stale = lab.select(&wide, Op::Difference, cap, e).pop().unwrap();
            assert_eq!(stale.split.status, R::Stale);
            assert_ne!(stale.boolean.status, S::Valid);
            assert!(stale.shape.faces.is_empty() && stale.shape.xyz.is_empty());
            tested += 1;
        }
    });
    let bunny = std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1");
    assert_eq!(tested, if bunny { 5 } else { 3 });
}

#[test]
#[ignore = "strict Metal, width layout guard"]
fn reject_mixed_width() {
    use mopmesh::workgroup::gpu::SetupError::IncompatibleBenchmarkLayout;
    let lab = Lab::new();
    let wide = wider(&lab);
    let job = PairJob::new(0, 1, 1, 1);
    let src = prepare(&lab, &super::super::make(4, 3, false), &[job]);
    let jobs = app::storage(&lab.d, "layout guard", &[job.words(), job.words()]);
    // These handles are never encoded. Reject before any dispatch.
    let single = src.solid.intersections(&jobs, 1, 1).unwrap();
    assert!(matches!(
        single.benchmark_wide_singleton(&lab.runtime, src.slots),
        Err(IncompatibleBenchmarkLayout)
    ));
    assert!(matches!(
        single.benchmark_wide_singleton(&wide, u32::MAX),
        Err(IncompatibleBenchmarkLayout)
    ));
    let batch = src.solid.intersections(&jobs, 2, 1).unwrap();
    assert!(matches!(
        batch.benchmark_wide_singleton(&wide, src.slots),
        Err(IncompatibleBenchmarkLayout)
    ));
}
