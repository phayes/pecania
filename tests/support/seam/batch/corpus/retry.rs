//! Read only the compact result and split report to decide on a second
//! submission. Every retry uses the same exact cuts and live captures.
use super::super::super::super::{Sample, Timer};
use super::diagonals::splitter;
use super::differences::{corpus_cases, difference, measure, same_mesh, singleton};
use super::{Lab, Op, PairStatus, R, RefinementReport, S, app, sat};
use crate::trials::{Operands, Output};
use mopmesh::workgroup::{BooleanReport, RefinementFault, SplitPolicy};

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

fn audit(lab: &Lab, src: &Operands, cap: u32) -> Choice {
    let mut e = lab.d.create_command_encoder(&Default::default());
    let compact = lab.classify(src, false, &mut e);
    let result = lab.select(&compact, Op::Difference, cap, e).pop().unwrap();
    let first = result.split;
    let output = if retry(first) {
        assert!(result.shape.faces.is_empty() && result.shape.xyz.is_empty());
        let mut e = lab.d.create_command_encoder(&Default::default());
        let expanded = compact.retry_wide(src.slots, &mut e);
        let out = lab.select(&expanded, Op::Difference, cap, e).pop().unwrap();
        assert_eq!(result.pairs, out.pairs);
        out
    } else {
        result
    };
    Choice { first, output }
}

fn timed(lab: &Lab, timer: &Timer, src: &Operands, cap: u32, reference: &Choice) -> Sample {
    let start = timer.start();
    let mut e = lab.d.create_command_encoder(&Default::default());
    let compact = lab.classify(src, false, &mut e);
    let out = compact
        .pair
        .construct(Op::Difference, cap)
        .unwrap()
        .encode(&mut e)
        .prepare_geometry()
        .unwrap()
        .validate_solid()
        .unwrap()
        .encode(&mut e);
    let raw = app::finish(&lab.d, &lab.q, e, &[out.reports(), compact.split.reports()]);
    let first = RefinementReport::from_bytes(bytemuck::cast_slice(&raw[16..])).unwrap();
    let again = retry(first);
    let report = if again {
        drop(out);
        let mut e = lab.d.create_command_encoder(&Default::default());
        let expanded = compact.retry_wide(src.slots, &mut e);
        let out = expanded
            .pair
            .construct(Op::Difference, cap)
            .unwrap()
            .encode(&mut e)
            .prepare_geometry()
            .unwrap()
            .validate_solid()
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
        BooleanReport::from_bytes_with_layout(
            bytemuck::cast_slice(&report),
            if again {
                SplitPolicy::Wide
            } else {
                SplitPolicy::Compact
            }
            .layout()
        )
        .unwrap(),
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
    let runtimes = [lab.runtime.clone(), splitter(&lab, "bench_width_hint")];
    let policies = [SplitPolicy::Compact, SplitPolicy::Wide];
    let modes = ["compact", "wide", "retry", "hint"];
    println!("ROUTE,a,b,extent,axis,slots,veto,compact,wide,retry,hint,small_bytes,large_bytes");
    println!("RETRY,a,b,extent,axis,mode,round,faces,wall,cuts,split,verify,classify");
    for (tag, inputs, boxes) in corpus_cases() {
        let src = singleton(&mut lab, &runtimes, &inputs, boxes);
        let slots = src[0].slots;
        let cap = slots + 1400;
        let [old, always] = policies.map(|p| difference(&lab, &src[0], cap, p));
        assert_eq!(old.pairs.status, PairStatus::Intersections, "{tag}");
        let plain = audit(&lab, &src[0], cap);
        let hint = audit(&lab, &src[1], cap);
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
            assert_eq!(r.split.capacity, slots);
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
                    0 | 1 => measure(
                        &lab,
                        &timer,
                        &src[0],
                        cap,
                        std::slice::from_ref(results[m]),
                        policies[m],
                    ),
                    2 => timed(&lab, &timer, &src[0], cap, &plain),
                    _ => timed(&lab, &timer, &src[1], cap, &hint),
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
}
