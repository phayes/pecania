//! Measure the seam proposal before paying for a residual or fallback
//! Boolean. Only replay promising jobs, once from their original captures.
use super::super::{Attempt, Schedule, shared};
use super::differences::corpus_cases;
use super::{
    Lab, Op, PairJob, S, SeamStatus, Shape, app, collision, prepare, rounds, route, sat, whole,
};
use mopmesh::workgroup::gpu::{Runtime, SeamReport};

const BUDGETS: [f32; 4] = [0.1, 0.2, 0.4, 0.8];

fn test_case(
    lab: &Lab,
    passes: &shared::Passes,
    mode: &str,
    tag: &str,
    shapes: &[Shape; 2],
    boxes: u32,
    budgets: &[f32],
) {
    let jobs = [PairJob::new(0, 1, 1, 1)];
    let mut src = prepare(lab, shapes, &jobs);
    src.candidates = boxes;
    let words = app::storage(&lab.d, "drift", &jobs[0].words());
    let mut policy = whole::policy();
    policy.max_normal_change_degrees = if tag.starts_with("control,") {
        10.
    } else {
        30.
    };
    for &budget in budgets {
        let make = || {
            src.solid
                .intersections(&words, 1, boxes)
                .unwrap()
                .match_seams(src.slots, budget, policy, None)
                .unwrap()
        };
        let plan = make();
        let mut e = lab.d.create_command_encoder(&Default::default());
        plan.benchmark_try_seam(&mut e);
        let data = app::finish(
            &lab.d,
            &lab.q,
            e,
            &[plan.benchmark_proposal(), plan.reports()],
        );
        let partial = mode == "partial" && data[0] == 0 && data[15] > 0;
        let zip = &data[16..32];
        assert_eq!(zip[1], boxes);
        // NEEDS_RESIDUAL (9) is private to the benchmark, before
        // seam_commit. Never feed this state to the public decoder.
        let (status, matched) = if zip[0] == 9 {
            assert!(partial);
            (String::from("NeedsResidual"), false)
        } else {
            let r = SeamReport::from_bytes(bytemuck::cast_slice(zip))
                .unwrap_or_else(|| panic!("{tag} {mode} {budget} {zip:?}"));
            (format!("{:?}", r.status), r.status == SeamStatus::Matched)
        };
        let gate = if data[0] == 0 {
            if partial { "partial" } else { "whole" }
        } else {
            "none"
        };
        let mut path = "none";
        let mut checked = String::new();
        let mut audit = String::new();
        let mut travel = String::new();
        if partial || matched {
            // The first pass may mask candidate rows. A fresh plan avoids
            // using its uncommitted workspace as a verified subdivision.
            let extra = if mode == "partial" {
                Schedule::Shared(shared::Shared::new(lab, 1, boxes, passes))
            } else {
                Schedule::Local
            };
            let attempt = Attempt {
                input: words.clone(),
                plan: make(),
                extra,
            };
            let r = attempt.run(lab, &src, &jobs, Op::Difference).pop().unwrap();
            if r.output.status != S::Valid {
                r.audit();
            }
            path = if let Schedule::Shared(w) = &attempt.extra {
                let (first, verdict, retry) = w.diagnostics(lab)[0];
                route(&r, first, verdict, retry)
            } else {
                assert_eq!(r.seam.status, SeamStatus::Matched);
                "weld"
            };
            if r.seam.status == SeamStatus::Matched {
                assert!(r.seam.max_move <= budget);
                travel = r.seam.max_move.to_string();
            }
            checked = format!("{:?}", r.output.status);
            if r.output.status == S::Valid {
                let a = sat::audit::audit_with_tolerance(
                    &shapes[0],
                    &shapes[1],
                    &r.mesh(),
                    Op::Difference,
                    f64::from(budget),
                );
                audit = match a {
                    Ok(x) => {
                        assert!(x.embedded());
                        format!(
                            "{}|{}|{}|{}|{}",
                            x.missed, x.probes, x.near_missed, x.near_probes, x.ambiguous
                        )
                    }
                    Err(sat::audit::AuditError::OffGridCandidate) => "off_grid".to_owned(),
                    Err(e) => panic!("{tag} {e:?}"),
                };
            }
        }
        if tag.starts_with("control,") {
            assert_eq!(
                path,
                if tag.starts_with("control,partial,") {
                    "partial"
                } else {
                    "retry"
                }
            );
            assert_eq!(checked, "Valid");
        }
        println!(
            "DRIFT,{tag},{mode},{budget},{gate},{status},{},{},{},{path},{travel},{checked},{audit}",
            zip[6], zip[7], zip[10]
        );
    }
}

#[test]
#[ignore = "real meshes, strict Metal"]
fn seam_distance() {
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let (d, q) = super::super::super::super::device();
    let mut lab = Lab {
        runtime: Runtime::new(&d),
        d,
        q,
    };
    let passes = shared::Passes::new(&lab.d);
    let cases = corpus_cases();
    println!(
        "DRIFT,a,b,extent,axis,mode,distance,proposal,status,contacts,paired,changed,path,travel,checked,probe_counts"
    );
    for (mode, features) in [
        ("partial", &["bench_loops", "bench_match_trace"][..]),
        ("ring", &[][..]),
        ("band", &["bench_band", "bench_ring_probe"][..]),
        ("zipper", &["bench_no_ring", "bench_boundary"][..]),
        (
            "band_zipper",
            &[
                "bench_band",
                "bench_ring_probe",
                "bench_no_ring",
                "bench_boundary",
            ][..],
        ),
        (
            "curve",
            &["bench_no_ring", "bench_boundary", "bench_curve"][..],
        ),
    ] {
        lab.runtime = if mode == "ring" {
            Runtime::new(&lab.d)
        } else {
            whole::variant(&lab.d, features, None)
        };
        if mode == "partial" {
            for (tag, shapes) in [
                ("control,partial,0,-", rounds::two_loops(4)),
                ("control,collision,0,-", collision()),
            ] {
                let (boxes, _, _) = sat::contacts(&shapes[0], &shapes[1]);
                test_case(&lab, &passes, mode, tag, &shapes, boxes, &[0.1]);
            }
        }
        for (tag, shapes, boxes) in &cases {
            test_case(&lab, &passes, mode, tag, shapes, *boxes, &BUDGETS);
        }
        println!("DRIFT_END,{mode},{}", cases.len());
    }
}
