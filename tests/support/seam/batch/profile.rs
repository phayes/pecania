//! Direct difference of independently captured pairs in one dispatch per
//! stage. Both modes use the ordinary batch-dependent validation widths.
use super::super::super::Timer;
use super::{
    Attempt, Op, PairJob, R, Row, S, SeamStatus, Shape, app, cleanup, make, prepare, rounds,
    volume, whole,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Full,
    Partial,
    Retry,
}

struct Case {
    n: i32,
    name: &'static str,
    pattern: Vec<Kind>,
    jobs: usize,
}

impl Case {
    fn inputs(&self) -> (Vec<PairJob>, Vec<Shape>) {
        let [a, b] = make(self.n, 3, false);
        let retry = cleanup::shifted([
            a.clone(),
            b.clone()
                .block([1.03125, -0.25, -0.25], [1.5, 0.25, 0.25], false),
        ]);
        let full = cleanup::shifted([a, b]);
        let partial = rounds::two_loops(self.n);
        let mut shapes = Vec::new();
        let mut jobs = Vec::new();
        for kind in self.pattern.iter().cycle().take(self.jobs) {
            let a = shapes.len() as u32;
            jobs.push(PairJob::new(a, a + 1, 1, 1));
            shapes.extend(match kind {
                Kind::Full => full.clone(),
                Kind::Partial => partial.clone(),
                Kind::Retry => retry.clone(),
            });
        }
        (jobs, shapes)
    }

    fn audit(
        &self,
        baseline: &[Row],
        mixed: &[Row],
        reports: &[(mopmesh::workgroup::PairReport, super::RefinementReport)],
    ) {
        for (i, ((a, b), (c, v))) in baseline.iter().zip(mixed).zip(reports).enumerate() {
            let kind = self.pattern[i % self.pattern.len()];
            assert_eq!((a.output.status, b.output.status), (S::Valid, S::Valid));
            assert_eq!(a.seam.status == SeamStatus::Matched, kind == Kind::Full);
            assert_eq!(b.seam.status == SeamStatus::Matched, kind != Kind::Retry);
            // The same geometry is captured separately for every slot.
            if i < self.pattern.len() {
                a.audit();
                b.audit();
            }
            if kind == Kind::Partial {
                assert_eq!((a.fallback.status, v.status), (R::Verified, R::Verified));
                assert!(c.count < a.seam.candidates && b.labels.pieces < a.labels.pieces);
                assert!((volume(&a.mesh()) - volume(&b.mesh())).abs() < 1e-6);
            } else {
                assert_eq!(v.status, R::NoPair);
                a.same_result(b);
            }
        }
    }
}

#[test]
#[ignore = "strict Metal, set MOPMESH_BATCH to timed repetitions"]
fn difference() {
    use Kind::{Full, Partial, Retry};
    let mut matrix = Vec::new();
    for jobs in [1, 4, 16] {
        for (name, pattern) in [
            ("full", &[Full][..]),
            ("quarter", &[Full, Full, Full, Partial]),
            ("half", &[Full, Partial]),
            ("partial", &[Partial]),
            ("retry", &[Retry]),
            ("varied", &[Retry, Full, Partial, Full]),
        ] {
            if jobs >= pattern.len() {
                matrix.push(Case {
                    n: 4,
                    name,
                    pattern: pattern.to_vec(),
                    jobs,
                });
            }
        }
        matrix.push(Case {
            n: 8,
            name: "partial",
            pattern: vec![Partial],
            jobs,
        });
    }
    measure(matrix);
}

// Does one ordinary retry spoil the benefit of retaining every
// other job's primary weld? Fill in the size sweep for the controls.
#[test]
#[ignore = "strict Metal, set MOPMESH_BATCH to timed repetitions"]
fn retry_sizes() {
    use Kind::{Full, Partial, Retry};
    let mut matrix = Vec::new();
    for jobs in [4, 8, 12, 16, 24, 32] {
        let mut pattern = vec![Partial; jobs];
        pattern[0] = Retry;
        matrix.push(Case {
            n: 4,
            name: "one_retry",
            pattern,
            jobs,
        });
        if !matches!(jobs, 4 | 16) {
            matrix.push(Case {
                n: 4,
                name: "partial",
                pattern: vec![Partial],
                jobs,
            });
            matrix.push(Case {
                n: 4,
                name: "varied",
                pattern: vec![Retry, Full, Partial, Full],
                jobs,
            });
        }
    }
    measure(matrix);
}

fn measure(mut matrix: Vec<Case>) {
    use Kind::{Full, Partial};
    let Ok(repeats) = std::env::var("MOPMESH_BATCH") else {
        return;
    };
    let repeats = repeats.parse::<usize>().unwrap();
    let reverse = std::env::var_os("MOPMESH_REVERSE").is_some();
    let mut x = super::super::Experiment::new();
    let lab = &mut x.lab;
    let timer = Timer::new(&lab.d);
    let passes = rounds::Loops::new(&lab.d);
    let runtimes = [
        lab.runtime.clone(),
        whole::variant(&lab.d, &["bench_loops"], None),
    ];
    if reverse {
        matrix.reverse();
    }
    for case in matrix {
        let (jobs, shapes) = case.inputs();
        let captures = runtimes.each_ref().map(|rt| {
            lab.runtime = rt.clone();
            prepare(lab, &shapes, &jobs)
        });
        let attempt = |i: usize| {
            Attempt::new(
                lab,
                &captures[i],
                &jobs,
                whole::policy(),
                (i == 1).then_some(&passes),
            )
        };
        // Untimed full readback and extra diagnostics. Drop allocations
        // before measuring fresh attempts, including fresh residuals.
        let (pieces, faces, candidates, remaining, checks) = {
            let a = attempt(0);
            let b = attempt(1);
            let control = a.run(lab, &captures[0], &jobs, Op::Difference);
            let mixed = b.run(lab, &captures[1], &jobs, Op::Difference);
            let reports = b.residual(lab, &captures[1], &mixed);
            case.audit(&control, &mixed, &reports);
            let rows = [&control, &mixed];
            let pieces = rows.map(|v| v.iter().map(|r| r.labels.pieces).sum::<u32>());
            let faces = rows.map(|v| v.iter().map(|r| r.output.faces).sum::<u32>());
            let candidates = control.iter().map(|r| r.seam.candidates).sum::<u32>();
            let remaining = rows.map(|v| {
                v.iter()
                    .map(|r| {
                        if r.fallback.status == R::Verified {
                            r.seam.candidates
                        } else {
                            0
                        }
                    })
                    .sum::<u32>()
            });
            let residual = reports
                .iter()
                .filter(|(_, v)| v.status == R::Verified)
                .map(|(c, _)| c.count)
                .sum::<u32>();
            let checks = rows.map(|v| {
                v.iter()
                    .map(|r| u64::from(r.seam.contact_checks) + u64::from(r.fallback.checks))
                    .sum::<u64>()
            });
            (
                pieces,
                faces,
                candidates,
                [remaining[0], remaining[1] + residual],
                checks,
            )
        };
        for reuse in [false, true] {
            if reuse
                && !(case.jobs == 16
                    && case.n == 4
                    && matches!(case.name, "partial" | "full" | "varied"))
            {
                continue;
            }
            let cached = reuse.then(|| [attempt(0), attempt(1)]);
            let mut expected = [Vec::new(), Vec::new()];
            for k in 0..=repeats {
                for j in 0..2 {
                    let i = (j + k + usize::from(reverse)) % 2;
                    let start = timer.start();
                    let fresh;
                    let trial = if let Some(pair) = &cached {
                        &pair[i]
                    } else {
                        fresh = attempt(i);
                        &fresh
                    };
                    let mut e = lab.d.create_command_encoder(&Default::default());
                    let out = trial.encode(&mut e, &captures[i], Op::Difference);
                    let plan = &trial.plan;
                    let raw = app::finish(
                        &lab.d,
                        &lab.q,
                        e,
                        &[
                            plan.reports(),
                            plan.fallback_reports(),
                            plan.pair().reports(),
                            out.reports(),
                        ],
                    );
                    let t = timer.stop(lab, start, false);
                    assert_eq!(raw.len(), 64 * jobs.len());
                    if k == 0 {
                        // Compare every timed report to an independently
                        // checked warm-up using the same readback pattern.
                        for (slot, job) in jobs.iter().enumerate() {
                            let at = |n: usize| {
                                bytemuck::cast_slice::<u32, u8>(
                                    &raw[16 * (n * jobs.len() + slot)..][..16],
                                )
                            };
                            let r = super::BooleanReport::from_bytes(at(3)).unwrap();
                            assert_eq!((r.job, r.status), (*job, S::Valid));
                            let m = super::SeamReport::from_bytes(at(0)).unwrap();
                            let kind = case.pattern[slot % case.pattern.len()];
                            assert_eq!(
                                m.status == SeamStatus::Matched,
                                kind == Full || (i == 1 && kind == Partial)
                            );
                        }
                        expected[i] = raw;
                        continue;
                    }
                    assert_eq!(raw, expected[i]);
                    let times = [
                        t.wall,
                        t.search,
                        t.seam,
                        t.zip,
                        t.cuts,
                        t.split,
                        t.verify,
                        t.resolve,
                        t.classify,
                        t.select + t.index + t.build,
                        t.check,
                        t.residual[0],
                        t.residual[1],
                        t.residual[2],
                        t.residual[3],
                        t.residual[4],
                        t.residual[5],
                    ]
                    .map(|v| format!("{v:.5}"))
                    .join(",");
                    eprintln!(
                        "BATCH,{},{},{},{},{},{},{},{},{},{},{},{},{}",
                        case.n,
                        case.name,
                        case.jobs,
                        if reuse { "reuse" } else { "fresh" },
                        ["local", "mixed"][i],
                        k,
                        captures[i].slots,
                        candidates,
                        remaining[i],
                        checks[i],
                        pieces[i],
                        faces[i],
                        times
                    );
                }
            }
        }
    }
}
