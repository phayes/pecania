//! Fresh GPU-only A minus B, including capture, fallback and validation.
use super::super::super::Timer;
use super::{
    BooleanAttributes, Experiment, Mode, Op, Policy, ResultMesh, SeamStatus, adaptive, audit,
    cavity, correspondence, loosened, make, policy, tapered,
};

#[test]
#[ignore = "strict Metal, set MOPMESH_MATCH to timed rounds"]
fn profile_early() {
    let Ok(rounds) = std::env::var("MOPMESH_MATCH") else {
        return;
    };
    let rounds = rounds.parse::<usize>().unwrap();
    let reverse = std::env::var_os("MOPMESH_REVERSE").is_some();
    let x = Experiment::new();
    let timer = Timer::new(&x.lab.d);
    let cases = if std::env::var_os("MOPMESH_MATCH_CONTACT").is_some() {
        vec![("cavity", 8, cavity())]
    } else {
        vec![
            ("regular", 8, make(8, 5, false)),
            ("dense", 16, make(16, 3, false)),
            ("uneven", 16, adaptive::uneven(make(16, 3, false))),
            ("tapered", 8, tapered()),
        ]
    };
    for (case, n, shapes) in cases {
        let [a, b] = shapes.each_ref().map(|s| s.faces.len());
        let cap = (a + b) as u32 + 64 * n;
        let rows = (0..a + b)
            .map(|i| BooleanAttributes {
                group: i as u32,
                ..Default::default()
            })
            .collect::<Vec<_>>();
        let late = Policy {
            snap_distance: 1. / 128.,
            short_edge: 0.5 / n as f32,
            simplify_distance: 1. / n as f32,
            simplify_angle_degrees: 5.,
            ..Default::default()
        };
        let split = Policy {
            short_edge: 0.,
            ..policy()
        };
        let modes: &[&str] = match case {
            "uneven" => &["exact", "early", "insert", "simplify"],
            "tapered" => &["exact", "strict", "loose", "guarded"],
            "cavity" => &["exact", "collision"],
            _ => &["exact", "late", "early", "tight"],
        };
        let mut reference: Vec<ResultMesh> = Vec::new();
        for k in 0..=rounds {
            for j in 0..modes.len() {
                let idx = if k == 0 {
                    j
                } else {
                    let i = (j + k - 1) % modes.len();
                    if reverse { modes.len() - 1 - i } else { i }
                };
                let name = modes[idx];
                let mode = match name {
                    "exact" => Mode::Exact,
                    "late" => Mode::Clean(late, None),
                    "early" | "strict" => Mode::Early(policy(), None),
                    "tight" => Mode::Early(
                        Policy {
                            snap_distance: 1. / 128.,
                            ..policy()
                        },
                        None,
                    ),
                    "insert" => Mode::Early(split, None),
                    "simplify" => Mode::Early(
                        Policy {
                            simplify_distance: 1. / 32.,
                            ..split
                        },
                        None,
                    ),
                    "loose" | "collision" => Mode::Early(loosened(), None),
                    "guarded" => Mode::Early(loosened(), Some(&rows)),
                    _ => unreachable!(),
                };
                let start = timer.start();
                let out = x.run(&shapes, Op::Difference, cap, mode, k == 0);
                let s = timer.stop(&x.lab, start, false);
                assert!(
                    out.valid(),
                    "{case} {name} {:?} {:?}",
                    out.seam,
                    out.reports
                );
                assert_eq!(s.rebase, 0.);
                let volume = out.volumes[0];
                let m = &out.output[0];
                let faces = m.faces.len();
                let mut status = String::from("Off");
                let mut counters = [0u32; 9];
                let mut travel = 0.;
                if let Some(r) = out.seam {
                    let expected = match name {
                        "tight" => SeamStatus::Incomplete,
                        "strict" => SeamStatus::Distortion,
                        "guarded" => SeamStatus::Protected,
                        "collision" => SeamStatus::Contact,
                        _ => SeamStatus::Matched,
                    };
                    assert_eq!(r.status, expected, "{case} {name} {r:?}");
                    if r.status == SeamStatus::Matched {
                        assert_eq!(out.labels.pieces, r.retained.iter().sum::<u32>());
                        assert!(r.max_move <= policy().snap_distance);
                        if k == 0 {
                            correspondence(&out, &shapes);
                        }
                    } else {
                        let exact = &reference[0];
                        assert_eq!(exact.split, out.split);
                        assert_eq!(exact.labels, out.labels);
                        assert_eq!(exact.reports, out.reports);
                        assert!(exact.output[0].faces == m.faces && exact.output[0].xyz == m.xyz);
                    }
                    status = format!("{:?}", r.status);
                    counters = [
                        r.candidates,
                        r.contacts,
                        r.paired,
                        r.short_collapses,
                        r.simplifications,
                        r.inserted,
                        r.attribute_vetoes,
                        r.changed_faces,
                        r.contact_checks,
                    ];
                    travel = r.max_move;
                }
                let rim = if matches!(case, "tapered" | "cavity") {
                    if name == "loose" {
                        assert!((volume - reference[0].volumes[0]).abs() < 0.001);
                        assert_ne!(volume, reference[0].volumes[0]);
                    }
                    0
                } else {
                    assert_eq!(volume, 11.537109375);
                    audit::boundary(m, 1.).0
                };
                let [
                    candidates,
                    contacts,
                    paired,
                    short,
                    simple,
                    inserted,
                    vetoes,
                    changed,
                    checks,
                ] = counters;
                let pieces = out.labels.pieces;
                let exact_pieces = out.split.pieces.iter().sum::<u32>();
                let exact_checks = out.split.checks;
                let times = [
                    s.wall, s.prepare, s.search, s.seam, s.zip, s.cuts, s.split, s.verify,
                    s.resolve, s.classify, s.select, s.index, s.cleanup, s.repack, s.build,
                    s.check,
                ]
                .map(|v| format!("{v:.4}"))
                .join(",");
                eprintln!(
                    "MATCH,{case},{k},{name},{status},{a},{b},{candidates},{contacts},{paired},{short},{simple},{inserted},{vetoes},{changed},{checks},{exact_pieces},{exact_checks},{pieces},{faces},{rim},{travel},{volume},{times}"
                );
                if k == 0 {
                    reference.push(out);
                } else {
                    let prior = &reference[idx];
                    assert_eq!(prior.seam, out.seam);
                    assert_eq!(prior.edits, out.edits);
                    assert_eq!(prior.split, out.split);
                    assert_eq!(prior.labels, out.labels);
                    assert_eq!(prior.reports, out.reports);
                    assert!(prior.output[0].faces == m.faces && prior.output[0].xyz == m.xyz);
                }
            }
        }
    }
}
