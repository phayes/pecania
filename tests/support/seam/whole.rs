//! Direct whole-loop proposals with the existing guarded fallback.
use super::{
    BooleanCleanup, Experiment, Mode, Op, Runtime, SeamStatus, Shape, adaptive, benchmark, cleanup,
    early, make, rounds, wgpu,
};

#[path = "whole/strips.rs"]
pub(super) mod strips;

fn experiment(device: &wgpu::Device, flags: &[&str]) -> Runtime {
    variant(device, flags, Some([256; 2]))
}

pub(super) fn variant(device: &wgpu::Device, flags: &[&str], lanes: Option<[u32; 2]>) -> Runtime {
    assert!(mopmesh::geometry_pipeline_options(&[]).metal_strict_math);
    let shader =
        |name| super::super::variants(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders"), name, flags);
    benchmark::seam_experiment(
        device,
        &shader("kernels::prepared_match"),
        &shader("kernels::prepared_zip"),
        None,
        flags
            .contains(&"bench_loops")
            .then(|| shader("kernels::prepared_resolve"))
            .as_deref(),
        lanes,
    )
    .unwrap()
}

fn runtime(device: &wgpu::Device, curve: bool) -> Runtime {
    if curve {
        experiment(device, &["bench_no_ring", "bench_boundary", "bench_curve"])
    } else {
        experiment(device, &["bench_no_ring", "bench_boundary"])
    }
}

#[derive(Clone, Copy)]
enum Ring {
    Inner,
    Elected,
    Corners,
    Gaps,
    Narrow,
    Combined,
}

fn ring_matcher(device: &wgpu::Device, mode: Ring) -> Runtime {
    let mut flags = vec!["bench_global", "bench_keep_fraction"];
    if matches!(mode, Ring::Narrow) {
        flags.push("bench_narrow_snap");
    }
    if matches!(mode, Ring::Inner) {
        flags.push("bench_inner");
    }
    if !matches!(mode, Ring::Corners | Ring::Narrow | Ring::Combined) {
        flags.push("bench_no_turn");
    }
    if !matches!(mode, Ring::Gaps | Ring::Narrow | Ring::Combined) {
        flags.push("bench_no_bridge");
    }
    experiment(device, &flags)
}

pub(super) fn policy() -> BooleanCleanup {
    BooleanCleanup {
        short_edge: 1. / 64.,
        ..rounds::policy()
    }
}

fn cases() -> Vec<(&'static str, [Shape; 2])> {
    let regular = make(4, 3, false);
    // Both candidate rings on A are at least 1/16 from B in xy. Even
    // on a flat side, hypot(1/16,11/128) exceeds the 0.1 search radius.
    // Both donors can still reach the intersection within that budget.
    let mut missing = regular.clone();
    for p in &mut missing[1].xyz {
        if p[2] == -1. / 32. {
            p[2] = -11. / 128.;
        }
    }
    let mut sparse = missing.clone();
    for p in &mut sparse[1].xyz {
        if p[2] == -11. / 128. && (p[0] == 0. || p[1] == 0.) {
            p[2] = -1. / 32.;
        }
    }
    let mut offset = regular.clone();
    for p in &mut offset[1].xyz {
        p[0] += 1. / 128.;
    }
    let mut both = regular.clone();
    let mut short = regular.clone();
    let insert = |s: &mut Shape, y: f32, z: f32, t: f32| {
        let at = |x: f32| s.xyz.iter().position(|p| p[..3] == [x, y, z]).unwrap() as u32;
        let (a, b) = (at(0.), at(0.5 * y.abs()));
        super::edit::split(s, a, b, [t * 0.5 * y.abs(), y, z, 1.]).unwrap();
    };
    insert(&mut both[0], -15. / 16., 0., 0.5);
    insert(&mut both[1], 1., -1. / 32., 0.5);
    insert(&mut short[0], -15. / 16., 0., 1. / 64.);
    let [a, b] = regular.clone();
    let close = [
        a,
        b.block([1.03125, -0.25, -0.25], [1.5, 0.25, 0.25], false),
    ];
    vec![
        ("regular", cleanup::shifted(regular.clone())),
        ("dense", cleanup::shifted(make(16, 3, false))),
        ("missing", cleanup::shifted(missing)),
        ("sparse", cleanup::shifted(sparse)),
        (
            "mid",
            cleanup::shifted(adaptive::chains(regular.clone(), 1)),
        ),
        ("three", cleanup::shifted(adaptive::chains(regular, 3))),
        (
            "uneven",
            cleanup::shifted(adaptive::uneven(make(8, 5, false))),
        ),
        ("both", cleanup::shifted(both)),
        ("short", cleanup::shifted(short)),
        ("offset", cleanup::shifted(offset)),
        ("curved", rounds::curved()),
        ("nearby", cleanup::shifted(close)),
        ("dual", rounds::two_loops(8)),
    ]
}

fn capacity(s: &[Shape; 2]) -> u32 {
    s.iter().map(|m| m.faces.len() as u32).sum::<u32>() + 1400
}

pub(super) fn combined_cases() -> Vec<(&'static str, [Shape; 2])> {
    let mut pairs = cases();
    let offset = |mut s: [Shape; 2], gap: bool| {
        for p in &mut s[1].xyz {
            p[0] += 1. / 128.;
            if gap && p[2] == -1. / 32. {
                p[2] = -11. / 128.;
            }
        }
        cleanup::shifted(s)
    };
    // Move the inside ring out of reach while leaving the outside
    // ring feasible. A bias toward either side can lose a valid seam.
    let mut outer = make(4, 3, false);
    for p in &mut outer[0].xyz {
        if p[2] == 0. && p[0].abs().max(p[1].abs()) == 15. / 16. {
            for v in &mut p[..2] {
                *v = *v / (15. / 16.) * (14. / 16.);
            }
        }
    }
    pairs.extend([
        ("offset_gap", offset(make(4, 3, false), true)),
        (
            "offset_chain",
            offset(adaptive::chains(make(4, 3, false), 3), true),
        ),
        (
            "offset_uneven",
            offset(adaptive::uneven(make(8, 5, false)), false),
        ),
        ("offset_dense", offset(make(16, 3, false), true)),
        ("outer", cleanup::shifted(outer)),
    ]);
    pairs
}

// Independent of the GPU contact filter and the choice of ring.
fn vertices_in_reach(s: &[Shape; 2]) -> usize {
    s[1].xyz
        .iter()
        .filter(|b| {
            s[0].xyz
                .iter()
                .any(|a| (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f32>() <= rounds::SNAP.powi(2))
        })
        .count()
}

#[test]
#[ignore = "strict Metal"]
fn proposals() {
    let mut x = Experiment::new();
    let modes = [runtime(&x.lab.d, false), runtime(&x.lab.d, true)];
    for (case, s) in cases() {
        if matches!(case, "missing" | "sparse") {
            assert_eq!(vertices_in_reach(&s), if case == "missing" { 0 } else { 4 });
        }
        let exact = x.run(&s, Op::Difference, capacity(&s), Mode::Exact, true);
        for (index, device) in modes.iter().enumerate() {
            let curve = index == 1;
            x.lab.runtime = device.clone();
            let out = x.run(
                &s,
                Op::Difference,
                capacity(&s),
                Mode::Whole(rounds::SNAP, policy(), None),
                true,
            );
            let m = out.seam.unwrap();
            assert!(out.valid(), "{case} {curve} {:?}", out.split);
            if matches!(case, "nearby" | "dual") {
                assert_eq!(m.status, SeamStatus::Incomplete);
                exact.same(&out);
                continue;
            }
            assert_eq!(m.status, SeamStatus::Matched, "{case} {curve} {m:?}");
            assert!(m.max_move <= rounds::SNAP && (out.volumes[0] - exact.volumes[0]).abs() < 1e-6);
            assert!((1..=6).contains(&out.rounds));
            early::correspondence(&out, &s);
            let edits = match (case, curve) {
                ("mid", _) => (4, 0),
                ("three", _) => {
                    assert_eq!(out.rounds, if curve { 1 } else { 3 });
                    (12, 0)
                }
                ("uneven", true) => (32, 0),
                ("uneven", false) => (8, 24),
                ("both", _) => (2, 0),
                ("short", true) => (1, 0),
                ("short", false) => (0, 1),
                _ => (0, 0),
            };
            assert_eq!((m.inserted, m.short_collapses), edits, "{case} {curve}");
        }
    }
}

#[test]
#[ignore = "strict Metal"]
fn guards() {
    let mut x = Experiment::new();
    let [a, b] = cleanup::shifted(adaptive::chains(make(4, 3, false), 3));
    let mut s = [b, a];
    for mesh in &mut s {
        mesh.faces.reverse();
        for f in &mut mesh.faces {
            f.rotate_left(1);
        }
    }
    let rows = (0..capacity(&s) - 1400)
        .map(|group| super::BooleanAttributes {
            group,
            ..Default::default()
        })
        .collect::<Vec<_>>();
    let exact = x.run(&s, Op::ReverseDifference, capacity(&s), Mode::Exact, true);
    let collision = early::cavity();
    let clean = x.run(
        &collision,
        Op::Difference,
        capacity(&collision),
        Mode::Exact,
        true,
    );
    for (name, matcher) in [
        ("zipper", runtime(&x.lab.d, false)),
        ("curve", runtime(&x.lab.d, true)),
        ("combined", ring_matcher(&x.lab.d, Ring::Combined)),
        ("local", benchmark::validation(&x.lab.d, [256; 2]).unwrap()),
    ] {
        // Whole uses the same encode path as Early and reads one extra
        // proposal report. All variants can use it in this untimed test.
        x.lab.runtime = matcher;
        let locked = x.run(
            &s,
            Op::ReverseDifference,
            capacity(&s),
            Mode::Whole(rounds::SNAP, policy(), Some(&rows)),
            true,
        );
        assert_eq!(locked.seam.unwrap().status, SeamStatus::Protected);
        exact.same(&locked);
        let tight = x.run(
            &s,
            Op::ReverseDifference,
            capacity(&s),
            Mode::Whole(0.0625, policy(), None),
            true,
        );
        assert_ne!(tight.seam.unwrap().status, SeamStatus::Matched);
        exact.same(&tight);
        let loose = BooleanCleanup {
            max_normal_change_degrees: 10.,
            ..policy()
        };
        let refused = x.run(
            &collision,
            Op::Difference,
            capacity(&collision),
            Mode::Whole(rounds::SNAP, loose, None),
            true,
        );
        assert_eq!(
            refused.seam.unwrap().status,
            SeamStatus::Contact,
            "{name} {:?}",
            refused.seam
        );
        clean.same(&refused);
        for op in [
            Op::Union,
            Op::Difference,
            Op::ReverseDifference,
            Op::Intersection,
            Op::Xor,
        ] {
            let out = x.run(
                &s,
                op,
                capacity(&s),
                Mode::Whole(rounds::SNAP, policy(), None),
                true,
            );
            let m = out.seam.unwrap();
            assert_eq!(m.status, SeamStatus::Matched, "{name} {m:?}");
            assert!(out.valid());
            assert_eq!(m.inserted, 12);
            early::correspondence(&out, &s);
        }
    }
}

#[test]
#[ignore = "strict Metal"]
fn combined_welds_and_retries() {
    let mut x = Experiment::new();
    let d = &x.lab.d;
    let combined = ring_matcher(d, Ring::Combined);
    let wide = experiment(d, &["bench_no_ring"]);
    let narrow = ring_matcher(d, Ring::Narrow);
    let inner = ring_matcher(d, Ring::Inner);
    let gaps = ring_matcher(d, Ring::Gaps);
    let corners = ring_matcher(d, Ring::Corners);
    for (case, s) in combined_cases() {
        if matches!(case, "offset_gap" | "offset_chain" | "offset_dense") {
            assert_eq!(vertices_in_reach(&s), 0, "{case}");
        }
        let cap = capacity(&s);
        let exact = x.run(&s, Op::Difference, cap, Mode::Exact, true);
        let weld = Mode::Early(rounds::SNAP, policy(), None);
        x.lab.runtime = combined.clone();
        let out = x.run(&s, Op::Difference, cap, weld, true);
        let m = out.seam.unwrap();
        assert!(out.valid() && exact.valid(), "{case} {m:?}");
        if matches!(case, "nearby" | "dual") {
            assert_eq!(m.status, SeamStatus::Incomplete);
            exact.same(&out);
            continue;
        }
        assert_eq!(m.status, SeamStatus::Matched, "{case} {m:?}");
        assert!(m.max_move <= rounds::SNAP);
        assert!((out.volumes[0] - exact.volumes[0]).abs() < 1e-6);
        early::correspondence(&out, &s);
        match case {
            "offset_gap" | "offset_chain" => {
                assert_eq!(m.paired, 16);
                assert_eq!(m.inserted, if case == "offset_chain" { 12 } else { 0 });
                // The two controls each fail for a different reason. In
                // particular, a rejected packed chain must not leave
                // extra links in the unused tail of the exact rows.
                for (matcher, reason) in [
                    (&wide, SeamStatus::Topology),
                    (&narrow, SeamStatus::Incomplete),
                ] {
                    x.lab.runtime = matcher.clone();
                    let retry = x.run(&s, Op::Difference, cap, weld, true);
                    let p = retry.seam.unwrap();
                    assert_eq!(p.status, reason);
                    assert_eq!((m.contacts, m.candidates), (p.contacts, p.candidates));
                    if case == "offset_chain" && reason == SeamStatus::Topology {
                        assert!(p.inserted > 0);
                    }
                    exact.same(&retry);
                }
            }
            "offset_dense" => {
                assert_eq!((m.paired, m.inserted), (64, 0));
                for (matcher, paired) in [(&gaps, 62), (&corners, 63)] {
                    x.lab.runtime = matcher.clone();
                    let retry = x.run(&s, Op::Difference, cap, weld, true);
                    assert_eq!(retry.seam.unwrap().paired, paired);
                    exact.same(&retry);
                }
            }
            "uneven" => assert_eq!((m.short_collapses, m.inserted), (32, 0)),
            "both" => assert_eq!(m.inserted, 2),
            "outer" => {
                assert_eq!((m.paired, m.inserted), (16, 0));
                x.lab.runtime = inner.clone();
                let retry = x.run(&s, Op::Difference, cap, weld, true);
                assert_eq!(retry.seam.unwrap().status, SeamStatus::Distortion);
                exact.same(&retry);
            }
            _ => {}
        }
    }
}

// One warm-up with independent contact and donor checks. Recheck the
// complete output bits on every timed run outside the timer.
#[test]
#[ignore = "strict Metal, set MOPMESH_WHOLE to timed repetitions"]
fn profile() {
    compare("MOPMESH_WHOLE", Matrix::Whole);
}

#[test]
#[ignore = "strict Metal, set MOPMESH_COMBINED to timed repetitions"]
fn combined_profile() {
    compare("MOPMESH_COMBINED", Matrix::Combined);
}

#[test]
#[ignore = "strict Metal, set MOPMESH_STRIPS to timed repetitions"]
fn strips_profile() {
    compare("MOPMESH_STRIPS", Matrix::Strips);
}

enum Matrix {
    Whole,
    Combined,
    Strips,
}

fn compare(variable: &str, matrix: Matrix) {
    use super::super::Timer;
    let Ok(repeats) = std::env::var(variable) else {
        return;
    };
    let repeats = repeats.parse::<usize>().unwrap();
    let reverse = std::env::var_os("MOPMESH_REVERSE").is_some();
    let mut x = Experiment::new();
    let d = &x.lab.d;
    let timer = Timer::new(d);
    let passes = rounds::Loops::new(d);
    let standard = benchmark::validation(d, [256; 2]).unwrap();
    let mut modes = vec![
        ("exact", standard),
        ("single", rounds::single(d, [256; 2])),
        ("direct", rounds::with_widths(d, Some(0), [256; 2])),
    ];
    if !matches!(matrix, Matrix::Strips) {
        modes.push(("wide", experiment(d, &["bench_no_ring"])));
    }
    let inputs = match matrix {
        Matrix::Strips => {
            modes.extend([
                ("loops", rounds::with_widths(d, None, [256; 2])),
                ("combined", ring_matcher(d, Ring::Combined)),
                ("spaced", experiment(d, &["bench_global"])),
                ("local", benchmark::validation(d, [256; 2]).unwrap()),
                ("mixed", experiment(d, &["bench_loops"])),
            ]);
            strips::cases()
        }
        Matrix::Combined => {
            modes.extend([
                ("ring", ring_matcher(d, Ring::Narrow)),
                ("inner", ring_matcher(d, Ring::Inner)),
                ("elect", ring_matcher(d, Ring::Elected)),
                ("turn", ring_matcher(d, Ring::Corners)),
                ("combined", ring_matcher(d, Ring::Combined)),
                ("zipper", runtime(d, false)),
            ]);
            combined_cases()
        }
        Matrix::Whole => {
            modes.push(("loops", rounds::with_widths(d, None, [256; 2])));
            modes.push((
                "strip",
                experiment(d, &["bench_no_ring", "bench_boundary", "bench_strip"]),
            ));
            modes.push(("curve", runtime(d, true)));
            modes.push(("zipper", runtime(d, false)));
            cases()
        }
    };
    for (case, s) in inputs {
        let mut reference = Vec::<super::ResultMesh>::new();
        let rows = s.iter().map(|m| m.faces.len() as u32).sum::<u32>();
        for k in 0..=repeats {
            for j in 0..modes.len() {
                let i = if k == 0 {
                    j
                } else {
                    let i = (j + k - 1) % modes.len();
                    if reverse { modes.len() - 1 - i } else { i }
                };
                let (name, runtime) = &modes[i];
                x.lab.runtime = runtime.clone();
                let mode = match *name {
                    "exact" => Mode::Exact,
                    "loops" | "mixed" => Mode::Loops(&passes, policy()),
                    "strip" | "curve" | "zipper" => Mode::Whole(rounds::SNAP, policy(), None),
                    _ => Mode::Early(rounds::SNAP, policy(), None),
                };
                let start = timer.start();
                let out = x.run(&s, Op::Difference, rows + 1400, mode, k == 0);
                let t = timer.stop(&x.lab, start, false);
                assert!(
                    out.valid(),
                    "{case} {name} {:?} {:?} {:?} {:?}",
                    out.seam,
                    out.split,
                    out.labels,
                    out.reports
                );
                let mut status = String::from("Exact");
                let mut movement = 0.;
                let mut edits = [0; 4];
                if let Some(m) = out.seam {
                    status = format!("{:?}", m.status);
                    movement = m.max_move;
                    edits = [m.paired, m.inserted, m.short_collapses, m.contact_checks];
                    let exact = &reference[0];
                    if m.status != SeamStatus::Matched {
                        exact.same(&out);
                    } else {
                        assert!(movement <= rounds::SNAP);
                        assert!(
                            (out.volumes[0] - exact.volumes[0]).abs() < 1e-6,
                            "{case} {name} {:?} {:?}",
                            out.volumes,
                            exact.volumes
                        );
                        if out
                            .residual
                            .is_some_and(|(_, r)| r.status == super::R::Verified)
                        {
                            let (cuts, verified) = out.residual.unwrap();
                            assert!(cuts.count > 0 && cuts.count < m.candidates);
                            assert_eq!(m.contact_checks, verified.checks);
                            assert_eq!(out.labels.pieces, verified.pieces.iter().sum::<u32>());
                            status = "Mixed".into();
                        } else if k == 0 {
                            early::correspondence(&out, &s);
                        }
                    }
                }
                let [paired, splits, short, checks] = edits;
                let mesh = &out.output[0];
                let (_, minimum, quality) = super::audit::quality(mesh, 4);
                let timing = [t.wall, t.seam, t.zip, t.cuts, t.split, t.verify, t.check]
                    .map(|v| format!("{v:.5}"))
                    .join(",");
                eprintln!(
                    "WHOLE,{case},{k},{name},{status},{rows},{},{paired},{splits},{short},{checks},{},{movement:.8},{minimum:.8},{quality:.8},{},{:.9},{timing}",
                    out.rounds,
                    out.split.checks,
                    mesh.faces.len(),
                    out.volumes[0]
                );
                if k == 0 {
                    reference.push(out);
                } else {
                    let prior = &reference[i];
                    prior.same(&out);
                    assert_eq!(prior.seam, out.seam);
                    assert_eq!(prior.residual, out.residual);
                    assert_eq!(prior.rounds, out.rounds);
                }
            }
            if k == 0 {
                for prior in &mut reference {
                    prior.auxiliary.clear();
                }
            }
        }
    }
}

#[test]
#[ignore = "strict Metal"]
fn limits() {
    let mut x = Experiment::new();
    let modes = [runtime(&x.lab.d, false), runtime(&x.lab.d, true)];
    for (size, extra) in [(4, 7), (8, 8), (16, 9)] {
        let s = cleanup::shifted(adaptive::chains(make(size, 3, false), extra));
        let exact = x.run(&s, Op::Difference, capacity(&s), Mode::Exact, true);
        assert!(exact.valid());
        for (i, device) in modes.iter().enumerate() {
            x.lab.runtime = device.clone();
            let out = x.run(
                &s,
                Op::Difference,
                capacity(&s),
                Mode::Whole(rounds::SNAP, policy(), None),
                true,
            );
            let m = out.seam.unwrap();
            if size == 4 && i == 1 {
                assert_eq!(m.status, SeamStatus::Matched);
                assert_eq!(m.inserted, 28);
                early::correspondence(&out, &s);
                continue;
            }
            assert_eq!(m.status, SeamStatus::Limit, "{size} {i} {m:?}");
            if size == 4 {
                // For B's -1/2, A's -135/256 is closer than -15/32.
                // This puts six samples in one interval and one in
                // the next on each side. The four sides split 8, then
                // 4 per round. Only 20 of the 28 splits were mutual.
                assert_eq!(m.inserted, 4 * (6 + 1));
            }
            // 272 ring samples, six motion rounds or a subdivided edge
            // exceeding the seven-insert limit, respectively.
            assert_eq!(
                out.rounds,
                match (size, i) {
                    (16, _) => 0,
                    (_, 0) => 6,
                    _ => 1,
                }
            );
            exact.same(&out);
        }
    }

    // On this straight side, put all new samples strictly between
    // the same two partners. Check the actual number of children.
    x.lab.runtime = modes[1].clone();
    for extra in [7, 8] {
        let mut s = make(4, 3, false);
        let r = 15. / 16.;
        let at = |x: f32| s[0].xyz.iter().position(|p| p[..3] == [x, -r, 0.]).unwrap() as u32;
        let (mut a, b) = (at(0.), at(r / 2.));
        for i in 1..=extra {
            a = super::edit::split(&mut s[0], a, b, [i as f32 * r / 32., -r, 0., 1.]).unwrap();
        }
        let s = cleanup::shifted(s);
        let out = x.run(
            &s,
            Op::Difference,
            capacity(&s),
            Mode::Whole(rounds::SNAP, policy(), None),
            true,
        );
        let m = out.seam.unwrap();
        assert_eq!(m.inserted, extra);
        if extra == 7 {
            assert_eq!(m.status, SeamStatus::Matched);
            early::correspondence(&out, &s);
            let rows = s.iter().map(|m| m.faces.len()).sum::<usize>();
            let full = out.auxiliary[..368 * rows]
                .as_chunks::<368>()
                .0
                .iter()
                .filter(|row| row[365] == 8)
                .count();
            assert_eq!(full, 2);
        } else {
            assert_eq!(m.status, SeamStatus::Limit);
            x.run(&s, Op::Difference, capacity(&s), Mode::Exact, true)
                .same(&out);
        }
    }
}
