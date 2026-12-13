//! Independent contact strips and spacing of unavoidable short splits.
use super::{
    Experiment, Mode, Op, Ring, Runtime, SeamStatus, Shape, adaptive, capacity, cleanup, early,
    experiment, make, policy, ring_matcher, rounds, wgpu,
};

pub(super) const MIXED: &[&str] = &["bench_strips", "bench_loops", "bench_spacing"];

pub(super) fn matcher(d: &wgpu::Device, extra: &[&str]) -> Runtime {
    let mut flags = vec![
        "bench_chains",
        "bench_ring",
        "bench_wide_search",
        "bench_side",
        "bench_turn",
        "bench_bridge",
    ];
    flags.extend_from_slice(extra);
    experiment(d, &flags)
}

fn uneven(shift: [f32; 2]) -> [Shape; 2] {
    let mut s = adaptive::uneven(make(8, 5, false));
    for v in &mut s[1].xyz {
        v[0] += shift[0] / 128.;
        v[1] += shift[1] / 128.;
    }
    cleanup::shifted(s)
}

// Recover the fitted anchors independently from the live rows. The
// 32 final vertices are the surplus samples added by adaptive::uneven.
fn unreachable(a: &Shape, rows: &[u32]) -> u32 {
    let mut fitted = vec![None; a.xyz.len()];
    for (f, row) in a.faces.iter().zip(rows.as_chunks::<368>().0) {
        if row[365] == 0 {
            continue;
        }
        for (k, &v) in f.iter().enumerate() {
            fitted[v as usize] = Some([0, 1, 2].map(|j| f32::from_bits(row[8 * k + j])));
        }
    }
    let mut count = 0;
    let original = a.xyz.len() - 32;
    for v in &a.xyz[original..] {
        let square = |p: &[f32]| (0..3).map(|i| (v[i] - p[i]).powi(2)).sum::<f32>();
        let nearest = (0..original)
            .min_by(|&x, &y| square(&a.xyz[x]).total_cmp(&square(&a.xyz[y])))
            .unwrap();
        assert!(square(&a.xyz[nearest]) <= policy().short_edge.powi(2));
        if square(&fitted[nearest].unwrap()) > rounds::SNAP.powi(2) {
            count += 1;
        }
    }
    count
}

#[test]
#[ignore = "strict Metal"]
fn spacing() {
    let mut x = Experiment::new();
    let combined = ring_matcher(&x.lab.d, Ring::Combined);
    let spaced = matcher(&x.lab.d, &["bench_spacing"]);
    for shift in [[1., 0.], [-1., 0.], [0., 1.], [0., -1.], [1., 1.], [2., 0.]] {
        let s = uneven(shift);
        let cap = capacity(&s);
        let exact = x.run(&s, Op::Difference, cap, Mode::Exact, true);
        let mut previous = None;
        for rt in [&combined, &spaced] {
            x.lab.runtime = rt.clone();
            let out = x.run(
                &s,
                Op::Difference,
                cap,
                Mode::Early(rounds::SNAP, policy(), None),
                true,
            );
            let m = out.seam.unwrap();
            if shift[0] == 2. {
                assert_eq!(m.status, SeamStatus::Distortion);
                exact.same(&out);
                continue;
            }
            assert_eq!(m.status, SeamStatus::Matched);
            assert!(out.valid() && m.max_move <= rounds::SNAP);
            assert!((out.volumes[0] - exact.volumes[0]).abs() < 1e-6);
            early::correspondence(&out, &s);
            assert_eq!((m.short_collapses, m.inserted), (30, 2));
            assert_eq!(unreachable(&s[0], &out.auxiliary), 2);
            let (_, length, quality) = super::super::audit::quality(&out.output[0], 4);
            let variant = if previous.is_some() {
                "spaced"
            } else {
                "combined"
            };
            eprintln!(
                "SPACING {shift:?} {variant} {length:.8} {quality:.8} {:.8}",
                m.max_move
            );
            if let Some(before) = previous {
                assert!(
                    length > 0.05 && quality > 0.26,
                    "{shift:?} {length} {quality}"
                );
                assert_eq!(before, m.max_move);
            } else {
                assert!(length < 0.02 && quality < 0.04);
                previous = Some(m.max_move);
            }
        }
    }
}

// Two blind pockets in one connected slab. The top can only use
// the inner ring, the bottom only the outer. No loop hints on GPU.
fn opposite() -> [Shape; 2] {
    const FLOOR: f32 = -3.375;
    let [mut a, mut b] = make(4, 3, false);
    let bottom = -1.375;
    a.faces
        .retain(|f| !f.iter().all(|&i| a.xyz[i as usize][2] == bottom));
    for p in &mut a.xyz {
        if p[2] == bottom {
            p[2] = FLOOR;
        }
    }
    fn move_ring(mut p: [f32; 4], from: f32, to: f32) -> [f32; 4] {
        if p[0].abs().max(p[1].abs()) == from {
            for v in &mut p[..2] {
                *v = *v / from * to;
            }
        }
        p
    }
    let mut mirror = vec![u32::MAX; a.xyz.len()];
    for (i, p) in a.xyz.clone().into_iter().enumerate() {
        if p[2] != 0. {
            continue;
        }
        a.xyz[i] = move_ring(p, 17. / 16., 18. / 16.);
        let mut q = move_ring(p, 15. / 16., 14. / 16.);
        q[2] = FLOOR;
        mirror[i] = a.xyz.iter().position(|v| *v == q).unwrap_or_else(|| {
            a.xyz.push(q);
            a.xyz.len() - 1
        }) as u32;
    }
    for [i, j, k] in a.faces.clone() {
        let f = [i, k, j].map(|v| mirror[v as usize]);
        if !f.contains(&u32::MAX) {
            a.faces.push(f);
        }
    }
    super::super::edit::compact(&mut a);
    let start = b.xyz.len() as u32;
    for mut p in b.xyz.clone() {
        p[2] = FLOOR - p[2];
        b.xyz.push(p);
    }
    for [i, j, k] in b.faces.clone() {
        b.faces.push([i + start, k + start, j + start]);
    }
    cleanup::shifted([a, b])
}

fn dual_gap() -> [Shape; 2] {
    let mut s = rounds::two_loops(8);
    for p in &mut s[1].xyz {
        if p[2] == 8. - 1. / 32. {
            p[2] = 8. - 11. / 128.;
        }
    }
    s
}

// This second cutter deliberately has no reachable anchors. Mixed
// verification currently requires one piece per claimed face.
fn dual_chain() -> [Shape; 2] {
    let [a, b] = adaptive::chains(make(4, 3, false), 3);
    cleanup::shifted([a, b.block([1.125, -0.25, -0.25], [1.5, 0.25, 0.25], false)])
}

pub(super) fn cases() -> Vec<(&'static str, [Shape; 2])> {
    let mut inputs = super::combined_cases();
    inputs.extend([
        ("opposite", opposite()),
        ("dual_gap", dual_gap()),
        ("dual_dense", rounds::two_loops(16)),
        ("dual_chain", dual_chain()),
    ]);
    inputs
}

#[test]
#[ignore = "strict Metal"]
fn independent() {
    let mut x = Experiment::new();
    let passes = rounds::Loops::new(&x.lab.d);
    let mixed = matcher(&x.lab.d, MIXED);
    let local = matcher(&x.lab.d, &["bench_spacing", "bench_strips"]);
    let combined = ring_matcher(&x.lab.d, Ring::Combined);
    for (name, mut s) in cases() {
        if !matches!(
            name,
            "dual" | "dual_gap" | "nearby" | "opposite" | "dual_chain" | "offset_dense"
        ) {
            continue;
        }
        let cap = capacity(&s);
        for order in 0..=usize::from(name == "opposite" || name == "dual_gap") {
            let op = if order == 0 {
                Op::Difference
            } else {
                s.swap(0, 1);
                for mesh in &mut s {
                    mesh.faces.reverse();
                    for f in &mut mesh.faces {
                        f.rotate_left(1);
                    }
                }
                Op::ReverseDifference
            };
            let exact = x.run(&s, op, cap, Mode::Exact, true);
            let early = Mode::Early(rounds::SNAP, policy(), None);
            for (kind, rt, mode) in [
                ("global", &combined, early),
                ("local", &local, early),
                ("mixed", &mixed, Mode::Loops(&passes, policy())),
            ] {
                x.lab.runtime = rt.clone();
                let out = x.run(&s, op, cap, mode, true);
                let m = out.seam.unwrap();
                let partial = kind == "mixed" && matches!(name, "dual" | "dual_gap");
                let full = name == "offset_dense" || (kind != "global" && name == "opposite");
                assert_eq!(
                    m.status == SeamStatus::Matched,
                    full || partial,
                    "{kind} {name} {m:?} {:?}",
                    out.residual
                );
                if !full && !partial {
                    if kind == "mixed" && name == "dual_chain" {
                        assert_eq!(m.inserted, 12);
                    }
                    exact.same(&out);
                    continue;
                }
                assert!(out.valid() && exact.valid() && m.max_move <= rounds::SNAP);
                assert!((out.volumes[0] - exact.volumes[0]).abs() < 1e-6);
                assert_eq!(m.paired, if name == "offset_dense" { 64 } else { 32 });
                if partial {
                    let (cuts, verified) = out.residual.unwrap();
                    assert!(cuts.count > 0 && cuts.count < m.candidates);
                    assert_eq!((cuts.count, m.candidates), (48, 376));
                    assert_eq!(verified.status, super::super::R::Verified);
                    assert_eq!(m.contact_checks, verified.checks);
                    assert_eq!(out.labels.pieces, verified.pieces.iter().sum::<u32>());
                    assert!(out.labels.pieces < exact.labels.pieces);
                } else {
                    early::correspondence(&out, &s);
                }
            }
        }
    }
}

#[test]
#[ignore = "strict Metal"]
fn collision() {
    let mut x = Experiment::new();
    let passes = rounds::Loops::new(&x.lab.d);
    x.lab.runtime = matcher(&x.lab.d, MIXED);
    let [a, b] = early::cavity();
    let s = [a, b.block([9.125, 7.75, 7.75], [9.5, 8.25, 8.25], false)];
    let exact = x.run(&s, Op::Difference, capacity(&s), Mode::Exact, true);
    let mut loose = policy();
    loose.max_normal_change_degrees = 10.;
    let retry = x.run(
        &s,
        Op::Difference,
        capacity(&s),
        Mode::Loops(&passes, loose),
        true,
    );
    let (cuts, verify) = retry.residual.unwrap();
    let m = retry.seam.unwrap();
    assert!(
        cuts.count > 0 && cuts.count < m.candidates,
        "{m:?} {verify:?}"
    );
    assert_eq!(verify.status, super::super::R::Failed);
    assert_eq!(m.status, SeamStatus::Incomplete);
    exact.same(&retry);
}

#[test]
#[ignore = "strict Metal"]
fn label_passes() {
    let mut x = Experiment::new();
    let trace = matcher(
        &x.lab.d,
        &["bench_spacing", "bench_strips", "bench_strip_trace"],
    );
    let limited = matcher(
        &x.lab.d,
        &[
            "bench_spacing",
            "bench_strips",
            "bench_strip_trace",
            "bench_strip_one",
        ],
    );
    let mode = Mode::Whole(rounds::SNAP, policy(), None);
    let mut inputs = cases();
    inputs.push(("large", cleanup::shifted(make(32, 3, false))));
    for (case, mut s) in inputs {
        if !matches!(
            case,
            "regular" | "dense" | "offset_dense" | "dual_dense" | "opposite" | "large"
        ) {
            continue;
        }
        let cap = capacity(&s);
        for reverse in [false, true] {
            if reverse {
                for mesh in &mut s {
                    mesh.faces.reverse();
                }
            }
            x.lab.runtime = trace.clone();
            let out = x.run(&s, Op::Difference, cap, mode, true);
            let m = out.seam.unwrap();
            eprintln!(
                "LABEL {case} {reverse} {} {:?} {}",
                out.rounds, m.status, m.candidates
            );
            // A Limit retry on pass 16 also yields valid exact geometry.
            // Require measurable headroom on this diagnostic matrix.
            assert!((2..16).contains(&out.rounds), "{case} {m:?}");
            assert!(out.valid(), "{case} {m:?} {:?}", out.reports);
            if case == "regular" && !reverse {
                x.lab.runtime = limited.clone();
                let retry = x.run(&s, Op::Difference, cap, mode, true);
                assert_eq!(retry.rounds, 1);
                assert_eq!(retry.seam.unwrap().status, SeamStatus::Limit);
                x.run(&s, Op::Difference, cap, Mode::Exact, true)
                    .same(&retry);
            }
        }
    }
}

#[test]
#[ignore = "strict Metal"]
fn protected_weights() {
    let mut x = Experiment::new();
    let s = uneven([1., 0.]);
    let cap = capacity(&s);
    // Compatible attributes still opt out of changing the fraction.
    let rows = vec![super::super::BooleanAttributes::default(); (cap - 1400) as usize];
    let mode = Mode::Early(rounds::SNAP, policy(), Some(&rows));
    x.lab.runtime = ring_matcher(&x.lab.d, Ring::Combined);
    let original = x.run(&s, Op::Difference, cap, mode, true);
    assert_eq!(original.seam.unwrap().status, SeamStatus::Matched);
    assert_eq!(original.seam.unwrap().inserted, 2);
    x.lab.runtime = matcher(&x.lab.d, &["bench_spacing"]);
    let spaced = x.run(&s, Op::Difference, cap, mode, true);
    original.same(&spaced);
    assert_eq!(original.seam, spaced.seam);
}
