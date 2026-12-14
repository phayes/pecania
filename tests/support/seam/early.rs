#[path = "early/profile.rs"]
mod profile;
use super::{
    BooleanAttributes, BooleanCleanup as Policy, BooleanReport, Experiment, Mode, Op, PairJob, R,
    RefinementReport, ResultMesh, S, SeamReport, SeamStatus, Shape, adaptive, app, audit, make,
};
const SNAP: f32 = 0.1;
fn policy() -> Policy {
    Policy {
        short_edge: 1. / 64.,
        max_normal_change_degrees: 0.,
        ..Default::default()
    }
}

#[test]
#[ignore = "strict Metal"]
fn early_meshes() {
    let x = Experiment::new();
    for (n, w) in [(4, 3), (8, 5), (16, 3)] {
        for label in ["equal", "uneven", "aligned", "insert", "simplify"] {
            let mut s = make(n, w, label == "aligned");
            if matches!(label, "uneven" | "insert" | "simplify") {
                s = adaptive::uneven(s);
            }
            let mut opts = policy();
            if label == "insert" || label == "simplify" {
                opts.short_edge = 0.;
            }
            if label == "simplify" {
                opts.simplify_distance = 1. / 32.;
            }
            let o = x.run(
                &s,
                Op::Difference,
                6800,
                Mode::Early(SNAP, opts, None),
                true,
            );
            let m = o.seam.unwrap();
            assert_eq!(m.status, SeamStatus::Matched, "{n} {label} {m:?}");
            assert!(o.valid(), "{:?}", o.labels);
            let (edges, _) = audit::boundary(&o.output[0], 1.);
            assert_eq!(m.paired, (4 * n) as u32);
            assert_eq!(edges, (m.paired + m.inserted) as usize);
            assert!(m.max_move <= SNAP);
            assert_eq!(o.volumes[0], 11.537109375);
            let surplus = m.short_collapses + m.simplifications + m.inserted;
            match label {
                "aligned" => assert_eq!(m.max_move, 0.),
                "equal" => assert_eq!(surplus, 0),
                "insert" => assert_eq!(m.inserted, m.paired),
                "uneven" => assert_eq!(m.short_collapses, if n == 4 { 0 } else { m.paired }),
                "simplify" => assert!(m.simplifications > 0 && surplus == m.paired),
                _ => unreachable!(),
            }
            correspondence(&o, &s);
        }
    }
}

// Inspect the actual pair table and donors. Every live adjacency must
// have a unique reverse. Interpolated coordinates stay within budget.
pub(super) fn correspondence(o: &ResultMesh, s: &[Shape; 2]) {
    let report = o.seam.unwrap();
    let n = s[0].faces.len() + s[1].faces.len();
    let (faces, rest) = o.auxiliary.split_at(n * 368);
    let links = &rest[..172 * n];
    let mut inserted = 0;
    let mut barriers = 0;
    let mut retired = 0;
    let mut moved = 0.;
    let row = |i: usize| &faces[i * 368..][..368];
    for i in 0..n {
        let r = row(i);
        let count = r[365] as usize;
        assert!(count <= 8);
        if count == 0 {
            retired += 1;
            continue;
        }
        assert_eq!(r[364], 2 + r[365]);
        let mesh = usize::from(i >= s[0].faces.len());
        let f = s[mesh].faces[i - mesh * s[0].faces.len()];
        let source = f.map(|k| s[mesh].xyz[k as usize]);
        for k in 0..r[364] as usize {
            let a = &r[8 * k..];
            let w = [0, 1, 2].map(|j| f32::from_bits(a[4 + j]));
            assert!(w.iter().all(|x| (0.0..=1.).contains(x)));
            assert!((w.iter().sum::<f32>() - 1.).abs() < 1e-6);
            if k < 3 {
                assert_eq!(w[k], 1.);
            } else {
                assert_eq!(w.iter().filter(|&&x| x == 0.).count(), 1);
                inserted += 1;
            }
            let distance = (0..3)
                .map(|j| {
                    let old = (0..3).map(|h| w[h] * source[h][j]).sum::<f32>();
                    (f32::from_bits(a[j]) - old).powi(2)
                })
                .sum::<f32>()
                .sqrt();
            moved = f32::max(moved, distance);
        }
        for p in 0..count {
            let t = &r[192 + 4 * p..];
            for k in 0..3 {
                let mate = links[172 * i + 4 * p + k];
                let j = (mate >> 6) as usize;
                let q = (mate & 63) as usize;
                assert_eq!(mesh, usize::from(j >= s[0].faces.len()));
                assert!(q < row(j)[365] as usize);
                let other = &row(j)[192 + 4 * q..];
                let directed = (t[3] >> k) & 1;
                barriers += directed;
                let rev = (0..3)
                    .find(|&h| links[172 * j + 4 * q + h] == ((i * 64 + p) as u32))
                    .unwrap();
                assert_eq!((other[3] >> rev) & 1, directed);
                for delta in 0..2 {
                    let a = t[(k + delta) % 3] as usize;
                    let b = other[(rev + 1 - delta) % 3] as usize;
                    assert_eq!(&r[8 * a..8 * a + 4], &row(j)[8 * b..8 * b + 4]);
                    assert_eq!(r[8 * a + 7], row(j)[8 * b + 7]);
                }
            }
        }
    }
    assert!(moved <= report.max_move);
    assert_eq!(
        retired,
        2 * (report.short_collapses + report.simplifications)
    );
    assert_eq!(inserted, 2 * report.inserted);
    assert_eq!(barriers, 4 * (report.paired + report.inserted));
}

// Split a 30/64 interval 3/64 from one end. t = 1/10 rounds
// differently from 1-(1-t). The opposite triangles must nevertheless
// reconstruct identical UVs and normals from continuous source data.
#[test]
#[ignore = "strict Metal"]
fn inserted_weights() {
    let x = Experiment::new();
    let mut s = make(4, 3, false);
    let r = 15. / 16.;
    let [a, b] =
        [-r, -r / 2.].map(|u| s[0].xyz.iter().position(|&p| p == [u, -r, 0., 1.]).unwrap() as u32);
    super::edit::split(&mut s[0], a, b, [-r + 3. / 64., -r, 0., 1.]).unwrap();
    let s = super::cleanup::shifted(s);
    let attrs: Vec<_> = s
        .iter()
        .flat_map(|m| {
            m.faces
                .iter()
                .map(|f| {
                    let uv = f.map(|v| {
                        let p = m.xyz[v as usize];
                        if p[0] == 7.5 { [1., 0.] } else { [0., 1.] }
                    });
                    BooleanAttributes {
                        group: 7,
                        uv,
                        normals: uv.map(|[u, v]| [u, v, 1.]),
                    }
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let opts = Policy {
        short_edge: 0.,
        ..policy()
    };
    let o = x.run(
        &s,
        Op::Difference,
        1400,
        Mode::Early(SNAP, opts, Some(&attrs)),
        true,
    );
    let m = o.seam.unwrap();
    assert!(o.valid() && m.status == SeamStatus::Matched, "{m:?}");
    assert_eq!(m.inserted, 1);
    assert!(m.max_move <= SNAP);
    correspondence(&o, &s);
    let mut uses = 0;
    for (r, attr) in o.auxiliary.as_chunks::<368>().0.iter().zip(&attrs) {
        if r[364] != 4 {
            continue;
        }
        uses += 1;
        let w = [0, 1, 2].map(|j| f32::from_bits(r[28 + j]));
        let interpolate = |a: [f32; 3]| (0..3).map(|j| w[j] * a[j]).sum::<f32>();
        let uv = [0, 1].map(|k| interpolate(attr.uv.map(|a| a[k])));
        let normal = [0, 1, 2].map(|k| interpolate(attr.normals.map(|a| a[k])));
        assert_eq!(uv, [0.1, 0.9]);
        assert_eq!(normal, [0.1, 0.9, 1.]);
    }
    assert_eq!(uses, 2);
}

#[test]
#[ignore = "strict Metal"]
fn shared_survivor_and_fan_limit() {
    let x = Experiment::new();
    let mut s = make(4, 3, false);
    // Two short seam edges on opposite sides of a single anchor.
    let r = 15. / 16.;
    let [mid, a, b] = [0., -r / 2., r / 2.]
        .map(|u| s[0].xyz.iter().position(|&p| p == [u, -r, 0., 1.]).unwrap() as u32);
    for (end, dx) in [(a, -1. / 128.), (b, 1. / 128.)] {
        super::edit::split(&mut s[0], mid, end, [dx, -r, 0., 1.]).unwrap();
    }
    let early = Mode::Early(SNAP, policy(), None);
    let o = x.run(&s, Op::Difference, 1400, early, true);
    let m = o.seam.unwrap();
    assert!(o.valid() && m.status == SeamStatus::Matched, "{m:?}");
    assert_eq!(m.short_collapses, 2);
    assert_eq!(o.volumes[0], 11.537109375);
    audit::boundary(&o.output[0], 1.);
    correspondence(&o, &s);

    // Refine the opposite edge of an unrelated triangle six times.
    // Each adjacent apex now has at least 64 incident triangles.
    let [_, b, c] = s[0].faces[0];
    let mut edges = vec![(b, c)];
    for _ in 0..6 {
        let mut next = Vec::new();
        for (u, v) in edges {
            let [p, q] = [u, v].map(|k| s[0].xyz[k as usize]);
            let xyz = std::array::from_fn(|i| (p[i] + q[i]) * 0.5);
            let mid = super::edit::split(&mut s[0], u, v, xyz).unwrap();
            next.extend([(u, mid), (mid, v)]);
        }
        edges = next;
    }
    let o = x.run(&s, Op::Difference, 1800, early, true);
    assert_eq!(o.seam.unwrap().status, SeamStatus::Limit);
    let exact = x.run(&s, Op::Difference, 1800, Mode::Exact, true);
    exact.same(&o);
}

#[test]
#[ignore = "strict Metal"]
fn operations_and_permutations() {
    let x = Experiment::new();
    let mut s = make(4, 3, false);
    // Change frame, vertex ordering, facet order, and operand order.
    for mesh in &mut s {
        for p in &mut mesh.xyz {
            *p = [8. + p[2], 8. - p[1], 8. + p[0], 1.];
        }
        mesh.xyz.reverse();
        mesh.faces.reverse();
        for f in &mut mesh.faces {
            *f = f.map(|k| mesh.xyz.len() as u32 - 1 - k);
        }
    }
    s.reverse();
    for op in [
        Op::Union,
        Op::Intersection,
        Op::Difference,
        Op::ReverseDifference,
        Op::Xor,
    ] {
        let a = x.run(&s, op, 1400, Mode::Exact, true);
        let b = x.run(&s, op, 1400, Mode::Early(SNAP, policy(), None), true);
        assert!(a.valid() && b.valid());
        assert_eq!(a.volumes, b.volumes);
        assert_eq!(b.seam.unwrap().status, SeamStatus::Matched);
        correspondence(&b, &s);
    }
}

#[test]
#[ignore = "strict Metal"]
fn fallback() {
    let x = Experiment::new();
    let s = make(4, 3, false);
    let exact = x.run(&s, Op::Difference, 1400, Mode::Exact, true);
    for k in 0..5 {
        let mut attrs = vec![BooleanAttributes::default(); s[0].faces.len() * 2];
        for (i, row) in attrs.iter_mut().enumerate() {
            match k {
                2 => row.group = i as u32,
                3 => row.uv = [[i as f32, 0.]; 3],
                4 => row.normals = [[1., i as f32, 0.]; 3],
                _ => (),
            }
        }
        let radius = match k {
            0 => 0.,
            1 => 0.005,
            _ => SNAP,
        };
        let o = x.run(
            &s,
            Op::Difference,
            1400,
            Mode::Early(radius, policy(), Some(&attrs)),
            true,
        );
        let m = o.seam.unwrap();
        assert_ne!(m.status, SeamStatus::Matched);
        if k >= 2 {
            assert!(m.attribute_vetoes > 0);
        }
        exact.same(&o);
    }
    let mut missed = s.clone();
    missed[1] = missed[1]
        .clone()
        .block([1.125, -0.25, -0.25], [1.5, 0.25, 0.25], false);
    let missed = super::cleanup::shifted(missed);
    let o = x.run(
        &missed,
        Op::Difference,
        1600,
        Mode::Early(SNAP, policy(), None),
        true,
    );
    let a = x.run(&missed, Op::Difference, 1600, Mode::Exact, true);
    assert_ne!(o.seam.unwrap().status, SeamStatus::Matched);
    assert!(o.valid() && a.valid(), "{:?}", o.split);
    assert_eq!(o.volumes, a.volumes);
    assert_eq!(o.split, a.split);
}

#[test]
#[ignore = "strict Metal"]
fn mixed_batch() {
    let x = Experiment::new();
    let lab = &x.lab;
    let s = make(4, 3, false);
    let src = lab.operands(&s, &[(0, 1)], 4096);
    let jobs = app::storage(
        &lab.d,
        "mixed jobs",
        &[
            PairJob::new(0, 1, 1, 1).words(),
            PairJob::new(1, 0, 1, 1).words(),
            PairJob::new(0, 1, 1, 2).words(),
        ],
    );
    let mut rows = vec![BooleanAttributes::default(); 3 * src.slots as usize];
    for (i, r) in rows[src.slots as usize..2 * src.slots as usize]
        .iter_mut()
        .enumerate()
    {
        r.group = i as u32;
    }
    let mut e = lab.d.create_command_encoder(&Default::default());
    src.positions.mark_written(&mut e);
    src.solid.encode_capture(&mut e);
    src.solid.encode_validation(&mut e);
    let early = src
        .solid
        .intersections(&jobs, 3, 4096)
        .unwrap()
        .match_seams(src.slots, SNAP, policy(), Some(&rows))
        .unwrap();
    let pair = early.encode(&mut e);
    let diff = pair
        .construct(Op::Difference, 1400)
        .unwrap()
        .encode(&mut e)
        .prepare_geometry()
        .unwrap()
        .validate_solid()
        .unwrap()
        .encode(&mut e);
    let union = pair
        .construct(Op::Union, 1400)
        .unwrap()
        .encode(&mut e)
        .prepare_geometry()
        .unwrap()
        .validate_solid()
        .unwrap()
        .encode(&mut e);
    let raw = app::finish(
        &lab.d,
        &lab.q,
        e,
        &[
            early.reports(),
            early.fallback_reports(),
            diff.reports(),
            union.reports(),
        ],
    );
    let at = |i: usize| bytemuck::cast_slice(&raw[i * 16..i * 16 + 16]);
    for (i, tag) in [
        SeamStatus::Matched,
        SeamStatus::Protected,
        SeamStatus::NoCandidate,
    ]
    .into_iter()
    .enumerate()
    {
        let m = SeamReport::from_bytes(at(i)).unwrap();
        assert_eq!(m.status, tag);
        let r = RefinementReport::from_bytes(at(i + 3)).unwrap();
        assert_eq!(r.status, if i == 1 { R::Verified } else { R::NoPair });
        for base in [6, 9] {
            let b = BooleanReport::from_bytes(at(i + base)).unwrap();
            assert_eq!(b.status, if i == 2 { S::NoPair } else { S::Valid });
        }
    }
}

fn tapered() -> [Shape; 2] {
    let mut s = make(8, 5, false);
    for p in &mut s[1].xyz {
        if p[2] == -1. / 32. {
            p[0] *= 255. / 256.;
            p[1] *= 255. / 256.;
        }
    }
    super::cleanup::shifted(s)
}

fn loosened() -> Policy {
    Policy {
        max_normal_change_degrees: 10.,
        ..policy()
    }
}

#[test]
#[ignore = "strict Metal"]
fn drift_and_crease() {
    let x = Experiment::new();
    let s = tapered();
    let a = x.run(
        &s,
        Op::Difference,
        3200,
        Mode::Early(SNAP, policy(), None),
        true,
    );
    let b = x.run(
        &s,
        Op::Difference,
        3200,
        Mode::Early(SNAP, loosened(), None),
        true,
    );
    assert!(a.valid() && b.valid());
    assert_eq!(a.seam.unwrap().status, SeamStatus::Distortion);
    assert_eq!(b.seam.unwrap().status, SeamStatus::Matched);
    assert!(b.seam.unwrap().max_move <= SNAP);
    correspondence(&b, &s);
    assert_ne!(a.volumes, b.volumes);

    let s = cavity();
    let o = x.run(
        &s,
        Op::Difference,
        3200,
        Mode::Early(SNAP, loosened(), None),
        true,
    );
    let exact = x.run(&s, Op::Difference, 3200, Mode::Exact, true);
    assert_eq!(
        o.seam.unwrap().status,
        SeamStatus::Contact,
        "{:?} {:?}",
        o.seam,
        o.split
    );
    assert!(o.valid() && exact.valid());
    assert_eq!(o.volumes, exact.volumes);
    assert_eq!(o.output[0].xyz, exact.output[0].xyz);
    assert_eq!(o.output[0].faces, exact.output[0].faces);
}

// An internal void separates the old and proposed wall locations.
// Neither the original contact pairs nor local normals reveal it.
pub(super) fn cavity() -> [Shape; 2] {
    let mut s = tapered();
    let count = s[0].faces.len();
    let gap = 7. / 2048.;
    s[0] = s[0].clone().block(
        [7. + gap, 7. + gap, 8. - 1. / 256.],
        [9. - gap, 9. - gap, 8. - 1. / 1024.],
        false,
    );
    for f in &mut s[0].faces[count..] {
        f.swap(0, 1);
    }
    s
}

// Repeat the 3.6j size limit without giving the matcher any hints.
// This is a reachability check, not a timing sample. Refused jobs cannot
// be counted as fast answers even when a different policy succeeds.
#[test]
#[ignore = "strict Metal"]
fn exact_work_limit() {
    let mut x = Experiment::new();
    let s = make(16, 11, false);
    assert_eq!(s.each_ref().map(|m| m.faces.len()), [3840, 3840]);
    let cap = 8448;
    // WorkLimit clears piece counts. Use the 3.6j indexed verifier
    // on the very same splitter to check that subdivision itself fits.
    let indexed = x.run(&s, Op::Difference, cap, Mode::Indexed, true);
    assert!(indexed.valid());
    assert_eq!(indexed.split.pieces.iter().sum::<u32>(), cap);
    audit::boundary(&indexed.output[0], 1.);
    let exact = x.run(&s, Op::Difference, cap, Mode::Exact, false);
    assert_eq!(exact.split.status, R::WorkLimit);
    assert!(!exact.valid() && exact.output[0].faces.is_empty());

    let refused = x.run(
        &s,
        Op::Difference,
        cap,
        Mode::Early(1. / 128., policy(), None),
        false,
    );
    assert_eq!(refused.seam.unwrap().status, SeamStatus::Incomplete);
    assert_eq!(refused.split, exact.split);
    assert_eq!(refused.reports, exact.reports);
    assert!(!refused.valid() && refused.output[0].faces.is_empty());

    let matched = x.run(
        &s,
        Op::Difference,
        cap,
        Mode::Early(SNAP, policy(), None),
        true,
    );
    let r = matched.seam.unwrap();
    assert!(matched.valid() && r.status == SeamStatus::Matched, "{r:?}");
    assert_eq!(r.paired, 64);
    assert_eq!(r.retained, [3840, 3840]);
    assert_eq!(matched.volumes, [11.537109375]);
    assert_eq!(matched.volumes, indexed.volumes);
    assert_eq!(audit::boundary(&matched.output[0], 1.).0, 64);
    correspondence(&matched, &s);

    // The new schedules all retain exhaustive admission, unlike 3.6j.
    for schedule in ["directed", "bvh", "bvh_once"] {
        x.lab.runtime = super::super::schedule(super::Runtime::new(&x.lab.d), schedule);
        let limited = x.run(&s, Op::Difference, cap, Mode::Exact, false);
        assert_eq!(limited.split, exact.split);
        assert_eq!(limited.reports, exact.reports);
        assert!(!limited.valid() && limited.output[0].faces.is_empty());
    }
}
