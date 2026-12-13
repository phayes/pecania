//! Charge the whole attempt, including discovery, copies and retries.
use super::super::Timer;
use super::adaptive::cleanup;
use super::adaptive::{AUTO, Policy, Proposal, propose, uneven};
use super::{Experiment, Mode, Op, ResultMesh, Shape, fixture, make, sat};
use crate::trials::volume;

const SHORT: Policy = Policy {
    short: 1. / 64.,
    ..AUTO
};
const SPLIT: Policy = Policy {
    split: true,
    ..AUTO
};
const DRIFT: Policy = Policy {
    travel: 1. / 16.,
    drift: 3. / 64.,
    ..AUTO
};
const DENIED: Policy = Policy { drift: 0., ..DRIFT };
const COARSE: Policy = Policy {
    travel: 0.375,
    short: 0.25,
    simplify: true,
    ..AUTO
};

#[test]
fn bounds() {
    for n in [8, 16] {
        let s = make(n, 3, false);
        let p = propose(&s, AUTO).unwrap();
        let aligned = make(n, 3, true);
        assert_eq!(p.mapping, fixture::known(&aligned, n));
        // A crease must survive even an oversized threshold.
        let records = 7 + (p.mapping[4] + p.mapping[5]) as usize;
        let corner = p.mapping[records + 1];
        let next = p.mapping[records + 6];
        let mut column = aligned[1].clone();
        assert!(super::edit::collapse(&mut column, next, corner).is_none());
        assert_eq!(column.faces, aligned[1].faces);
        for drift in [-1., f64::NAN, f64::INFINITY] {
            assert!(propose(&s, Policy { drift, ..AUTO }).is_none());
        }
        for (a, b) in p.shapes.iter().zip(aligned.iter()) {
            assert_eq!(a.xyz, b.xyz);
            assert_eq!(a.faces, b.faces);
        }
        assert!(propose(&s, DENIED).is_none());
        assert!(
            propose(
                &s,
                Policy {
                    drift: 0.044,
                    ..DRIFT
                }
            )
            .is_none()
        );
        assert_eq!(propose(&s, DRIFT).unwrap().radius, 31. / 32.);
        let mut invalid = s.clone();
        let shoulder = invalid[1]
            .xyz
            .iter_mut()
            .find(|p| p[2] == -5. / 32.)
            .unwrap();
        shoulder[2] += 1. / 128.;
        assert!(propose(&invalid, DRIFT).is_none());
        let coarse = propose(&s, COARSE).unwrap();
        assert_eq!(coarse.mapping[6], 2 * n as u32);
        assert_eq!(coarse.collapses, 4 * n as usize);
        let u = uneven(s);
        assert!(propose(&u, AUTO).is_none());
        assert!(
            propose(
                &u,
                Policy {
                    short: 0.001,
                    ..SHORT
                }
            )
            .is_none()
        );
        let p = propose(&u, SHORT).unwrap();
        assert_eq!(p.collapses, 4 * n as usize);
        assert_eq!(p.mapping, fixture::known(&aligned, n));
        assert_eq!(propose(&u, SPLIT).unwrap().splits, 4 * n as usize);
    }
}

fn expected(radius: f32) -> f64 {
    // Between z=-5/32 and z=0 the wall is a square frustum.
    let r = f64::from(radius);
    11.537109375 + 4. * (5. / 32.) * (2. - r - r * r) / 3.
}

fn cost(
    x: &Experiment,
    input: &[Shape; 2],
    cap: u32,
    p: Option<&Proposal>,
    audit: bool,
) -> (ResultMesh, bool) {
    if let Some(p) = p {
        let o = x.run(
            &p.shapes,
            Op::Difference,
            cap,
            Mode::Matched(&p.mapping),
            audit,
        );
        if o.valid() {
            return (o, false);
        }
    }
    (x.run(input, Op::Difference, cap, Mode::Exact, audit), true)
}

#[test]
#[ignore = "strict Metal"]
fn safety() {
    let x = Experiment::new();
    let src = make(4, 3, false);
    let cap = 1600;
    let direct = x.run(&src, Op::Difference, cap, Mode::Exact, true);
    let denied = propose(&src, DENIED);
    assert!(denied.is_none());
    let (unchanged, fallback) = cost(&x, &src, cap, denied.as_ref(), true);
    assert!(fallback);
    direct.same(&unchanged);
    let mut p = propose(&src, DRIFT).unwrap();
    assert_ne!(p.radius, 1.);
    // Fail after preparation and upload, then rerun on the untouched inputs.
    p.mapping[2] += 1;
    let (retried, fallback) = cost(&x, &src, cap, Some(&p), true);
    assert!(fallback);
    direct.same(&retried);
    let small = make(8, 3, false);
    let uneven = uneven(small.clone());
    for (policy, input) in [
        (SHORT, &uneven),
        (SPLIT, &uneven),
        (DRIFT, &small),
        (COARSE, &small),
    ] {
        let p = propose(input, policy).unwrap();
        let (o, retry) = cost(&x, input, 4096, Some(&p), true);
        assert!(!retry);
        let reference = x.run(&p.shapes, Op::Difference, 4096, Mode::Exact, true);
        reference.same(&o);
        super::audit::boundary(&o.output[0], p.radius);
        assert!((o.volumes[0] - expected(p.radius)).abs() < 1e-10);
    }
}

#[test]
#[ignore = "strict Metal, set MOPMESH_ADAPT to the number of timed rounds"]
fn profile_adaptive() {
    let Ok(rounds) = std::env::var("MOPMESH_ADAPT") else {
        return;
    };
    let rounds = rounds.parse::<usize>().unwrap();
    let reverse = std::env::var_os("MOPMESH_REVERSE").is_some();
    let x = Experiment::new();
    let timer = Timer::new(&x.lab.d);
    for (n, w) in [(8, 5), (16, 3)] {
        let normal = make(n, w, false);
        let f = normal[0].faces.len();
        let extra = uneven(normal.clone());
        let cap = 2 * f as u32 + 64 * n as u32;
        for s in normal.iter().chain(extra.iter()) {
            sat::check(s);
        }
        // name, original operands, optional alignment policy, optional
        // post-publication cleanup threshold, exact comparison schedule
        let modes = [
            ("original", &normal, None, None, Mode::Exact),
            ("automatic", &normal, Some(AUTO), None, Mode::Exact),
            ("coarse", &normal, Some(COARSE), None, Mode::Exact),
            ("drift", &normal, Some(DRIFT), None, Mode::Exact),
            ("fallback", &normal, Some(DENIED), None, Mode::Exact),
            ("retry", &normal, Some(AUTO), None, Mode::Exact),
            (
                "original_post",
                &normal,
                None,
                Some(0.5 / f64::from(n)),
                Mode::Exact,
            ),
            ("unequal", &extra, None, None, Mode::Exact),
            ("unequal_indexed", &extra, None, None, Mode::Indexed),
            ("insert", &extra, Some(SPLIT), None, Mode::Exact),
            ("collapse", &extra, Some(SHORT), None, Mode::Exact),
            (
                "insert_post",
                &extra,
                Some(SPLIT),
                Some(SHORT.short),
                Mode::Exact,
            ),
        ];
        for k in 0..=rounds {
            for j in 0..modes.len() {
                let idx = (j + k) % modes.len();
                let (name, input, policy, post, base) =
                    modes[if reverse { modes.len() - 1 - idx } else { idx }];
                let start = timer.start();
                let mut p = policy.and_then(|policy| propose(input, policy));
                // Synthetic stale mapping. Include the rejected submission
                // and fresh exact retry in the timed window.
                if name == "retry" {
                    p.as_mut().unwrap().mapping[2] += 1;
                }
                let discovery = if policy.is_some() {
                    start.elapsed().as_secs_f64() * 1000.
                } else {
                    0.
                };
                let (mut o, retry) = if policy.is_some() {
                    cost(&x, input, cap, p.as_ref(), k == 0)
                } else {
                    (x.run(input, Op::Difference, cap, base, k == 0), false)
                };
                assert_eq!(retry, matches!(name, "fallback" | "retry"), "{name} {f}");
                assert!(
                    o.valid(),
                    "{name} {f} {:?} {:?} {:?}",
                    o.split,
                    o.labels,
                    o.reports
                );
                let before = o.output[0].faces.len();
                let mut removed = 0;
                let mut cleanup_ms = 0.;
                if let Some(tol) = post {
                    let t = std::time::Instant::now();
                    removed = cleanup(&mut o.output[0], tol).unwrap();
                    cleanup_ms = t.elapsed().as_secs_f64() * 1000.;
                    assert!(removed > 0, "{name}");
                    assert_eq!(o.output[0].faces.len() + 2 * removed, before);
                    x.lab.certify_genus(&o.output[0], 0);
                    o.volumes[0] = volume(&o.output[0]);
                }
                let s = timer.stop_attempts(&x.lab, start, 1 + usize::from(name == "retry"));
                let (inserted, collapsed, r) = p
                    .as_ref()
                    .filter(|_| !retry)
                    .map_or((0, 0, 1.), |p| (p.splits, p.collapses, p.radius));
                eprintln!(
                    "ADAPT,{f},{k},{name},{inserted},{collapsed},{removed},{before},{},{},{},{:.3},{discovery:.3},{cleanup_ms:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3}",
                    o.output[0].faces.len(),
                    o.split.pieces.iter().sum::<u32>(),
                    o.split.checks,
                    s.wall,
                    s.prepare,
                    s.search,
                    s.cuts,
                    s.split,
                    s.verify,
                    s.classify,
                    s.select,
                    s.index,
                    s.build,
                    s.check
                );
                assert!(
                    (o.volumes[0] - expected(r)).abs() < 1e-10,
                    "{name} {:?}",
                    o.volumes
                );
                if k == 0 {
                    let (edges, shortest) = super::audit::boundary(&o.output[0], r);
                    eprintln!("RIM,{f},{name},{edges},{shortest}");
                    if let Some(p) = p {
                        for shape in &p.shapes {
                            sat::check(shape);
                        }
                    }
                    sat::check(&o.output[0]);
                }
            }
        }
    }
}
