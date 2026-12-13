//! Same input, same full solid check. Rotate the order on timed rounds.
use super::super::super::Timer;
use super::super::{Shape, adaptive, sat, volume};
use super::{
    BooleanAttributes, Experiment, Mode, Op, Policy, audit, bent, make, near, planar, provenance,
    short, snap,
};

fn attributes(s: &[Shape; 2]) -> Vec<BooleanAttributes> {
    let mut rows = vec![];
    for (i, mesh) in s.iter().enumerate() {
        for f in &mesh.faces {
            let p = f.map(|v| mesh.xyz[v as usize]);
            // A group boundary every eight triangles and continuous UVs.
            rows.push(BooleanAttributes {
                group: (rows.len() / 8) as u32,
                uv: p.map(|p| [p[0] + p[2], p[1] + i as f32]),
                normals: p.map(|p| [p[0], p[1], 16.]),
            });
        }
    }
    rows
}

// Count each undirected edge once on these closed meshes. Quality is
// 4 sqrt(3) area / sum(edge^2), equal to one for an equilateral triangle.
// These diagnostics run after stopping the timer.
fn quality(m: &Shape, n: i32) -> (usize, f64, f64) {
    let mut small = 0;
    let mut shortest = f64::INFINITY;
    let mut worst = f64::INFINITY;
    for f in &m.faces {
        let delta: [[_; 3]; 3] = std::array::from_fn(|i| {
            let a = m.xyz[f[i] as usize];
            let b = m.xyz[f[(i + 1) % 3] as usize];
            std::array::from_fn(|j| f64::from(b[j]) - f64::from(a[j]))
        });
        let square = |v: [f64; 3]| v.into_iter().map(|x| x * x).sum::<f64>();
        let d2 = delta.map(square);
        for i in 0..3 {
            if f[i] < f[(i + 1) % 3] {
                small += usize::from(d2[i] <= (0.5 / f64::from(n)).powi(2));
            }
            shortest = shortest.min(d2[i]);
        }
        let [a, b, _] = delta;
        let cross = std::array::from_fn(|i| {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            a[j] * b[k] - a[k] * b[j]
        });
        worst = worst.min((12. * square(cross)).sqrt() / d2.iter().sum::<f64>());
    }
    (small, shortest.sqrt(), worst)
}

#[test]
#[ignore = "strict Metal, set MOPMESH_CLEANUP to timed rounds"]
fn profile_cleanup() {
    let Ok(rounds) = std::env::var("MOPMESH_CLEANUP") else {
        return;
    };
    let rounds = rounds.parse::<usize>().unwrap();
    let reverse = std::env::var_os("MOPMESH_REVERSE").is_some();
    let x = Experiment::new();
    let timer = Timer::new(&x.lab.d);
    for (case, n, shapes) in [
        ("regular", 8, make(8, 5, false)),
        ("dense", 16, make(16, 3, false)),
        ("uneven", 16, adaptive::uneven(make(16, 3, false))),
        ("near", 8, near(8, 5)),
        ("bent", 16, bent(16, 3)),
    ] {
        let counts = shapes.each_ref().map(|s| s.faces.len());
        let cap = counts.iter().sum::<usize>() as u32 + 64 * n as u32;
        let rows = attributes(&shapes);
        let angle = Policy {
            simplify_angle_degrees: 5.,
            ..planar(n)
        };
        let combined = Policy {
            snap_distance: snap().snap_distance,
            short_edge: short(n).short_edge,
            ..angle
        };
        let protect = Policy {
            uv_tolerance: 1. / n as f32,
            normal_tolerance_degrees: 5.,
            ..combined
        };
        let modes: &[&str] = match case {
            "near" => &["exact", "snap", "combined", "guarded"],
            "bent" => &["exact", "planar", "angle", "combined"],
            "uneven" => &["exact", "short", "combined", "guarded"],
            _ => &[
                "exact", "trace", "snap", "short", "planar", "combined", "guarded", "post",
            ],
        };
        let mut reference: Vec<super::super::ResultMesh> = Vec::new();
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
                    "exact" | "post" => Mode::Exact,
                    "trace" => Mode::Clean(Policy::default(), None),
                    "snap" => Mode::Clean(
                        if case == "near" {
                            snap()
                        } else {
                            Policy {
                                snap_distance: 0.625 / n as f32,
                                ..Default::default()
                            }
                        },
                        None,
                    ),
                    "short" => Mode::Clean(short(n), None),
                    "planar" => Mode::Clean(planar(n), None),
                    "angle" => Mode::Clean(angle, None),
                    "combined" => Mode::Clean(combined, None),
                    "guarded" => Mode::Clean(protect, Some(&rows)),
                    _ => unreachable!(),
                };
                let start = timer.start();
                let mut out = x.run(&shapes, Op::Difference, cap, mode, k == 0);
                assert!(
                    out.valid(),
                    "{case} {name} {:?} {:?} {:?}",
                    out.split,
                    out.reports,
                    out.edits
                );
                let mut post = 0;
                let mut cpu_ms = 0.;
                if name == "post" {
                    let t = std::time::Instant::now();
                    post = adaptive::cleanup(&mut out.output[0], 0.5 / f64::from(n)).unwrap();
                    cpu_ms = t.elapsed().as_secs_f64() * 1000.;
                    x.lab.certify_genus(&out.output[0], 0);
                    out.volumes[0] = volume(&out.output[0]);
                }
                let s = timer.stop(&x.lab, start, false);
                assert_eq!(s.rebase, 0., "unexpected rebase outside the CSV stages");
                if k == 0 {
                    if !out.edits.is_empty() {
                        provenance(&out);
                    }
                    if name == "post" {
                        sat::check(&out.output[0]);
                    }
                    if name == "trace" {
                        out.same(&reference[0]);
                    }
                }
                let r = out.reports[0];
                let m = &out.output[0];
                let (rim, minimum) = if matches!(case, "near" | "bent") {
                    (0, 0.)
                } else {
                    assert_eq!(out.volumes[0], 11.537109375);
                    audit::boundary(m, 1.)
                };
                let mut counts_edit = [0u32; 9];
                let mut travel = 0.;
                if let Some(e) = out.edits.first() {
                    assert_eq!(e.unmatched, 0);
                    assert_eq!(e.input_faces, reference[0].reports[0].faces);
                    counts_edit = [
                        e.attempted,
                        e.vertex_snaps,
                        e.edge_snaps,
                        e.short_collapses,
                        e.simplifications,
                        e.geometry_rejections,
                        e.attribute_rejections,
                        e.conflicts,
                        e.locked,
                    ];
                    travel = e.max_move;
                }
                let [
                    attempts,
                    vertex,
                    edge,
                    shorts,
                    simple,
                    geo,
                    attrs,
                    conflicts,
                    locked,
                ] = counts_edit;
                assert_eq!(r.faces as usize, m.faces.len() + 2 * post);
                let [a, b] = counts;
                let faces = m.faces.len();
                let pieces = out.split.pieces.iter().sum::<u32>();
                let checks = out.split.checks;
                let vol = out.volumes[0];
                let (small, shortest, worst) = quality(m, n);
                eprintln!(
                    "CLEAN,{case},{k},{name},{a},{b},{pieces},{checks},{faces},{post},{attempts},{vertex},{edge},{shorts},{simple},{geo},{attrs},{conflicts},{locked},{rim},{small},{shortest},{worst},{minimum},{travel},{vol},{:.4},{cpu_ms:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}",
                    s.wall,
                    s.prepare,
                    s.search,
                    s.cuts,
                    s.split,
                    s.verify,
                    s.classify,
                    s.select,
                    s.index,
                    s.cleanup,
                    s.repack,
                    s.build,
                    s.check
                );
                if k == 0 {
                    reference.push(out);
                } else {
                    let prior = &reference[idx];
                    assert_eq!(prior.edits, out.edits);
                    assert_eq!(prior.reports, out.reports);
                    assert!(prior.output[0].faces == m.faces && prior.output[0].xyz == m.xyz);
                }
            }
        }
    }
}

// The failure path still owes the caller a valid mesh. Charge the
// readback before retry, keeping the original classified pair on-device.
#[test]
#[ignore = "strict Metal, set MOPMESH_CLEANUP to timed rounds"]
fn profile_retry() {
    use super::{BooleanReport, CleanupReport, S, app, cavity};
    let Ok(rounds) = std::env::var("MOPMESH_CLEANUP") else {
        return;
    };
    let rounds = rounds.parse::<usize>().unwrap();
    let reverse = std::env::var_os("MOPMESH_REVERSE").is_some();
    let x = Experiment::new();
    let lab = &x.lab;
    let timer = Timer::new(&lab.d);
    let shapes = cavity();
    let mut reference: Option<Shape> = None;
    for k in 0..=rounds {
        let retry_first = k > 0 && (k.is_multiple_of(2) != reverse);
        for retry in [retry_first, !retry_first] {
            let start = timer.start();
            let src = lab.operands(&shapes, &[(0, 1)], 4096);
            let mut e = lab.d.create_command_encoder(&Default::default());
            let set = lab.classify(&src, true, &mut e);
            let mut snaps = 0;
            if retry {
                let out = set
                    .pair
                    .select_with_cleanup(Op::Intersection, 3200, snap(), None)
                    .unwrap()
                    .encode(&mut e);
                let raw = app::finish(
                    &lab.d,
                    &lab.q,
                    e,
                    &[out.reports(), out.edits().unwrap().reports()],
                );
                let report = BooleanReport::from_bytes(bytemuck::cast_slice(&raw[..16])).unwrap();
                assert_eq!((report.status, report.epoch), (S::NotSolid, 0));
                let edits = CleanupReport::from_bytes(bytemuck::cast_slice(&raw[16..])).unwrap();
                snaps = edits.vertex_snaps + edits.edge_snaps;
                assert!(snaps > 0);
                e = lab.d.create_command_encoder(&Default::default());
            }
            let mut result = lab.select(&set, Op::Intersection, 3200, e);
            let s = timer.stop(lab, start, false);
            assert_eq!(s.rebase, 0.);
            let r = result.pop().unwrap();
            assert_eq!(r.boolean.status, S::Valid);
            assert_eq!(r.components, 2);
            if k == 0 {
                sat::check(&r.shape);
            }
            let name = if retry { "retry" } else { "exact" };
            eprintln!(
                "RETRY,{k},{name},{snaps},{},{:.4},{:.4},{:.4},{:.4}",
                r.boolean.faces,
                s.wall,
                s.verify,
                s.cleanup + s.repack,
                s.check
            );
            if let Some(prior) = &reference {
                assert!(r.shape.faces == prior.faces && r.shape.xyz == prior.xyz);
            } else {
                reference = Some(r.shape);
            }
        }
    }
}
