//! Same input, same full solid check. Rotate the order on timed rounds.
use super::super::super::Timer;
use super::super::{Shape, adaptive, sat, volume};
use super::{
    BooleanAttributes, Experiment, Mode, Op, Policy, audit, bent, make, near, planar, provenance,
    short,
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
            short_edge: short(n).short_edge,
            ..angle
        };
        let protect = Policy {
            uv_tolerance: 1. / n as f32,
            normal_tolerance_degrees: 5.,
            ..combined
        };
        let modes: &[&str] = match case {
            "near" => &["exact", "short", "combined", "guarded"],
            "bent" => &["exact", "planar", "angle", "combined"],
            "uneven" => &["exact", "short", "combined", "guarded"],
            _ => &[
                "exact", "trace", "angle", "short", "planar", "combined", "guarded", "post",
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
                let mut counts_edit = [0u32; 7];
                let mut travel = 0.;
                if let Some(e) = out.edits.first() {
                    assert_eq!(e.unmatched, 0);
                    assert_eq!(e.input_faces, reference[0].reports[0].faces);
                    counts_edit = [
                        e.attempted,
                        e.short_collapses,
                        e.simplifications,
                        e.geometry_rejections,
                        e.attribute_rejections,
                        e.conflicts,
                        e.locked,
                    ];
                    travel = e.max_move;
                }
                let [attempts, shorts, simple, geo, attrs, conflicts, locked] = counts_edit;
                assert_eq!(r.faces as usize, m.faces.len() + 2 * post);
                let [a, b] = counts;
                let faces = m.faces.len();
                let pieces = out.split.pieces.iter().sum::<u32>();
                let checks = out.split.checks;
                let vol = out.volumes[0];
                let (small, shortest, worst) = audit::quality(m, n);
                eprintln!(
                    "CLEAN,{case},{k},{name},{a},{b},{pieces},{checks},{faces},{post},{attempts},{shorts},{simple},{geo},{attrs},{conflicts},{locked},{rim},{small},{shortest},{worst},{minimum},{travel},{vol},{:.4},{cpu_ms:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}",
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
