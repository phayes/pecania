//! Single-pair comparison of bounded correspondence proposals.
use super::{
    BooleanCleanup, Experiment, Mode, Op, R, ROOT, Runtime, SeamStatus, Shape, WorkgroupConfig,
    adaptive, app, audit, benchmark, early, make, wgpu,
};

use mopmesh::workgroup::gpu::{Intersections, Refinement};

const SHADERS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/shaders");
pub(super) const SNAP: f32 = 0.1;

pub(super) fn runtime(d: &wgpu::Device, rounds: Option<u32>) -> Runtime {
    with_widths(d, rounds, [64; 2])
}

// Keep comparisons with the original public single-sample matcher
// reproducible after promotion of independent boundary selection.
pub(super) fn single(d: &wgpu::Device, widths: [u32; 2]) -> Runtime {
    let shader = |name| {
        super::super::variants(
            SHADERS,
            name,
            &["bench_no_ring", "bench_narrow_snap", "bench_single"],
        )
    };
    benchmark::seam_experiment(
        d,
        &shader("kernels::prepared_match"),
        &shader("kernels::prepared_zip"),
        None,
        None,
        widths,
    )
    .unwrap()
}

pub(super) fn with_widths(d: &wgpu::Device, rounds: Option<u32>, widths: [u32; 2]) -> Runtime {
    // device() also checks this for the ordinary control pipelines.
    assert!(mopmesh::geometry_pipeline_options(&[]).metal_strict_math);
    let features: &[&str] = if rounds.is_some() {
        &["bench_no_ring", "bench_narrow_snap", "bench_rounds"]
    } else {
        &[
            "bench_no_ring",
            "bench_narrow_snap",
            "bench_single",
            "bench_loops",
        ]
    };
    let shader = |name| super::super::variants(SHADERS, name, features);
    benchmark::seam_experiment(
        d,
        &shader("kernels::prepared_match"),
        &shader("kernels::prepared_zip"),
        rounds,
        rounds
            .is_none()
            .then(|| shader("kernels::prepared_resolve"))
            .as_deref(),
        widths,
    )
    .unwrap()
}
pub(super) fn policy() -> BooleanCleanup {
    BooleanCleanup {
        max_normal_change_degrees: 0.,
        ..Default::default()
    }
}
#[test]
#[ignore = "strict Metal"]
fn longer_intervals() {
    let mut x = Experiment::new();
    let direct = runtime(&x.lab.d, Some(0));
    let once = runtime(&x.lab.d, Some(1));
    let twice = runtime(&x.lab.d, Some(2));
    let three = runtime(&x.lab.d, Some(3));
    for extra in [2, 3, 7] {
        let s = adaptive::chains(make(8, 5, false), extra);
        let exact = x.run(&s, Op::Difference, 4200, Mode::Exact, true);
        assert!(exact.valid(), "{:?}", exact.split);
        for (round, device) in [&direct, &once, &twice, &three].into_iter().enumerate() {
            x.lab.runtime = device.clone();
            let out = x.run(
                &s,
                Op::Difference,
                4200,
                Mode::Early(SNAP, policy(), None),
                true,
            );
            let r = out.seam.unwrap();
            assert!(out.valid(), "{r:?} {:?}", out.labels);
            if round > 0 && extra >= (1 << round) {
                assert_eq!(r.status, SeamStatus::Incomplete, "{round} {extra} {r:?}");
                exact.same(&out);
            } else {
                assert_eq!(r.status, SeamStatus::Matched, "{round} {extra} {r:?}");
                assert_eq!(r.inserted, 8 * extra as u32);
                assert!(r.max_move <= SNAP);
                assert_eq!(
                    audit::boundary(&out.output[0], 1.).0,
                    (32 + r.inserted) as usize
                );
                assert_eq!(out.volumes[0], 11.537109375);
                early::correspondence(&out, &s);
            }
        }
    }
}

pub(super) struct Loops {
    filter: app::Kernel,
    merge: app::Kernel,
    commit: app::Kernel,
}
pub(super) fn loop_kernel(d: &wgpu::Device, name: &str, flags: &[&str]) -> app::Kernel {
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(name),
        source: wgpu::ShaderSource::Wgsl(super::super::variants(ROOT, name, flags).into()),
    });
    app::Kernel::new(
        d,
        &module,
        name,
        Some(if name == "seam_filter" {
            WorkgroupConfig::linear(64).with_scratch_words(64)
        } else {
            WorkgroupConfig::linear(64)
        }),
    )
}

impl Loops {
    pub(super) fn new(d: &wgpu::Device) -> Self {
        let kernel = |name| loop_kernel(d, name, &[]);
        Self {
            filter: kernel("seam_filter"),
            merge: kernel("seam_merge"),
            commit: kernel("seam_commit"),
        }
    }
    pub(super) fn encode<'a>(
        &self,
        e: &mut wgpu::CommandEncoder,
        [header, pairs, plan, faces, links]: [&wgpu::Buffer; 5],
        cuts: &Intersections,
        split: &'a Refinement,
    ) -> &'a wgpu::Buffer {
        // The original and residual allocations share a job table.
        // Candidate and face strides can differ, including for padded jobs.
        let count = u32::try_from(header.size() / 64).unwrap();
        assert!(count > 0);
        assert_eq!(header.size(), 64 * u64::from(count));
        for reports in [plan, cuts.reports(), split.reports()] {
            assert_eq!(header.size(), reports.size());
        }
        assert_eq!(cuts.faces().size(), pairs.size());
        assert_eq!(split.faces().size(), faces.size());
        assert_eq!(split.links().size(), links.size());
        cuts.benchmark_residual(e, |e, r, out| {
            self.filter
                .bind(&[
                    (0, header),
                    (1, pairs),
                    (2, plan),
                    (3, faces),
                    (4, r),
                    (5, out),
                ])
                .dispatch(&mut benchmark::pass(e, "seam_filter"), count);
        });
        let prior = split.benchmark_split(e);
        self.merge
            .bind(&[(0, plan), (1, faces), (2, prior), (3, split.faces())])
            .dispatch(&mut benchmark::pass(e, "seam_merge"), count);
        // The default scans current rows. Any alternate index must also
        // cover moved faces. Original contact stamps are invalid here.
        split.benchmark_verify(e);
        self.commit
            .bind(&[
                (0, header),
                (1, plan),
                (2, faces),
                (3, links),
                (4, split.reports()),
                (5, split.faces()),
                (6, split.links()),
            ])
            .dispatch(&mut benchmark::pass(e, "seam_commit"), count);
        prior
    }
}
pub(super) fn two_loops(n: i32) -> [Shape; 2] {
    let [a, b] = make(n, 3, false);
    super::cleanup::shifted([a, b.block([1.125, -0.25, -0.25], [1.5, 0.25, 0.25], false)])
}
#[test]
#[ignore = "strict Metal"]
fn independent_loops() {
    let mut x = Experiment::new();
    let passes = Loops::new(&x.lab.d);
    x.lab.runtime = runtime(&x.lab.d, None);
    for n in [4, 8, 16] {
        let s = two_loops(n);
        let exact = x.run(&s, Op::Difference, 7200, Mode::Exact, true);
        assert!(exact.valid(), "{n} {:?}", exact.split);
        let out = x.run(
            &s,
            Op::Difference,
            7200,
            Mode::Loops(&passes, policy()),
            true,
        );
        let m = out.seam.unwrap();
        let (r, v) = out.residual.unwrap();
        assert_eq!(m.status, SeamStatus::Matched, "{n} {m:?} {r:?} {v:?}");
        assert!(out.valid(), "{n} {:?} {:?}", out.labels, out.reports);
        assert_eq!(v.status, R::Verified);
        assert!(m.max_move <= SNAP && r.count > 0 && r.count < m.candidates);
        assert_eq!(out.labels.pieces, v.pieces.iter().sum::<u32>());
        assert!(out.labels.pieces < exact.labels.pieces);
        assert!((out.volumes[0] - exact.volumes[0]).abs() < 1e-8);
    }
}

// Bend the middle donor slightly in the plane of the cap. This
// separates a one-shot projection from re-matching the two new brackets.
fn bent() -> [Shape; 2] {
    let original = make(8, 5, false);
    let start = original[0].xyz.len();
    let mut s = adaptive::chains(original, 3);
    for triplet in s[0].xyz[start..].as_chunks_mut::<3>().0 {
        let p = &mut triplet[1];
        let k = usize::from(p[1].abs() > p[0].abs());
        p[k] += p[k].signum() / 256.;
    }
    super::cleanup::shifted(s)
}

// Map each square ring to a polygonal circle. Quantize the direction
// before scaling so corresponding cap and wall rays stay identical.
pub(super) fn curved() -> [Shape; 2] {
    let mut s = make(8, 5, false);
    for shape in &mut s {
        for p in &mut shape.xyz {
            let radius = p[0].abs().max(p[1].abs());
            if radius == 0. {
                continue;
            }
            let length = p[0].hypot(p[1]);
            for v in &mut p[..2] {
                *v = (*v / length * 256.).round() * radius / 256.;
            }
        }
    }
    super::cleanup::shifted(s)
}

#[test]
#[ignore = "strict Metal, set MOPMESH_ROUNDS to timed repetitions"]
fn profile() {
    use super::super::Timer;
    let Ok(repeats) = std::env::var("MOPMESH_ROUNDS") else {
        return;
    };
    let repeats = repeats.parse::<usize>().unwrap();
    let reverse = std::env::var_os("MOPMESH_REVERSE").is_some();
    let mut x = Experiment::new();
    let d = &x.lab.d;
    let passes = Loops::new(d);
    let timer = Timer::new(d);
    // Match the historical 64-lane validation controls of all variants.
    let standard = benchmark::validation(d, [64; 2]).unwrap();
    let modes = [
        ("exact", standard),
        ("single", single(d, [64; 2])),
        ("direct", runtime(d, Some(0))),
        ("rounds", runtime(d, Some(3))),
        ("loops", runtime(d, None)),
    ];
    let cases = [
        ("regular", make(8, 5, false)),
        ("dense", make(16, 3, false)),
        ("one", adaptive::uneven(make(8, 5, false))),
        ("three", adaptive::chains(make(8, 5, false), 3)),
        ("bent", bent()),
        ("seven", adaptive::chains(make(16, 3, false), 7)),
        ("limit", adaptive::chains(make(8, 5, false), 8)),
        ("dual", two_loops(8)),
        ("dual_dense", two_loops(16)),
        ("curved", curved()),
    ];
    let detail = std::env::var_os("MOPMESH_ROUNDS_DETAIL").is_some();
    for (case, shapes) in cases {
        if detail && case != "dual_dense" {
            continue;
        }
        let [a, b] = shapes.each_ref().map(|s| s.faces.len());
        let mut reference: Vec<super::ResultMesh> = Vec::new();
        for k in 0..=repeats {
            for j in 0..modes.len() {
                let idx = if k == 0 {
                    j
                } else {
                    let i = (j + k - 1) % modes.len();
                    if reverse { modes.len() - 1 - i } else { i }
                };
                let (name, device) = &modes[idx];
                x.lab.runtime = device.clone();
                let mode = match *name {
                    "exact" => Mode::Exact,
                    "loops" => Mode::Loops(&passes, policy()),
                    _ => Mode::Early(SNAP, policy(), None),
                };
                let start = timer.start();
                let out = x.run(&shapes, Op::Difference, (a + b + 1400) as u32, mode, k == 0);
                let time = timer.stop(&x.lab, start, false);
                assert!(
                    out.valid(),
                    "{case} {name} {:?} {:?} {:?} {:?} {:?}",
                    out.split,
                    out.seam,
                    out.residual,
                    out.labels,
                    out.reports
                );
                if detail {
                    let [inspect, contacts, solid, other] = time.output_stages;
                    assert!((inspect + contacts + solid + other - time.check).abs() < 1e-6);
                    eprintln!(
                        "CHECK,{case},{k},{name},{inspect:.5},{contacts:.5},{solid:.5},{other:.5},{:.5},{:.5},{:.5}",
                        time.check, time.verify, time.wall
                    );
                }
                let volume = out.volumes[0];
                let faces = out.output[0].faces.len();
                let mut status = String::from("Exact");
                let mut movement = 0.;
                let mut counters = [0; 6];
                // The mixed verifier also supplies the resolved report's
                // check count. Count that work once, even on a refusal.
                let (residual, cut_status, mixed_checks, mixed_status) =
                    out.residual
                        .map_or((0, String::from("Off"), 0, R::NoPair), |(cuts, v)| {
                            let count = if cuts.status == mopmesh::workgroup::PairStatus::Resource {
                                0
                            } else {
                                cuts.count
                            };
                            (count, format!("{:?}", cuts.status), v.checks, v.status)
                        });
                if let Some(m) = out.seam {
                    status = format!("{:?}", m.status);
                    movement = m.max_move;
                    counters = [
                        m.candidates,
                        m.contacts,
                        m.paired,
                        m.inserted,
                        m.changed_faces,
                        if mixed_status == R::Verified {
                            0
                        } else {
                            m.contact_checks
                        },
                    ];
                    let exact = &reference[0];
                    if m.status == SeamStatus::Matched {
                        assert!(movement <= SNAP);
                        assert!(
                            (volume - exact.volumes[0]).abs() < 1e-6,
                            "{case} {name} {volume} {:?}",
                            exact.volumes
                        );
                        if mixed_status == R::Verified {
                            let (_, verified) = out.residual.unwrap();
                            assert_eq!(m.contact_checks, mixed_checks);
                            status = String::from("Mixed");
                            assert!(residual < m.candidates);
                            assert_eq!(out.labels.pieces, verified.pieces.iter().sum::<u32>());
                        } else if k == 0 {
                            early::correspondence(&out, &shapes);
                        }
                    } else {
                        assert_eq!(out.split, exact.split);
                        assert_eq!(out.labels, exact.labels);
                        assert_eq!(out.reports, exact.reports);
                        assert!(
                            out.output[0].faces == exact.output[0].faces
                                && out.output[0].xyz == exact.output[0].xyz
                        );
                    }
                }
                let [pairs, contacts, matched, inserted, changed, checks] = counters;
                let pieces = out.labels.pieces;
                let exact_checks = out.split.checks;
                let times = [
                    time.wall,
                    time.prepare,
                    time.search,
                    time.seam,
                    time.zip,
                    time.cuts,
                    time.split,
                    time.verify,
                    time.resolve,
                    time.classify,
                    time.select,
                    time.index,
                    time.build,
                    time.check,
                ]
                .map(|v| format!("{v:.5}"))
                .join(",");
                eprintln!(
                    "ROUNDS,{case},{k},{name},{status},{a},{b},{pairs},{contacts},{matched},{inserted},{changed},{checks},{residual},{cut_status},{mixed_status:?},{mixed_checks},{exact_checks},{pieces},{faces},{movement},{volume},{times}"
                );
                if k == 0 {
                    if case == "bent" && *name == "rounds" {
                        assert_ne!(
                            reference[2].output[0].xyz, out.output[0].xyz,
                            "new brackets must change the projected samples"
                        );
                    }
                    reference.push(out);
                } else {
                    let prior = &reference[idx];
                    assert_eq!(prior.seam, out.seam);
                    assert_eq!(prior.residual, out.residual);
                    assert_eq!(prior.split, out.split);
                    assert_eq!(prior.labels, out.labels);
                    assert_eq!(prior.reports, out.reports);
                    assert!(
                        prior.output[0].faces == out.output[0].faces
                            && prior.output[0].xyz == out.output[0].xyz
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "strict Metal"]
fn mixed_collision_retries_originals() {
    let mut x = Experiment::new();
    let passes = Loops::new(&x.lab.d);
    let timer = super::super::Timer::new(&x.lab.d);
    let repeats: usize = std::env::var("MOPMESH_RETRY").map_or(0, |v| v.parse().unwrap());
    let mut schedules = ["directed", "bvh", "default", "bvh_once"]
        .map(|mode| (mode, super::super::schedule(runtime(&x.lab.d, None), mode)));
    let [a, b] = early::cavity();
    let shapes = [a, b.block([9.125, 7.75, 7.75], [9.5, 8.25, 8.25], false)];
    x.lab.runtime = schedules[0].1.clone();
    let mut exact = x.run(&shapes, Op::Difference, 4200, Mode::Exact, true);
    let policy = BooleanCleanup {
        max_normal_change_degrees: 10.,
        ..policy()
    };
    let mut witness = None;
    let mut directed_checks = None;
    for round in 0..=repeats {
        if round == 1 {
            exact.auxiliary.clear();
        }
        for (mode, schedule) in &schedules {
            x.lab.runtime = schedule.clone();
            let start = timer.start();
            let out = x.run(
                &shapes,
                Op::Difference,
                4200,
                Mode::Loops(&passes, policy),
                round == 0,
            );
            let t = timer.stop(&x.lab, start, false);
            let (cuts, split) = out.residual.unwrap();
            let m = out.seam.unwrap();
            assert!(
                cuts.count > 0 && cuts.count < m.candidates,
                "{cuts:?} {m:?}"
            );
            assert_eq!(split.status, R::Failed, "{m:?} {split:?}");
            // The embedded runtime must be the one-sided variant.
            // On this collision, non-owners continue past the bad pair.
            let directed = *directed_checks.get_or_insert(split.checks);
            if matches!(*mode, "directed" | "bvh") {
                assert_eq!(split.checks, directed);
            } else {
                assert!(split.checks > directed);
            }
            let fault = (cuts, split.failure, split.second, m);
            assert_eq!(*witness.get_or_insert(fault), fault);
            assert_eq!(m.status, SeamStatus::Incomplete);
            assert_eq!(out.split.status, R::Verified);
            exact.same(&out);
            eprintln!(
                "RETRY,{round},{mode},{},{},{:.5},{:.5}",
                split.checks, out.split.checks, t.verify, t.wall
            );
        }
        if round > 0 {
            schedules.rotate_left(1);
        } else if std::env::var_os("MOPMESH_REVERSE").is_some() {
            schedules.reverse();
        }
    }
}

#[test]
#[ignore = "strict Metal"]
fn reversed_and_guarded() {
    let mut x = Experiment::new();
    x.lab.runtime = runtime(&x.lab.d, Some(0));
    let [a, b] = adaptive::chains(make(4, 3, false), 3);
    let mut shapes = [b, a];
    for mesh in &mut shapes {
        mesh.faces.reverse();
        for f in &mut mesh.faces {
            f.rotate_left(1);
        }
    }
    let exact = x.run(&shapes, Op::ReverseDifference, 1800, Mode::Exact, true);
    let rows = (0..shapes.iter().map(|s| s.faces.len()).sum::<usize>())
        .map(|i| super::BooleanAttributes {
            group: i as u32,
            ..Default::default()
        })
        .collect::<Vec<_>>();
    let guarded = x.run(
        &shapes,
        Op::ReverseDifference,
        1800,
        Mode::Early(SNAP, policy(), Some(&rows)),
        true,
    );
    assert_eq!(guarded.seam.unwrap().status, SeamStatus::Protected);
    exact.same(&guarded);
    for op in [
        Op::ReverseDifference,
        Op::Difference,
        Op::Union,
        Op::Intersection,
        Op::Xor,
    ] {
        let out = x.run(&shapes, op, 1800, Mode::Early(SNAP, policy(), None), true);
        let m = out.seam.unwrap();
        assert_eq!(m.status, SeamStatus::Matched, "{m:?}");
        assert_eq!(m.inserted, 12, "{m:?}");
        assert!(out.valid());
        early::correspondence(&out, &shapes);
    }
    // The cap has two rings equally distant from the crossing. Reversing
    // source IDs selects the outer ring, which needs no new samples.
    for mesh in &mut shapes {
        mesh.xyz.reverse();
        for f in &mut mesh.faces {
            *f = f.map(|v| mesh.xyz.len() as u32 - 1 - v);
        }
    }
    let out = x.run(
        &shapes,
        Op::ReverseDifference,
        1800,
        Mode::Early(SNAP, policy(), None),
        true,
    );
    let m = out.seam.unwrap();
    assert_eq!(m.status, SeamStatus::Matched, "{m:?}");
    assert_eq!(m.inserted, 0, "{m:?}");
    assert!(out.valid());
    assert_eq!(out.volumes, exact.volumes);
    early::correspondence(&out, &shapes);
}

// Same mixed Boolean, same candidate, predicate and output kernels.
// Change only the number of lanes in each of two validation stages.
#[test]
#[ignore = "strict Metal, set MOPMESH_WIDTHS to timed repetitions"]
fn validation_widths() {
    use super::super::Timer;
    let Ok(repeats) = std::env::var("MOPMESH_WIDTHS") else {
        return;
    };
    let repeats = repeats.parse::<usize>().unwrap();
    let reverse = std::env::var_os("MOPMESH_REVERSE").is_some();
    let mut x = Experiment::new();
    let d = &x.lab.d;
    let passes = Loops::new(d);
    let timer = Timer::new(d);
    let modes = [[64, 64], [256, 64], [64, 256], [256, 256]]
        .map(|widths| (widths, with_widths(d, None, widths)));
    let s = two_loops(16);
    let cap = s.iter().map(|mesh| mesh.faces.len() as u32).sum::<u32>() + 1400;
    let mut reference: Option<super::ResultMesh> = None;
    for k in 0..=repeats {
        for j in 0..modes.len() {
            let i = if k == 0 { j } else { (j + k - 1) % modes.len() };
            let idx = if k != 0 && reverse {
                modes.len() - 1 - i
            } else {
                i
            };
            let ([contacts, solid], device) = &modes[idx];
            x.lab.runtime = device.clone();
            let start = timer.start();
            let out = x.run(
                &s,
                Op::Difference,
                cap,
                Mode::Loops(&passes, policy()),
                k == 0,
            );
            let t = timer.stop(&x.lab, start, false);
            let [inspect, contact_ms, solid_ms, other] = t.output_stages;
            assert!(out.valid());
            assert_eq!(out.seam.unwrap().status, SeamStatus::Matched);
            let (_, mixed) = out.residual.unwrap();
            assert_eq!(mixed.status, R::Verified);
            assert_eq!(out.volumes[0], 11.490234375);
            assert!(contact_ms > 0. && solid_ms > 0.);
            assert!((inspect + contact_ms + solid_ms + other - t.check).abs() < 1e-6);
            eprintln!(
                "WIDTH,{k},{contacts},{solid},{},{},{},{inspect:.5},{contact_ms:.5},{solid_ms:.5},{other:.5},{:.5},{:.5},{:.5},{:.5}",
                mixed.checks,
                out.labels.pieces,
                out.output[0].faces.len(),
                t.check,
                t.verify,
                t.prepare,
                t.wall
            );
            if let Some(prior) = &mut reference {
                if k != 0 {
                    prior.auxiliary.clear();
                }
                prior.same(&out);
                assert_eq!(prior.seam, out.seam);
                assert_eq!(prior.residual, out.residual);
            } else {
                reference = Some(out);
            }
        }
    }
}
