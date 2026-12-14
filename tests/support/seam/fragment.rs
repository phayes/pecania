//! Replay a successful split without staging another Boolean. The probes
//! own private scratch. They cannot feed classification or seam acceptance.
use super::super::{Case, Timer};
use super::{
    Lab, PairJob, R, ROOT, RefinementReport, Runtime, SeamReport, SeamStatus, Shape,
    WorkgroupConfig, app, device, rounds, wgpu,
};
use mopmesh::workgroup::gpu::{PreparedSolid, Refinement};
const LANES: usize = 256;
#[path = "fragment/check.rs"]
mod check;

struct Replay {
    solid: PreparedSolid,
    split: Refinement,
    prior: wgpu::Buffer,
    report: RefinementReport,
    links: Vec<u32>,
}

fn capture(lab: &Lab, shapes: &[Shape], candidates: u32, mixed: bool) -> Replay {
    let d = &lab.d;
    let src = lab.operands(shapes, &[(0, 1)], candidates);
    let mut e = d.create_command_encoder(&Default::default());
    src.positions.mark_written(&mut e);
    src.solid.encode_capture(&mut e);
    src.solid.encode_validation(&mut e);
    let jobs = app::storage(d, "job", &PairJob::new(0, 1, 1, 1).words());
    let cuts = || src.solid.intersections(&jobs, 1, candidates).unwrap();
    let cutter = cuts();
    let split = cutter.corefine(src.slots).unwrap();
    let prior = if mixed {
        let plan = cuts()
            .match_seams(src.slots, rounds::SNAP, rounds::policy(), None)
            .unwrap();
        let loops = rounds::Loops::new(d);
        let mut input = None;
        plan.benchmark_loops(&mut e, |e, b| {
            input = Some(loops.encode(e, b, &cutter, &split).clone());
        });
        let raw = app::finish(d, &lab.q, e, &[plan.reports()]);
        let seam = SeamReport::from_bytes(bytemuck::cast_slice(&raw)).unwrap();
        assert_eq!(seam.status, SeamStatus::Matched);
        e = d.create_command_encoder(&Default::default());
        input.unwrap()
    } else {
        cutter.encode(&mut e);
        let input = split.benchmark_split(&mut e).clone();
        split.benchmark_verify(&mut e);
        input
    };
    let words = app::finish(d, &lab.q, e, &[split.reports(), split.links()]);
    let report = RefinementReport::from_bytes(bytemuck::cast_slice(&words[..16])).unwrap();
    assert_eq!(report.status, R::Verified, "{report:?}");
    if mixed {
        assert_eq!(report.checks, 107164);
    }
    Replay {
        solid: src.solid,
        split,
        prior,
        report,
        links: words[16..].to_vec(),
    }
}

fn kernel(d: &wgpu::Device) -> app::Kernel {
    let code = super::super::variants(
        ROOT,
        "fragment_probe",
        &["bench_fragment_probe", "bench_directed_contact"],
    );
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fragment probe"),
        source: wgpu::ShaderSource::Wgsl(code.into()),
    });
    app::Kernel::new(
        d,
        &module,
        "fragment_probe",
        Some(WorkgroupConfig::linear(256).with_scratch_words(256)),
    )
}

pub(super) fn sample(
    lab: &Lab,
    timer: &Timer,
    pass: &app::Pass,
    outputs: &[&wgpu::Buffer],
) -> (f64, Vec<u32>) {
    let mut e = lab.d.create_command_encoder(&Default::default());
    pass.encode_timed(
        &mut e,
        1,
        Some(wgpu::ComputePassTimestampWrites {
            query_set: &timer.set,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        }),
    );
    e.resolve_query_set(&timer.set, 0..2, &timer.resolve, 0);
    let mut buffers = vec![&timer.resolve];
    buffers.extend_from_slice(outputs);
    let raw = app::finish(&lab.d, &lab.q, e, &buffers);
    let tick = |i: usize| u64::from(raw[2 * i]) | (u64::from(raw[2 * i + 1]) << 32);
    let elapsed = tick(1).checked_sub(tick(0)).unwrap();
    assert_ne!(elapsed, 0);
    let ms = elapsed as f64 * f64::from(lab.q.get_timestamp_period()) * 1e-6;
    (ms, raw[timer.resolve.size() as usize / 4..].to_vec())
}

fn replay(
    lab: &Lab,
    timer: &Timer,
    kernel: &app::Kernel,
    name: &str,
    data: &Replay,
    repeats: usize,
) {
    let d = &lab.d;
    let surface = data.solid.surface();
    let counts = app::storage(d, "lane stats", &vec![[0u32; 4]; LANES + 1]);
    let scratch = app::storage(d, "private links", &vec![0u32; data.links.len()]);
    let mut stages = [(0u32, "boxes"), (1, "links"), (2, "full")].map(|(stage, label)| {
        let settings = app::storage(d, "probe stage", &[stage]);
        let pass = kernel.bind(&[
            (0, surface.descriptors()),
            (1, &data.prior),
            (2, data.split.faces()),
            (3, &scratch),
            (5, &settings),
            (6, &counts),
        ]);
        (stage, label, pass)
    });
    let mut reference = None;
    for round in 0..=repeats {
        for (stage, label, pass) in &stages {
            let mut outputs = vec![&counts];
            if round == 0 && *stage != 0 {
                outputs.push(&scratch);
            }
            let (ms, raw) = sample(lab, timer, pass, &outputs);
            let (words, links) = raw.split_at(4 * (LANES + 1));
            assert_eq!(
                words[0],
                if *stage == 2 { 8 } else { 0 },
                "{name} {label} {:?}",
                &words[..4]
            );
            assert_eq!(words[1], data.report.checks);
            if !links.is_empty() {
                assert!(data.links == links, "{name} {label} links");
            }
            let lanes = words[4..].as_chunks::<4>().0;
            let signature = lanes
                .iter()
                .map(|[visits, checks, _, hash]| [*visits, *checks, *hash])
                .collect::<Vec<_>>();
            assert_eq!(
                reference.get_or_insert_with(|| signature.clone()),
                &signature
            );
            let totals: [u64; 3] =
                std::array::from_fn(|i| lanes.iter().map(|r| u64::from(r[i])).sum());
            let maxima: [u32; 3] =
                std::array::from_fn(|i| lanes.iter().map(|r| r[i]).max().unwrap());
            let [visits, checks, calls] = totals;
            let [mv, mc, mp] = maxima;
            let pieces = u64::from(data.report.pieces.iter().sum::<u32>());
            assert_eq!(visits, pieces * (pieces - 1));
            assert_eq!(checks, u64::from(data.report.checks));
            // Coincident twins resolve by keys alone.
            if *stage == 2 {
                assert!(calls > 0 && calls <= checks);
            } else {
                assert_eq!(calls, 0);
            }
            eprintln!(
                "PROBE,{name},{round},{label},{pieces},{visits},{checks},{calls},{mv},{mc},{mp},{ms:.5}"
            );
        }
        if round > 0 {
            stages.rotate_left(1);
        } else if std::env::var_os("MOPMESH_REVERSE").is_some() {
            stages.reverse();
        }
    }
}

#[test]
#[ignore = "strict Metal, set MOPMESH_PROBES to timed repetitions"]
fn cost() {
    let Ok(n) = std::env::var("MOPMESH_PROBES") else {
        return;
    };
    let repeats = n.parse::<usize>().unwrap();
    let (d, q) = device();
    let timer = Timer::new(&d);
    let probe = kernel(&d);
    let mut lab = Lab {
        runtime: Runtime::new(&d),
        d,
        q,
    };
    for case in [
        Case::Bore(8, false),
        Case::Bore(64, false),
        Case::Local,
        Case::Disjoint,
        Case::Pocket,
    ] {
        let f = case.fixture();
        let data = capture(&lab, &f.shapes, f.candidates, false);
        replay(&lab, &timer, &probe, &case.name(), &data, repeats);
    }
    lab.runtime = rounds::runtime(&lab.d, None);
    let data = capture(&lab, &rounds::two_loops(16), 4096, true);
    replay(&lab, &timer, &probe, "MixedLoop", &data, repeats);
}

#[test]
#[ignore = "strict Metal, set MOPMESH_MIXED to timed repetitions"]
fn mixed_schedules() {
    use super::{Experiment, Mode, Op, ResultMesh};
    let Ok(n) = std::env::var("MOPMESH_MIXED") else {
        return;
    };
    let repeats = n.parse::<usize>().unwrap();
    let modes = std::env::var("MOPMESH_MODES").unwrap_or_else(|_| "default,bvh_once".into());
    let reverse = std::env::var_os("MOPMESH_REVERSE").is_some();
    let mut x = Experiment::new();
    let timer = Timer::new(&x.lab.d);
    let passes = rounds::Loops::new(&x.lab.d);
    let schedules = modes
        .split(',')
        .map(|m| {
            // One large pair with one output. Pin the current 256-lane
            // validation schedule, independent of the verifier experiment.
            let runtime = rounds::with_widths(&x.lab.d, None, [256; 2]);
            (m, super::super::schedule(runtime, m))
        })
        .collect::<Vec<_>>();
    assert!(matches!(schedules[0].0, "default" | "directed"));
    for n in [8, 16] {
        let s = rounds::two_loops(n);
        let cap = s.iter().map(|m| m.faces.len() as u32).sum::<u32>() + 1400;
        let mut reference: Option<ResultMesh> = None;
        let mut order = (0..schedules.len()).collect::<Vec<_>>();
        for k in 0..=repeats {
            for &i in &order {
                let (mode, runtime) = &schedules[i];
                x.lab.runtime = runtime.clone();
                let start = timer.start();
                let out = x.run(
                    &s,
                    Op::Difference,
                    cap,
                    Mode::Loops(&passes, rounds::policy()),
                    k == 0,
                );
                let t = timer.stop(&x.lab, start, false);
                assert!(out.valid());
                assert_eq!(out.seam.unwrap().status, SeamStatus::Matched);
                let (_, mixed) = out.residual.unwrap();
                assert_eq!(mixed.status, R::Verified);
                assert_eq!(out.volumes[0], 11.490234375);
                eprintln!(
                    "LOOPS,{n},{k},{mode},{},{},{:.5},{:.5}",
                    out.labels.pieces, mixed.checks, t.verify, t.wall
                );
                if let Some(prior) = &mut reference {
                    if k > 0 {
                        prior.auxiliary.clear();
                    }
                    prior.same(&out);
                    assert_eq!(prior.residual, out.residual);
                    assert_eq!(prior.seam, out.seam);
                } else {
                    reference = Some(out);
                }
            }
            if k > 0 {
                order.rotate_left(1);
            } else if reverse {
                order.reverse();
            }
        }
    }
}
