//! Compare boundary construction before fitting. Exact fallback stays enabled.
use super::super::super::super::Timer;
use super::{Attempt, Op, PairJob, S, SeamStatus, Shape, app, placements, prepare, sat, whole};
use mopmesh::workgroup::gpu::{Runtime, SeamReport};

fn modes(lab: &super::Lab) -> Vec<(&'static str, Runtime)> {
    let mut runs = Vec::new();
    for name in [
        "direct",
        "zipper",
        "band_direct",
        "band_zipper",
        "grow_direct",
        "grow_zipper",
        "reach",
    ] {
        let mut flags = vec!["bench_ring_probe"];
        if name.ends_with("zipper") {
            flags.extend(["bench_no_ring", "bench_boundary"]);
        }
        if name == "reach" {
            flags.extend(["bench_band", "bench_reach"]);
        }
        if name.contains('_') {
            flags.push("bench_band");
        }
        if name.starts_with("band_") {
            flags.push("bench_static_band");
        }
        runs.push((name, whole::variant(&lab.d, &flags, None)));
    }
    runs
}

fn trial(
    lab: &mut super::Lab,
    timer: &Timer,
    runs: &[(&str, Runtime)],
    shapes: &[Shape],
    tag: &str,
    repeats: usize,
) {
    let (boxes, contacts, strips) = sat::contacts(&shapes[0], &shapes[1]);
    if contacts == 0 {
        return;
    }
    let jobs = [PairJob::new(0, 1, 1, 1)];
    let mut reference = None;
    let mut control = None;
    let mut attempts = Vec::new();
    for &(mode, ref runtime) in runs {
        lab.runtime = runtime.clone();
        let mut src = prepare(lab, shapes, &jobs);
        src.candidates = boxes;
        let cap = src.slots + 1400;
        let direct = reference
            .get_or_insert_with(|| lab.run(&src, Op::Difference, cap, false).pop().unwrap());
        assert_eq!(direct.pairs.status, super::PairStatus::Intersections);
        let attempt = Attempt::new(lab, &src, &jobs, whole::policy(), None);
        if mode == "reach" {
            let mut e = lab.d.create_command_encoder(&Default::default());
            attempt.plan.benchmark_try_seam(&mut e);
            let raw = app::finish(
                &lab.d,
                &lab.q,
                e,
                &[attempt.plan.benchmark_proposal(), attempt.plan.reports()],
            );
            assert_eq!(raw[0], 3);
            assert_eq!((raw[1], raw[6]), (boxes, contacts));
            assert_eq!(
                SeamReport::from_bytes(bytemuck::cast_slice(&raw[16..]))
                    .unwrap()
                    .status,
                SeamStatus::Incomplete
            );
            println!(
                "REACH,{tag},{},{},{},{},{}",
                f32::from_bits(raw[12]) as i32 - 1,
                raw[11] & 65535,
                raw[11] >> 16,
                raw[15] & 65535,
                raw[15] >> 16
            );
            continue;
        }
        let row = attempt.run(lab, &src, &jobs, Op::Difference).pop().unwrap();
        row.audit();
        let s = &row.seam;
        assert_eq!(s.contacts, contacts);
        assert_eq!(s.candidates, boxes);
        let e = lab.d.create_command_encoder(&Default::default());
        let raw = app::finish(&lab.d, &lab.q, e, &[attempt.plan.benchmark_proposal()]);
        let gate = if raw[0] == 0 {
            "proposed"
        } else {
            [
                "input",
                "contact",
                "ring",
                "pairs",
                "projection",
                "chain",
                "interval",
                "allocation",
                "staging",
                "boundary",
                "zipper",
                "size",
            ][raw[15] as usize]
        };
        if tag.starts_with("control,") {
            assert_eq!(s.status, SeamStatus::Matched, "{mode}");
            assert_eq!(s.paired, 16);
            let v = super::super::volume(&row.mesh());
            assert!((v - *control.get_or_insert(v)).abs() < 1e-6);
        }
        if s.status != SeamStatus::Matched {
            assert_eq!(direct.boolean, row.output);
            assert_eq!(direct.split, row.fallback);
            assert_eq!(direct.labels, row.labels);
            assert_eq!(direct.shape.faces, row.faces);
            assert!(
                direct
                    .shape
                    .xyz
                    .iter()
                    .map(|p| p.map(f32::to_bits))
                    .eq(row.positions.iter().copied())
            );
        } else {
            assert_eq!(row.output.status, S::Valid);
            assert!(s.max_move <= super::super::rounds::SNAP);
        }
        println!(
            "RING,{tag},{mode},{boxes},{contacts},{strips},{gate},{},{},{:?},{:?},{}",
            raw[11], s.paired, s.status, row.output.status, row.output.faces
        );
        attempts.push((mode, attempt, row.seam));
    }
    for round in 0..repeats {
        for j in 0..attempts.len() {
            let (mode, attempt, verdict) = &attempts[(j + round) % attempts.len()];
            let t = timer.start();
            let mut e = lab.d.create_command_encoder(&Default::default());
            attempt.plan.benchmark_try_seam(&mut e);
            let raw = app::finish(&lab.d, &lab.q, e, &[attempt.plan.reports()]);
            let time = timer.stop(lab, t, true);
            assert_eq!(
                *verdict,
                SeamReport::from_bytes(bytemuck::cast_slice(&raw)).unwrap()
            );
            println!(
                "RING_MS,{tag},{mode},{round},{:.6},{:.6}",
                time.seam, time.zip
            );
        }
    }
}

#[test]
#[ignore = "opt-in real meshes and strict Metal"]
fn compare_rings() {
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let mut lab = super::super::super::Experiment::new().lab;
    let timer = Timer::new(&lab.d);
    let runs = modes(&lab);
    println!("RING_SNAP,{}", super::super::rounds::SNAP);
    let repeats = std::env::var("MOPMESH_RINGS").map_or(0, |s| s.parse().unwrap());
    println!(
        "RING,a,b,extent,axis,mode,boxes,contacts,strips,gate,diagnostic,paired,seam,output,faces"
    );
    println!("RING_MS,a,b,extent,axis,mode,round,match,zip");
    trial(
        &mut lab,
        &timer,
        &runs,
        &super::super::make(4, 3, false),
        "control,regular,3,x",
        repeats,
    );
    placements(|shapes, tags| {
        if tags.len() != 3 || !tags[0].contains(",3,") {
            return;
        }
        for (tag, b) in tags.iter().zip(&shapes[1..]) {
            if tag
                .split(',')
                .take(2)
                .any(|n| matches!(n, "oloid" | "gear"))
            {
                continue;
            }
            trial(
                &mut lab,
                &timer,
                &runs,
                &[shapes[0].clone(), b.clone()],
                tag,
                repeats,
            );
        }
    });
}
