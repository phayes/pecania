//! Mixed placements, one workgroup per job and stage. Warm every
//! candidate on identical buffers, then read reports only inside timing.
use super::super::differences::{corpus_cases, for_batches};
use super::{Lab, Op, S, Shape, Timer, app, decode, device, prepare, runtime, sat, timed};
use mopmesh::workgroup::{BooleanReport, gpu::Runtime};

#[test]
#[ignore = "strict Metal, mixed real placements and 32 small box pairs"]
fn mixed_effort() {
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let (d, q) = device();
    let timer = Timer::new(&d);
    let mut lab = Lab {
        runtime: Runtime::new(&d),
        d,
        q,
    };
    let cases = corpus_cases();
    let modes = std::env::var("MOPMESH_EFFORT")
        .unwrap_or_else(|_| "strict,reuse,thin,lean,fast,wide_thin".into());
    let runs = modes
        .split(',')
        .map(|s| (s, runtime(&lab, s)))
        .collect::<Vec<_>>();
    let repeats: usize = std::env::var("MOPMESH_REPEATS").map_or(3, |x| x.parse().unwrap());
    println!(
        "MIX,batch,jobs,mode,endpoint,round,returned,checked,embedded,agreement,wall,split,verify,classify,build,check"
    );
    for_batches(&cases, |batch, chunk, boxes, shapes, jobs| {
        let count = jobs.len();
        let mut entries = Vec::new();
        let mut strict = None;
        for (mode, (rt, policy)) in &runs {
            lab.runtime = rt.clone();
            let mut src = prepare(&lab, &shapes, &jobs);
            src.candidates = chunk.iter().map(|x| x.2).max().unwrap();
            let cap = if boxes { 96 } else { src.slots + 4096 };
            let mut e = lab.d.create_command_encoder(&Default::default());
            let c = lab.classify_with(&src, *policy, &mut e);
            let candidate = c
                .pair
                .construct(Op::Difference, cap)
                .unwrap()
                .encode(&mut e);
            let pending = candidate.reports().clone();
            let output = candidate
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
                    &pending,
                    output.reports(),
                    output.positions().values(),
                    output.triangles(),
                ],
            );
            let (pending, rest) = raw.split_at(16 * count);
            let (solid, rest) = rest.split_at(16 * count);
            let (pos, tri) = rest.split_at(count * cap as usize * 12);
            let reports = |w: &[u32]| {
                w.as_chunks::<16>()
                    .0
                    .iter()
                    .map(|x| decode(x, *policy))
                    .collect::<Vec<BooleanReport>>()
            };
            let pending = reports(pending);
            let solid = reports(solid);
            let mut stats = [0usize; 4];
            for (i, (_, ab, _)) in chunk.iter().enumerate() {
                let p = pending[i];
                let r = solid[i];
                assert_eq!(p.job, jobs[i]);
                if matches!(*mode, "links" | "fast" | "lean" | "wide_fast" | "wide_lean") {
                    assert_ne!(r.status, S::Valid);
                    assert_eq!(r.epoch, 0);
                }
                if p.status != S::Indexed {
                    assert_ne!(r.status, S::Valid);
                    continue;
                }
                assert!(BooleanReport::mesh_ready(&[p]));
                let slot = cap as usize * i;
                let xyz = pos[slot * 12..].as_chunks::<4>().0[..p.vertices as usize]
                    .iter()
                    .map(|v| v.map(f32::from_bits))
                    .collect();
                let faces = tri[slot * 3..].as_chunks::<3>().0[..p.faces as usize].to_vec();
                let a = sat::audit::audit(&ab[0], &ab[1], &Shape { xyz, faces }, Op::Difference)
                    .unwrap();
                if r.status == S::Valid {
                    assert!(a.agrees_at_far_samples());
                }
                stats[0] += 1;
                stats[1] += usize::from(r.status == S::Valid);
                stats[2] += usize::from(a.embedded());
                stats[3] += usize::from(a.agrees_at_far_samples());
            }
            if matches!(*mode, "strict" | "reuse") {
                let mut snapshot = app::finish(
                    &lab.d,
                    &lab.q,
                    lab.d.create_command_encoder(&Default::default()),
                    &[c.split.reports(), c.pair.reports()],
                );
                for (i, p) in pending.iter().enumerate() {
                    if p.status != S::Indexed {
                        continue;
                    }
                    let base = cap as usize * i;
                    snapshot.extend_from_slice(&pos[base * 12..][..4 * p.vertices as usize]);
                    snapshot.extend_from_slice(&tri[base * 3..][..3 * p.faces as usize]);
                }
                if *mode == "strict" {
                    strict = Some((pending.clone(), solid.clone(), snapshot));
                } else {
                    let (p, r, data) = strict.as_ref().expect("strict must precede reuse");
                    assert_eq!(&pending, p);
                    assert_eq!(&solid, r);
                    assert!(data == &snapshot, "changed geometry in mixed batch {batch}");
                }
            }
            entries.push((src, pending, solid, stats));
        }
        let schedule = runs
            .iter()
            .enumerate()
            .flat_map(|(i, (mode, _))| {
                [(i, false), (i, true)]
                    .into_iter()
                    .filter(move |&(_, check)| {
                        !check
                            || !matches!(
                                *mode,
                                "links" | "fast" | "lean" | "wide_fast" | "wide_lean"
                            )
                    })
            })
            .collect::<Vec<_>>();
        for round in 0..repeats {
            for j in 0..schedule.len() {
                let order = if round % 2 == 0 {
                    j
                } else {
                    schedule.len() - 1 - j
                };
                let (i, checked) = schedule[(batch + round / 2 + order) % schedule.len()];
                let (mode, (_, policy)) = &runs[i];
                let (src, pending, valid, [n, v, embedded, agreement]) = &entries[i];
                let s = timed(
                    &lab,
                    &timer,
                    src,
                    *policy,
                    checked,
                    if checked { valid } else { pending },
                );
                let endpoint = if checked { "checked" } else { "preview" };
                println!(
                    "MIX,{batch},{count},{mode},{endpoint},{round},{n},{v},{embedded},{agreement},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",
                    s.wall, s.split, s.verify, s.classify, s.build, s.check
                );
            }
        }
    });
    println!("MIX_END,{},{}", cases.len(), repeats);
}

// End-to-end combinations on the public API only, including a fresh
// strict reference. Preview and checked endpoints each start from cuts.
#[test]
#[ignore = "strict Metal, final policy comparison"]
fn shipped() {
    use mopmesh::workgroup::{SplitPolicy, gpu::BooleanCleanup};
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let (d, q) = device();
    let timer = Timer::new(&d);
    let plain = Lab {
        runtime: Runtime::new(&d),
        d: d.clone(),
        q: q.clone(),
    };
    let reuse = Lab {
        runtime: Runtime::with_contact_reuse(&d),
        d: d.clone(),
        q: q.clone(),
    };
    let cases = corpus_cases();
    let modes = [
        ("strict", SplitPolicy::Compact),
        ("compact", SplitPolicy::Compact),
        ("wide", SplitPolicy::Wide),
        ("trim", SplitPolicy::Wide),
    ];
    let repeats = 3;
    println!(
        "SHIP,batch,jobs,mode,endpoint,round,returned,checked,embedded,agreement,wall,split,verify,classify,build,check,cleanup"
    );
    for_batches(&cases, |batch, chunk, boxes, shapes, jobs| {
        let prepared = [&plain, &reuse].map(|lab| prepare(lab, &shapes, &jobs));
        let n = jobs.len();
        let ids = app::storage(
            &d,
            "jobs",
            &jobs.iter().map(|j| j.words()).collect::<Vec<_>>(),
        );
        let cap = if boxes { 96 } else { prepared[0].slots + 4096 };
        let k = chunk.iter().map(|x| x.2).max().unwrap();
        let mut reference = Vec::new();
        for round in 0..=repeats {
            let tasks = modes.len() * if round == 0 { 1 } else { 2 };
            for i in 0..tasks {
                let j = if round == 0 {
                    i
                } else {
                    (batch + round / 2 + if round % 2 == 1 { i } else { tasks - i - 1 }) % tasks
                };
                let mode = j % modes.len();
                let (name, policy) = modes[mode];
                let checked = round == 0 || j >= modes.len();
                let limit = if name == "trim" { 1. / 256. } else { 0. };
                let src = &prepared[usize::from(mode != 0)];
                let start = (round != 0).then(|| timer.start());
                let mut e = d.create_command_encoder(&Default::default());
                let cuts = src.solid.intersections(&ids, n as u32, k).unwrap();
                let split = if mode == 0 {
                    cuts.corefine(src.slots)
                } else {
                    cuts.corefine_for_selection(src.slots, policy.layout())
                }
                .unwrap();
                let pair = split.classify().unwrap();
                cuts.encode(&mut e);
                split.encode(&mut e);
                pair.encode(&mut e);
                let preview = if limit > 0. {
                    pair.construct_with_cleanup(
                        Op::Difference,
                        cap,
                        BooleanCleanup {
                            short_edge: limit,
                            ..Default::default()
                        },
                        None,
                    )
                } else {
                    pair.construct(Op::Difference, cap)
                }
                .unwrap()
                .encode(&mut e);
                let index = preview.reports().clone();
                let result = checked.then(|| {
                    preview
                        .prepare_geometry()
                        .unwrap()
                        .validate_solid()
                        .unwrap()
                        .encode(&mut e)
                });
                if let Some(t) = start {
                    let raw = app::finish(
                        &d,
                        &q,
                        e,
                        &[result.as_ref().map_or(&index, |r| r.reports())],
                    );
                    let s = timer.stop(&plain, t, false);
                    let (expected, stats): &(Vec<u32>, [usize; 4]) = &reference[mode];
                    let first = if checked { n * 16 } else { 0 };
                    assert_eq!(raw, &expected[first..first + n * 16]);
                    let ep = if checked { "checked" } else { "preview" };
                    let [indexed, valid, embedded, agrees] = *stats;
                    println!(
                        "SHIP,{batch},{n},{name},{ep},{},{indexed},{valid},{embedded},{agrees},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",
                        round - 1,
                        s.wall,
                        s.split,
                        s.verify,
                        s.classify,
                        s.build,
                        s.check,
                        s.cleanup + s.repack
                    );
                    continue;
                }
                let out = result.unwrap();
                let raw = app::finish(
                    &d,
                    &q,
                    e,
                    &[
                        &index,
                        out.reports(),
                        out.positions().values(),
                        out.triangles(),
                    ],
                );
                let (reports, rows) = raw.split_at(n * 32);
                let (points, tri) = rows.split_at(n * cap as usize * 12);
                let mut stats = [0; 4];
                for (i, (_, ab, _)) in chunk.iter().enumerate() {
                    let p = decode(&reports[16 * i..], policy);
                    let v = decode(&reports[16 * (i + n)..], policy);
                    assert_eq!(p.job, jobs[i]);
                    assert_eq!(v.job, jobs[i]);
                    if p.status != S::Indexed {
                        assert_ne!(v.status, S::Valid);
                        continue;
                    }
                    assert!(BooleanReport::mesh_ready(&[p]));
                    let start = i * cap as usize;
                    let shape = Shape {
                        xyz: points[start * 12..].as_chunks::<4>().0[..p.vertices as usize]
                            .iter()
                            .map(|p| p.map(f32::from_bits))
                            .collect(),
                        faces: tri[start * 3..].as_chunks::<3>().0[..p.faces as usize].to_vec(),
                    };
                    let a = sat::audit::audit_with_tolerance(
                        &ab[0],
                        &ab[1],
                        &shape,
                        Op::Difference,
                        f64::from(limit),
                    )
                    .unwrap();
                    stats[0] += 1;
                    stats[1] += usize::from(v.status == S::Valid);
                    stats[2] += usize::from(a.embedded());
                    stats[3] += usize::from(a.agrees_at_far_samples());
                    if v.status == S::Valid {
                        assert!(a.embedded());
                    }
                }
                reference.push((reports.to_vec(), stats));
            }
        }
    });
    println!("SHIP_END,{},{}", cases.len(), repeats);
}
