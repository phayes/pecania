//! Compare full, reusable pairs when interior diagonals can differ.
use super::*;
use std::collections::BTreeMap;

fn kernels(lab: &Lab, layout: SplitLayout, fast: bool, ears: bool) -> Kernels {
    let mut flags = vec!["local_links", "fine_cut_ranges"];
    if ears {
        flags.extend(["ranked_ears", "boundary_order"]);
    }
    Kernels::with_features(lab, layout, fast, 256, &flags)
}

// Keep oriented region boundaries, including each marked edge on
// either side of a cut. Only unmarked internal edges of the same
// side may cancel. A reversed boundary is a different result.
fn boundaries(row: &[u32], sides: &[u32], layout: SplitLayout) -> BTreeMap<(u32, u32, u32), u32> {
    let mut map = BTreeMap::new();
    let at = layout.corners() as usize * 8;
    let n = row[row.len() - 4];
    let count = row[row.len() - 3] as usize;
    for (&piece, &side) in row[at..][..4 * count].as_chunks::<4>().0.iter().zip(sides) {
        assert!((1..=4).contains(&side));
        for j in 0..3 {
            let (a, b) = (piece[j], piece[(j + 1) % 3]);
            assert!(a != b && a < n && b < n);
            assert_eq!(map.insert((side, a, b), (piece[3] >> j) & 1), None);
        }
    }
    let mut result = BTreeMap::new();
    for (&(side, a, b), &flag) in &map {
        if flag != 0 || map.get(&(side, b, a)) != Some(&0) {
            result.insert((side, a, b), flag);
        }
    }
    result
}

fn compare_rows(
    lab: &Lab,
    layout: SplitLayout,
    pa: &Pair,
    pb: &Pair,
    ra: &[u32],
    rb: &[u32],
) -> usize {
    let get = |p: &Pair| (read(lab, &[&p.bindings[8]]), read(lab, &[&p.bindings[12]]));
    let (faces_a, sides_a) = get(pa);
    let (faces_b, sides_b) = get(pb);
    let stride = layout.face_bytes() as usize / 4;
    let pieces = layout.pieces() as usize;
    let mut changed = 0;
    for (a, b) in ra
        .as_chunks::<RESULT>()
        .0
        .iter()
        .zip(rb.as_chunks::<RESULT>().0)
    {
        assert_eq!(a[..16], b[..16]);
        if a[36] != 1 || b[36] != 1 {
            continue;
        }
        assert_eq!(a[20..27], b[20..27]);
        let n = (a[23] + a[24]) as usize;
        let base = a[21] as usize;
        for f in base..base + n {
            let old = &faces_a[f * stride..][..stride];
            let new = &faces_b[f * stride..][..stride];
            assert_eq!(old[stride - 4..], new[stride - 4..]);
            let corners = old[stride - 4] as usize;
            let count = old[stride - 3] as usize;
            assert_eq!(old[..8 * corners], new[..8 * corners]);
            let u = &sides_a[f * pieces..][..count];
            let v = &sides_b[f * pieces..][..count];
            let at = 8 * layout.corners() as usize;
            if old[at..][..4 * count] != new[at..][..4 * count] || u != v {
                assert_eq!(
                    boundaries(old, u, layout),
                    boundaries(new, v, layout),
                    "boundaries at row {f}"
                );
                changed += 1;
            }
        }
    }
    changed
}

fn points(raw: &[u32], job: usize, cap: u32, num: u32) -> Vec<[u32; 4]> {
    let mut v = raw[12 * job * cap as usize..][..4 * num as usize]
        .as_chunks::<4>()
        .0
        .to_vec();
    v.sort_unstable();
    v
}

#[test]
#[ignore = "strict Metal, compare full classified pairs for one and four operations"]
fn complete_cost() {
    let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    else {
        return;
    };
    let lab = device();
    let timer = Timer::new(&lab.d);
    let layout = SplitLayout::Wide;
    let shapes = real(Path::new(&root), "teapot", [0.47, 0.043, -0.029]);
    let jobs = [PairJob::new(0, 1, 1, 1)];
    let case = Fixture {
        lab: &lab,
        timer: &timer,
        name: "teapot",
        profile: Some(&shapes),
        source: prepare(&lab, &shapes, &jobs),
        cap: 4096,
        layout,
    };
    for mode in [Mode::Fast, Mode::Verified] {
        let baseline = case.ordered(mode, 4, true);
        let candidates = [false, true].map(|ear| kernels(&lab, layout, mode == Mode::Fast, ear));
        trial(&candidates[0], &case, 4, &baseline, true);
        let pairs = [false, true].map(|_| Pair::new(&lab, &case.source, &jobs, layout));
        let mut saved = [None, None];
        for op in OPS {
            let mut e = lab.d.create_command_encoder(&Default::default());
            let out = [0, 1].map(|i| {
                pairs[i].encode(
                    &lab,
                    &candidates[i],
                    &mut e,
                    op,
                    case.cap,
                    saved[i].as_ref(),
                )
            });
            let raw = app::finish(&lab.d, &lab.q, e, &[&out[0].reports, &out[1].reports]);
            let (a, b) = raw.split_at(RESULT);
            assert_eq!(a[48..64], b[48..64]);
            if saved[0].is_none() {
                let n = compare_rows(&lab, layout, &pairs[0], &pairs[1], a, b);
                assert!(n > 0);
                println!("NEW_CELLS,{mode:?},{n}");
                saved = [0, 1].map(|i| Some(out[i].reports.clone()));
            }
            for i in 0..2 {
                let report = &raw[i * RESULT..][..RESULT];
                early::check_output(&lab, &shapes, op, &out[i], case.cap, report);
            }
            assert_eq!(
                points(&read(&lab, &[&out[0].positions]), 0, case.cap, a[56]),
                points(&read(&lab, &[&out[1].positions]), 0, case.cap, b[56])
            );
        }
        // Every timed trial checks all terminal reports. Diagonals
        // differ, so geometry is compared above outside the timer.
        for turn in 0..20 {
            for j in 0..4 {
                let i = (turn + j) % 4;
                let i = if turn < 10 { i } else { 3 - i };
                let count = if i < 2 { 1 } else { 4 };
                let ms = trial(&candidates[i % 2], &case, count, &baseline, false);
                if turn % 10 >= 2 {
                    println!("COMPLETE_TIME,{mode:?},{},{count},{turn},{ms:.6}", i % 2);
                }
            }
        }
    }
}

#[test]
#[ignore = "strict Metal, directed cell boundaries, donor weights and four output checks"]
fn complete_batches() {
    use super::super::super::super::differences::{corpus_cases, for_batches};
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let cases = corpus_cases();
    let lab = device();
    for mode in [Mode::Fast, Mode::Verified] {
        for layout in [SplitLayout::Compact, SplitLayout::Wide] {
            let shaders = [false, true].map(|ear| kernels(&lab, layout, mode == Mode::Fast, ear));
            let mut stats = [0u32; 9];
            let mut changed = 0;
            for_batches(&cases, |id, chunk, boxes, shapes, jobs| {
                let mut src = prepare(&lab, &shapes, &jobs);
                src.candidates = chunk.iter().map(|c| c.2).max().unwrap();
                let cap = src.slots + 4096;
                let pairs = [0, 1].map(|_| Pair::new(&lab, &src, &jobs, layout));
                let mut saved = [None, None];
                for op in OPS {
                    let mut e = lab.d.create_command_encoder(&Default::default());
                    let outputs = [0, 1].map(|i| {
                        pairs[i].encode(&lab, &shaders[i], &mut e, op, cap, saved[i].as_ref())
                    });
                    let raw = app::finish(
                        &lab.d,
                        &lab.q,
                        e,
                        &[
                            &outputs[0].reports,
                            &outputs[1].reports,
                            &outputs[0].counts,
                            &outputs[1].counts,
                        ],
                    );
                    let len = jobs.len();
                    let (reports, counts) = raw.split_at(2 * RESULT * len);
                    let (left, right) = reports.split_at(RESULT * len);
                    if saved[0].is_none() {
                        changed += compare_rows(&lab, layout, &pairs[0], &pairs[1], left, right);
                        saved = [0, 1].map(|i| Some(outputs[i].reports.clone()));
                    }
                    let checks = outputs
                        .each_ref()
                        .map(|o| early::diagnostics(&lab, o, len as u32, cap));
                    let pos = outputs.each_ref().map(|o| read(&lab, &[&o.positions]));
                    for (i, (a, b)) in left
                        .as_chunks::<RESULT>()
                        .0
                        .iter()
                        .zip(right.as_chunks::<RESULT>().0)
                        .enumerate()
                    {
                        let ok = a[53] == 2;
                        let trial = b[53] == 2;
                        assert_eq!(&a[..4], &jobs[i].words());
                        assert_eq!(&b[..4], &jobs[i].words());
                        assert_eq!(a[36] == 1, ok);
                        assert_eq!(b[36] == 1, trial);
                        assert!(
                            trial || !ok,
                            "lost {mode:?} {layout:?} {op:?} {}",
                            chunk[i].0
                        );
                        if boxes {
                            assert!(ok && trial);
                        }
                        if !boxes {
                            stats[2 * usize::from(ok) + usize::from(trial)] += 1;
                        }
                        for (j, r) in [a, b].into_iter().enumerate() {
                            let expected = if r[53] == 2 { [r[56], r[55]] } else { [0, 0] };
                            assert_eq!(counts[2 * (j * len + i)..][..2], expected);
                        }
                        if ok != trial {
                            println!(
                                "COMPLETE_STATUS,{mode:?},{layout:?},{id},{op:?},{i},{},{},{},{},{},{},{}",
                                a[20], b[20], a[36], b[36], a[53], b[53], chunk[i].0
                            );
                        }
                        if !trial {
                            continue;
                        }
                        let old = checks[0][i];
                        let new = checks[1][i];
                        if boxes {
                            assert!(new.passed().contains(Checks::ALL));
                        } else {
                            stats[4] += u32::from(new.passed().contains(Checks::ALL));
                            stats[5] += u32::from(new.failed.intersects(Checks::SOLID));
                            stats[6] += u32::from(new.failed.intersects(Checks::QUALITY));
                            stats[7] += u32::from(new.unresolved != Checks::empty());
                        }
                        assert_eq!(new.unresolved, Checks::empty());
                        assert!(!new.failed.intersects(Checks::SOLID));
                        if !ok {
                            assert_eq!(layout, SplitLayout::Wide);
                            assert_eq!(chunk[i].0, "teapot,roller,3,y");
                            assert_eq!([a[20], a[28]], [6, 4]);
                            let ids = read(&lab, &[&outputs[1].indices]);
                            let shape = Shape {
                                xyz: pos[1][12 * i * cap as usize..][..4 * b[56] as usize]
                                    .as_chunks::<4>()
                                    .0
                                    .iter()
                                    .map(|p| p.map(f32::from_bits))
                                    .collect(),
                                faces: ids[3 * i * cap as usize..][..3 * b[55] as usize]
                                    .as_chunks::<3>()
                                    .0
                                    .to_vec(),
                            };
                            sat::check(&shape);
                            let [lhs, rhs] = &chunk[i].1;
                            let audit = sat::audit::audit(lhs, rhs, &shape, op).unwrap();
                            println!(
                                "COMPLETE_EXTRA,{mode:?},{op:?},{:?},{},{},{},{},{},{}",
                                new.failed,
                                a[27],
                                audit.probes,
                                audit.missed,
                                audit.near_probes,
                                audit.near_missed,
                                audit.ambiguous
                            );
                            assert_eq!(a[27], 1445);
                            assert!(audit.agrees_at_far_samples(), "{audit:?}");
                            assert_eq!(audit.ambiguous, 0);
                            let near = match op {
                                Op::Difference => 10,
                                Op::ReverseDifference => 4,
                                Op::Intersection => 5,
                                Op::Union => 7,
                                _ => unreachable!(),
                            };
                            assert!(audit.near_missed <= near, "{audit:?}");
                            continue;
                        }
                        assert_eq!(a[48..64], b[48..64]);
                        assert_eq!(
                            points(&pos[0], i, cap, a[56]),
                            points(&pos[1], i, cap, b[56])
                        );
                        if old.passed().bits() & !new.passed().bits() != 0 {
                            stats[8] += 1;
                            println!(
                                "COMPLETE_REGRESSION,{mode:?},{layout:?},{id},{op:?},{i},{:?},{:?},{}",
                                old.failed, new.failed, chunk[i].0
                            );
                        }
                    }
                }
            });
            println!("COMPLETE_CORPUS,{mode:?},{layout:?},{changed},{stats:?}");
            assert!(changed > 0);
            assert!(
                stats[6]
                    <= if layout == SplitLayout::Compact {
                        113
                    } else {
                        168
                    }
            );
            assert_eq!([stats[2], stats[5], stats[7], stats[8]], [0; 4]);
            let expected = if layout == SplitLayout::Compact {
                [0, 364]
            } else {
                [4, 448]
            };
            assert_eq!([stats[1], stats[3]], expected);
        }
    }
}

#[test]
#[ignore = "strict Metal, count strict early accepts and force original-order recovery on all rows"]
fn complete_recovery() {
    let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    else {
        return;
    };
    let lab = device();
    let timer = Timer::new(&lab.d);
    let layout = SplitLayout::Wide;
    let shapes = real(Path::new(&root), "teapot", [0.47, 0.043, -0.029]);
    let jobs = [PairJob::new(0, 1, 1, 1)];
    let case = Fixture {
        lab: &lab,
        timer: &timer,
        name: "teapot",
        profile: Some(&shapes),
        source: prepare(&lab, &shapes, &jobs),
        cap: 4096,
        layout,
    };
    let mut expected = None;
    for mode in [Mode::Fast, Mode::Verified] {
        let baseline = case.ordered(mode, 4, true);
        for (forced, branches) in [(false, false), (true, false), (true, true)] {
            let mut opts = vec![
                "local_links",
                "fine_cut_ranges",
                "ranked_ears",
                "boundary_order",
                "bench_shared_trace",
            ];
            if forced {
                opts.push("bench_shared_force");
                if branches {
                    opts.push("bench_shared_branches");
                }
            }
            let k = Kernels::with_features(&lab, layout, mode == Mode::Fast, 256, &opts);
            let pair = Pair::new(&lab, &case.source, &jobs, layout);
            let mut e = lab.d.create_command_encoder(&Default::default());
            let out = pair.encode(&lab, &k, &mut e, Op::Difference, 4096, None);
            let raw = app::finish(&lab.d, &lab.q, e, &[&out.reports, &pair.bindings[8]]);
            assert_eq!(raw[53], 2);
            let stride = layout.face_bytes() as usize / 4;
            let rows = &raw[RESULT..];
            let mut visits = [0usize; 6];
            let mut tags = Vec::new();
            for row in rows.chunks_exact(stride) {
                let tag = row[stride - 1] as usize;
                visits[tag] += 1;
                if forced {
                    assert_ne!(tag, 1);
                } else {
                    assert_ne!(tag, 4);
                }
                tags.push(if tag == 4 { 1 } else { tag });
            }
            println!(
                "COMPLETE_TRACE,{mode:?},{forced},{branches},{visits:?},{}",
                tags[571]
            );
            assert_eq!(visits[1..].iter().sum::<usize>(), 187);
            if branches {
                assert!(visits[3] > 0 && visits[5] > 0);
                assert_eq!(tags[571], 5);
            } else {
                assert_eq!(visits[if forced { 4 } else { 1 }], 186);
                assert_eq!(visits[2], 1);
                assert_eq!(tags[571], 1);
                assert_eq!(tags, *expected.get_or_insert_with(|| tags.clone()));
            }
            if forced {
                // Compare every live corner, link, label, donor, triangle and position.
                trial(&k, &case, 4, &baseline, true);
            }
        }
    }
}

// Exercise the Rust encoder with both actual splitter widths. The
// verification, classification, selector and indexer stay unchanged.
const ORDERS: [BooleanTriangulation; 2] = [
    BooleanTriangulation::Lexicographic,
    BooleanTriangulation::Ranked,
];

#[test]
#[ignore = "strict Metal, compare staged selection with full geometry and GPU phase costs"]
fn stage_cost() {
    let lab = device();
    let timer = Timer::new(&lab.d);
    let cube = |l, h| Shape::default().block([l; 3], [h; 3], false);
    let mut cases = vec![("boxes", [cube(8., 10.), cube(9., 11.)], 96)];
    if let Some(dir) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    {
        let shapes = real(Path::new(&dir), "teapot", [0.47, 0.043, -0.029]);
        let mut separated = shapes.clone();
        for v in &mut separated[1].xyz {
            v[0] += 4.;
        }
        cases.push(("teapot", shapes, 4096));
        cases.push(("separated", separated, 4096));
    }
    for mode in [Mode::Fast, Mode::Verified] {
        let layout = SplitLayout::Wide;
        for (name, shapes, cap) in &cases {
            let fixture = Fixture {
                lab: &lab,
                timer: &timer,
                name,
                profile: Some(shapes),
                source: prepare(&lab, shapes, &[PairJob::new(0, 1, 1, 1)]),
                cap: *cap,
                layout,
            };
            let checks = ORDERS.map(|order| fixture.attempt_order(mode, &OPS, true, order));
            assert_eq!(checks[0].terminal, checks[1].terminal);
            if *name == "teapot" {
                assert!(checks[0].record != checks[1].record);
                let k = kernels(&lab, layout, mode == Mode::Fast, true);
                trial(&k, &fixture, 4, &checks[1], true);
            }
            for turn in 0..20 {
                for j in 0..4 {
                    let i = (turn + j) % 4;
                    let i = if turn < 10 { i } else { 3 - i };
                    let count = if i < 2 { 1 } else { 4 };
                    let trial = fixture.attempt_order(mode, &OPS[..count], false, ORDERS[i % 2]);
                    assert_eq!(trial.terminal, checks[i % 2].terminal[..16 * count]);
                    if turn % 10 >= 2 {
                        let stages = trial.stages.map(|x| format!("{x:.6}")).join(",");
                        println!(
                            "EAR_STAGE,{name},{mode:?},{},{count},{turn},{stages}",
                            i % 2
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "strict Metal, staged alternate diagonals checked against their fused equivalents"]
fn stage_batches() {
    use super::super::super::super::differences::{corpus_cases, for_batches};
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let lab = device();
    let timer = Timer::new(&lab.d);
    let cases = corpus_cases();
    for mode in [Mode::Fast, Mode::Verified] {
        for layout in [SplitLayout::Compact, SplitLayout::Wide] {
            let fused = kernels(&lab, layout, mode == Mode::Fast, true);
            let forced = Kernels::with_features(
                &lab,
                layout,
                mode == Mode::Fast,
                256,
                &[
                    "local_links",
                    "fine_cut_ranges",
                    "ranked_ears",
                    "boundary_order",
                    "bench_shared_force",
                ],
            );
            let mut gains = 0;
            for_batches(&cases, |id, chunk, boxes, shapes, jobs| {
                let src = {
                    let mut src = prepare(&lab, &shapes, &jobs);
                    src.candidates = chunk.iter().map(|c| c.2).max().unwrap();
                    src
                };
                let n = jobs.len();
                let expected = [0, 1].map(|i| {
                    parallel::batch_order(
                        &lab,
                        &timer,
                        &src,
                        &jobs,
                        layout,
                        true,
                        (mode, ORDERS[i]),
                    )
                    .1
                });
                for (choice, k) in [(0, &forced), (1, &fused)] {
                    let pair = Pair::new(&lab, &src, &jobs, layout);
                    let mut e = lab.d.create_command_encoder(&Default::default());
                    let out = pair.encode(&lab, k, &mut e, Op::Difference, src.slots + 4096, None);
                    let raw = app::finish(&lab.d, &lab.q, e, &[&out.reports]);
                    let column = |i: usize| {
                        raw.as_chunks::<RESULT>()
                            .0
                            .iter()
                            .flat_map(|r| r[16 * i..][..16].iter().copied())
                            .collect::<Vec<_>>()
                    };
                    let mut record = column(3);
                    let b = &pair.bindings;
                    parallel::append_live(
                        &lab,
                        layout,
                        &mut record,
                        &[column(1), column(2)].concat(),
                        &column(0),
                        [
                            &b[6],
                            &b[7],
                            &b[8],
                            &b[9],
                            &b[10],
                            &b[12],
                            &out.positions,
                            &out.indices,
                            &out.origins,
                        ],
                    );
                    if record != expected[choice] {
                        let first = record
                            .iter()
                            .zip(&expected[choice])
                            .position(|(a, b)| a != b);
                        panic!(
                            "staged vs fused {layout:?} {mode:?} {id} variant {choice} word {first:?}"
                        );
                    }
                }
                for j in 0..n {
                    let a = &expected[0][16 * j..][..16];
                    let b = &expected[1][16 * j..][..16];
                    if a != b {
                        assert_eq!(layout, SplitLayout::Wide);
                        assert_eq!(chunk[j].0, "teapot,roller,3,y");
                        assert_eq!([a[5], b[5]], [4, 2]);
                        gains += 1;
                    }
                }
                for turn in 0..if boxes { 20 } else { 2 } {
                    for j in 0..2 {
                        let i = (turn + id + j) % 2;
                        let (sample, terminal) = parallel::batch_order(
                            &lab,
                            &timer,
                            &src,
                            &jobs,
                            layout,
                            false,
                            (mode, ORDERS[i]),
                        );
                        assert_eq!(terminal, expected[i][..16 * n]);
                        println!(
                            "EAR_BATCH,{mode:?},{layout:?},{id},{boxes},{n},{turn},{i},{:.6},{:.6},{:.6}",
                            sample.wall, sample.split, sample.verify
                        );
                    }
                }
            });
            assert_eq!(gains, usize::from(layout == SplitLayout::Wide));
        }
    }
}

#[test]
#[ignore = "strict Metal, compact single job with more than 128 active rows"]
fn large_compact_pair() {
    let lab = device();
    let timer = Timer::new(&lab.d);
    let mut a = Shape::default();
    let mut b = Shape::default();
    for i in 0..6 {
        let x = 8. + (i as f32) * 4.;
        a = a.block([x, 8., 8.], [x + 2., 10., 10.], false);
        b = b.block(
            [x + 0.3125, 8.8125, 9.3125],
            [x + 3.25, 11.625, 10.875],
            false,
        );
    }
    let shapes = [a, b];
    let case = Fixture {
        lab: &lab,
        timer: &timer,
        name: "six pairs",
        profile: Some(&shapes),
        source: prepare(&lab, &shapes, &[PairJob::new(0, 1, 1, 1)]),
        cap: 1024,
        layout: SplitLayout::Compact,
    };
    assert_eq!(case.source.slots, 144);
    for mode in [Mode::Fast, Mode::Verified] {
        let checks = ORDERS.map(|order| case.attempt_order(mode, &OPS, true, order));
        assert_eq!(checks[0].terminal, checks[1].terminal);
        assert!(checks[0].record != checks[1].record);
        let k = kernels(&lab, case.layout, mode == Mode::Fast, true);
        trial(&k, &case, 4, &checks[1], true);
    }
}

pub(super) fn compare_ranked(tag: &str, flags: &[&[&str]]) {
    time_ranked(tag, flags, &["boundary_order"]);
}

fn time_ranked(tag: &str, flags: &[&[&str]], common: &[&str]) {
    let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    else {
        return;
    };
    let lab = if flags.iter().any(|f| f.contains(&"subgroups")) {
        subgroup_device()
    } else {
        device()
    };
    let timer = Timer::new(&lab.d);
    let shapes = real(Path::new(&root), "teapot", [0.47, 0.043, -0.029]);
    let case = Fixture {
        lab: &lab,
        timer: &timer,
        name: "teapot",
        profile: Some(&shapes),
        source: prepare(&lab, &shapes, &[PairJob::new(0, 1, 1, 1)]),
        cap: 4096,
        layout: SplitLayout::Wide,
    };
    for mode in [Mode::Fast, Mode::Verified] {
        let expected = case.attempt(mode, 4, true);
        let make = |extra: &[&str]| {
            Kernels::with_features(
                &lab,
                case.layout,
                mode == Mode::Fast,
                256,
                &[
                    &["local_links", "ranked_ears", "fine_cut_ranges"][..],
                    common,
                    extra,
                ]
                .concat(),
            )
        };
        let variants = flags.iter().map(|extra| make(extra)).collect::<Vec<_>>();
        let n = variants.len();
        for k in &variants {
            trial(k, &case, 4, &expected, true);
        }
        for round in 0..20 {
            for j in 0..2 * n {
                let i = (round + j) % (2 * n);
                let i = if round < 10 { i } else { 2 * n - 1 - i };
                let count = if i < n { 1 } else { 4 };
                let elapsed = trial(&variants[i % n], &case, count, &expected, false);
                if round % 10 >= 2 {
                    println!("{tag},{mode:?},{},{count},{round},{elapsed:.6}", i % n);
                }
            }
        }
    }
}

#[test]
#[ignore = "strict Metal, local versus complete point orders"]
fn edge_ranking() {
    time_ranked(
        "EDGE_RANK",
        &[
            &[],
            &["boundary_order"],
            &["boundary_order", "bench_edge_lists"],
            &["boundary_order", "bench_edge_lists", "bench_cache_rounding"],
        ],
        &[],
    );
}

#[test]
#[ignore = "strict Metal, compare edge successors, rebuilds and exact output to staged"]
fn edge_pairs() {
    for mode in [Mode::Fast, Mode::Verified] {
        for extra in [
            &["bench_edge_audit", "bench_cache_rounding"][..],
            &["bench_edge_audit"][..],
            &["bench_cache_rounding"][..],
            &[][..],
        ] {
            let flags = [
                &[
                    "local_links",
                    "fine_cut_ranges",
                    "ranked_ears",
                    "boundary_order",
                    "bench_edge_lists",
                ][..],
                extra,
            ]
            .concat();
            compare_mode_batches(&flags, mode);
        }
    }
}

#[test]
#[ignore = "strict Metal, delay interior ranks on complete pairs, with and without the audit"]
fn edge_boundary() {
    for mode in [Mode::Fast, Mode::Verified] {
        for extra in [&["bench_edge_audit"][..], &[][..]] {
            let flags = [
                &[
                    "local_links",
                    "fine_cut_ranges",
                    "ranked_ears",
                    "boundary_order",
                ][..],
                extra,
            ]
            .concat();
            compare_mode_batches(&flags, mode);
        }
    }
}

#[test]
#[ignore = "strict Metal, reuse plane values and edge signs on ranked inputs"]
fn plane_pairs() {
    compare_ranked(
        "PLANE_PAIR",
        &[
            &[],
            &["bench_keep_planes"],
            &["bench_keep_planes", "bench_cross_table"],
        ],
    );
}

#[test]
#[ignore = "strict Metal, sibling stack with the current ranked kernels"]
fn stacked_pairs() {
    compare_ranked(
        "STACK_PAIRS",
        &[
            &[],
            &["bench_walk_stack", "bench_walk_small"],
            &["bench_walk_stack"],
            &["bench_walk_stack", "bench_walk_required"],
        ],
    );
}

#[test]
#[ignore = "strict Metal, count exact width choices on ordered hardware subgroups"]
fn span_trace() {
    let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    else {
        return;
    };
    let lab = subgroup_device();
    let layout = SplitLayout::Wide;
    let shapes = real(Path::new(&root), "teapot", [0.47, 0.043, -0.029]);
    let jobs = [PairJob::new(0, 1, 1, 1)];
    let src = prepare(&lab, &shapes, &jobs);
    for bits in [19, 20] {
        for shared in [false, true] {
            let mut opts = vec![
                "local_links",
                "fine_cut_ranges",
                "ranked_ears",
                "boundary_order",
                "subgroups",
                "bench_narrow",
                "bench_narrow_stats",
            ];
            if bits == 19 {
                opts.push("bench_narrow19");
            }
            if shared {
                opts.push("bench_narrow_pair");
            }
            let k = Kernels::with_features(&lab, layout, false, 256, &opts);
            let pair = Pair::new(&lab, &src, &jobs, layout);
            let mut e = lab.d.create_command_encoder(&Default::default());
            let out = pair.encode(&lab, &k, &mut e, Op::Difference, 4096, None);
            let raw = app::finish(&lab.d, &lab.q, e, &[&out.reports, &pair.bindings[11]]);
            assert_eq!(raw[53], 2);
            assert_eq!(raw[5], 989);
            // The ranked triangulation uses 37,291 unordered jobs.
            // The original lexicographic run used 37,886.
            assert_eq!(raw[30], 74_582);
            let lanes = raw[RESULT..][..208 * 256].as_chunks::<208>().0;
            for (i, v) in lanes.iter().enumerate() {
                assert_eq!(&v[..4], &[32, (i / 32) as u32, (i % 32) as u32, i as u32]);
                for base in [4, 8, 12] {
                    assert_eq!(
                        &v[base + 2..base + 4],
                        &[0, 0],
                        "lane {i} sign audit or trace exceeded"
                    );
                }
            }
            // Compare choices at the same sweep iteration and static
            // sign site within the measured hardware subgroup. No claim
            // about physical divergence counters or compiler predication.
            for (base, stage, rows) in [
                (4, "cuts", 16..32),
                (8, "contacts", 32..208),
                (12, "rays", 0..0),
            ] {
                let total = lanes.iter().map(|v| v[base]).sum::<u32>();
                let small = lanes.iter().map(|v| v[base + 1]).sum::<u32>();
                let mut groups = 0;
                let mut mixed = 0;
                let mut packed = 0;
                let mut sampled = [0u32; 2];
                for subgroup in lanes.as_chunks::<32>().0 {
                    for row in rows.clone() {
                        let mut narrow = 0;
                        let mut wide = 0;
                        for v in subgroup {
                            let active = v[row] & 65535;
                            let route = v[row] >> 16;
                            assert_eq!(route & !active, 0);
                            narrow |= route;
                            wide |= active & !route;
                            sampled[0] += active.count_ones();
                            sampled[1] += route.count_ones();
                        }
                        groups += (wide | narrow).count_ones();
                        mixed += (wide & narrow).count_ones();
                        packed += (narrow & !wide).count_ones();
                    }
                }
                if stage == "cuts" {
                    assert_eq!(sampled[0], 6 * 989);
                }
                if stage == "contacts" {
                    assert_eq!(sampled, [total, small]);
                }
                println!(
                    "SPAN_TRACE,{bits},{shared},{stage},{total},{small},{},{},{groups},{mixed},{packed}",
                    sampled[0], sampled[1]
                );
            }
        }
    }
}

#[test]
#[ignore = "strict Metal, complete ranked pairs with 20-bit exact signs"]
fn span_pairs() {
    compare_ranked(
        "SPAN_PAIR",
        &[
            &[],
            &["bench_narrow"],
            &["bench_narrow", "bench_narrow_pair"],
        ],
    );
}

#[test]
fn span_link() {
    let base = [
        "fused_boolean",
        "deferred_quality",
        "packed_split",
        "path_split",
        "wide_split",
        "local_links",
        "fine_cut_ranges",
        "ranked_ears",
        "boundary_order",
        "subgroups",
        "bench_narrow",
    ];
    for extra in [
        &["bench_narrow_stats", "bench_narrow_pair"][..],
        &["bench_narrow_stats", "bench_narrow19"],
        &["bench_narrow_guard"],
    ] {
        let code = app::shader_features(
            concat!(env!("CARGO_MANIFEST_DIR"), "/examples/shaders"),
            "workgroup_fused",
            &[&base, extra].concat(),
        );
        let ir = naga::front::wgsl::parse_str(&code)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&ir)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
    }
}

#[test]
fn device_table_link() {
    for wide in [false, true] {
        let mut reference = None;
        for variant in 0..5 {
            let mut flags = vec![
                "fused_boolean",
                "deferred_quality",
                "packed_split",
                "path_split",
                "local_links",
                "fine_cut_ranges",
                "ranked_ears",
                "boundary_order",
            ];
            if wide {
                flags.push("wide_split");
            }
            if variant != 0 {
                flags.extend(["bench_device_table", "bench_table_trace"]);
                if variant >= 3 {
                    flags.push("bench_table_borrow");
                }
                if variant % 2 == 0 {
                    flags.push("bench_table_striped");
                }
            }
            let code = app::shader_features(
                concat!(env!("CARGO_MANIFEST_DIR"), "/examples/shaders"),
                "workgroup_fused",
                &flags,
            );
            let ir = naga::front::wgsl::parse_str(&code)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&ir)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
            let mut count = 0;
            for (_, t) in ir.types.iter() {
                let naga::TypeInner::Struct { members, span } = &t.inner else {
                    continue;
                };
                if !members
                    .iter()
                    .any(|m| m.name.as_deref() == Some("barriers"))
                {
                    continue;
                }
                count += 1;
                let has = members.iter().any(|m| m.name.as_deref() == Some("left"));
                assert_eq!(has, variant == 0);
                let bytes = if wide { 4096 } else { 2304 };
                if variant == 0 {
                    reference = Some(*span);
                } else {
                    assert_eq!(Some(*span + bytes), reference);
                }
                println!("GRAPH_BYTES,{wide},{variant},{span}");
            }
            assert_eq!(count, 1);
        }
    }
}

#[test]
#[ignore = "strict Metal, disjoint device tables per lane including scratch setup"]
fn device_table_pairs() {
    compare_ranked(
        "DEVICE_PAIR",
        &[
            &[],
            &["bench_device_table"],
            &["bench_device_table", "bench_table_striped"],
            &["bench_device_table", "bench_table_borrow"],
            &[
                "bench_device_table",
                "bench_table_borrow",
                "bench_table_striped",
            ],
        ],
    );
}

#[test]
#[ignore = "strict Metal, compare exact contact widths in a caller shader"]
fn contact_width_pairs() {
    compare_ranked("CONTACT_WIDTH", &[&[], &["local_contact_signs"]]);
}

// Trace the first failure of the complete pair on the very inputs
// exported for the native comparison. The diagnostic splitter scans
// past an error, so check the production witness independently.
#[test]
#[ignore = "strict Metal, first refusal in the ranked wide Fast control"]
fn ranked_declines() {
    use super::super::super::super::{
        differences::{corpus_cases, for_batches},
        trace::sizes,
    };
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let cases = corpus_cases();
    let lab = device();
    let layout = SplitLayout::Wide;
    let full = kernels(&lab, layout, true, true);
    let traced = Kernels::with_features(
        &lab,
        layout,
        true,
        256,
        &[
            "local_links",
            "fine_cut_ranges",
            "ranked_ears",
            "boundary_order",
            "bench_split_trace",
        ],
    );
    let stride = layout.face_bytes() as usize / 4;
    let mut failures = 0;
    for_batches(&cases, |_, chunk, boxes, shapes, jobs| {
        if boxes {
            return;
        }
        let mut src = prepare(&lab, &shapes, &jobs);
        src.candidates = chunk.iter().map(|c| c.2).max().unwrap();
        let pair = Pair::new(&lab, &src, &jobs, layout);
        let [control, study] = [&full, &traced].map(|kernel| {
            let mut e = lab.d.create_command_encoder(&Default::default());
            let out = pair.encode(&lab, kernel, &mut e, Op::Difference, src.slots + 4096, None);
            app::finish(&lab.d, &lab.q, e, &[&out.reports, &out.counts])
        });
        let raw = read(&lab, &[&pair.bindings[6], &pair.bindings[7]]);
        let (ids, cuts) = raw.split_at(2 * pair.candidates as usize * jobs.len());
        let faces = read(&lab, &[&pair.bindings[8]]);
        for (i, c) in chunk.iter().enumerate() {
            let a = &control[i * RESULT..][..RESULT];
            let b = &study[i * RESULT..][..RESULT];
            assert_eq!(a[..16], b[..16]);
            assert_eq!(
                [a[20], a[27], a[28], a[36], a[53]],
                [b[20], b[27], b[28], b[36], b[53]],
                "{}",
                c.0
            );
            let cuts_report = PairReport::from_bytes(bytemuck::cast_slice(&a[..16])).unwrap();
            assert_eq!(a[4], 2, "requires complete intersections for {}", c.0);
            let n = (a[23] + a[24]) as usize;
            let widths = sizes(cuts_report, n, a[23] as usize, ids, cuts);
            let peak = *widths.iter().max().unwrap();
            let capacity = layout.corners() as usize;
            let over = widths.iter().filter(|&&k| k > capacity).count();
            let excess = widths
                .iter()
                .map(|&k| k.saturating_sub(capacity))
                .sum::<usize>();
            println!("PATCH_SIZE,{},{n},{peak},{over},{excess}", c.0);
            if a[53] == 2 {
                assert_eq!(over, 0);
                continue;
            }
            if a[20] == 6 && a[28] == 2 {
                assert!(widths[a[27] as usize] > capacity);
            }
            failures += 1;
            let counts = jobs.len() * RESULT + 2 * i;
            assert_eq!(control[counts..counts + 2], [0, 0]);
            assert_eq!(study[counts..counts + 2], [0, 0]);
            let trace = if b[20] == 6 && b[27] < b[23] + b[24] {
                let end = (b[21] + b[27] + 1) as usize * stride;
                assert_eq!(faces[end - 2], b[28]);
                faces[end - 1]
            } else {
                0
            };
            if c.0 == "teapot,blub,3,y" {
                assert_eq!([b[27], b[28], trace], [1986, 4, 6 | (1 << 16)]);
            }
            println!(
                "DECLINE,{},{},{},{},{},{},{},{},{},{},{}",
                c.0,
                b[4],
                b[20],
                b[27],
                b[28],
                b[36],
                b[53],
                trace & 255,
                (trace >> 8) & 255,
                trace >> 16,
                b[23]
            );
        }
    });
    println!("DECLINES,{failures},{}", cases.len());
}

#[test]
#[ignore = "strict Metal, one subgroup per dense source row, queue and retry witnesses"]
fn team_trace() {
    let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    else {
        return;
    };
    let lab = subgroup_device();
    let timer = Timer::new(&lab.d);
    let layout = SplitLayout::Wide;
    let jobs = [PairJob::new(0, 1, 1, 1)];
    let shapes = real(Path::new(&root), "teapot", [0.47, 0.043, -0.029]);
    let case = Fixture {
        lab: &lab,
        timer: &timer,
        name: "teapot",
        profile: Some(&shapes),
        source: prepare(&lab, &shapes, &jobs),
        cap: 4096,
        layout,
    };
    let baseline = case.attempt(Mode::Fast, 4, true);
    let stride = layout.face_bytes() as usize / 4;
    for (extra, expected) in [
        (&[][..], 3),
        (&["bench_team_medium"][..], 6),
        (&["bench_team_small"][..], 51),
        (&["bench_team_small", "bench_team_rounds"][..], 51),
        (&["bench_team_small", "bench_team_claim"][..], 51),
        (&["bench_team_one"][..], 1),
        (&["bench_team_wrong"][..], 0),
        (&["bench_team_retry"][..], 3),
    ] {
        let flags = [
            &[
                "ranked_ears",
                "boundary_order",
                "local_links",
                "fine_cut_ranges",
                "subgroups",
                "bench_team_ears",
                "bench_team_trace",
            ][..],
            extra,
        ]
        .concat();
        let k = Kernels::with_features(&lab, layout, true, 256, &flags);
        let pair = Pair::new(&lab, &case.source, &jobs, layout);
        let mut e = lab.d.create_command_encoder(&Default::default());
        let out = pair.encode(&lab, &k, &mut e, Op::Difference, 4096, None);
        let raw = app::finish(&lab.d, &lab.q, e, &[&out.reports, &pair.bindings[8]]);
        assert_eq!(raw[53], 2);
        let rows = &raw[RESULT..];
        let mut visits = [0usize; 3];
        let mut teams = [0u32; 8];
        let (mut used, mut steps) = (0, 0);
        for row in rows.chunks_exact(stride) {
            let word = row[stride - 1];
            visits[(word & 3) as usize] += 1;
            if word != 0 {
                teams[((word >> 2) & 63) as usize] += 1;
                steps += (word >> 8) & 255;
                used += word >> 16;
            }
        }
        let dense = rows[572 * stride - 1];
        println!("TEAM_TRACE,{extra:?},{visits:?},{dense},{teams:?},{used},{steps}");
        assert_eq!(visits[1] + visits[2], expected);
        if extra.contains(&"bench_team_retry") {
            assert_eq!(visits[2], 3);
        }
        trial(&k, &case, 4, &baseline, true);
    }
}

#[test]
#[ignore = "strict Metal, fused ranked ear clipping in subgroups of 32"]
fn team_cost() {
    compare_ranked(
        "TEAM_COST",
        &[
            &[],
            &["subgroups"],
            &["subgroups", "bench_team_ears"],
            &["subgroups", "bench_team_ears", "bench_team_medium"],
            &["subgroups", "bench_team_ears", "bench_team_small"],
            &[
                "subgroups",
                "bench_team_ears",
                "bench_team_small",
                "bench_team_rounds",
            ],
            &[
                "subgroups",
                "bench_team_ears",
                "bench_team_small",
                "bench_team_claim",
            ],
        ],
    );
}

#[test]
#[ignore = "strict Metal, compare live subgroup ears and portable ranked subdivision"]
fn team_pairs() {
    for mode in [Mode::Fast, Mode::Verified] {
        let flags = &[
            "ranked_ears",
            "boundary_order",
            "local_links",
            "fine_cut_ranges",
            "subgroups",
            "bench_team_ears",
            "bench_team_small",
            "bench_team_claim",
        ];
        compare_mode_batches(flags, mode);
    }
}

#[test]
fn team_link() {
    for extra in [
        &[][..],
        &["bench_team_rounds"][..],
        &["bench_team_claim"][..],
    ] {
        let flags = [
            &[
                "fused_boolean",
                "deferred_quality",
                "packed_split",
                "path_split",
                "wide_split",
                "subgroups",
                "bench_team_ears",
                "bench_team_small",
                "ranked_ears",
                "boundary_order",
                "fine_cut_ranges",
                "local_links",
            ][..],
            extra,
        ]
        .concat();
        let code = app::shader_features(
            concat!(env!("CARGO_MANIFEST_DIR"), "/examples/shaders"),
            "workgroup_fused",
            &flags,
        );
        let ir = naga::front::wgsl::parse_str(&code)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&ir)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
    }
}

#[test]
#[ignore = "strict Metal, measure subgroup assignments on mixed batches with both operand orders"]
fn team_batches() {
    use super::super::super::super::differences::{corpus_cases, for_batches};
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let cases = corpus_cases();
    assert_eq!(cases.len(), 134);
    let lab = subgroup_device();
    let layout = SplitLayout::Wide;
    let common = &[
        "subgroups",
        "ranked_ears",
        "boundary_order",
        "fine_cut_ranges",
        "local_links",
    ][..];
    let team = &["bench_team_ears", "bench_team_small"][..];
    let flags = [
        vec![],
        team.to_vec(),
        [team, &["bench_team_rounds"]].concat(),
        [team, &["bench_team_claim"]].concat(),
    ];
    let kernels = flags
        .map(|extra| Kernels::with_features(&lab, layout, true, 256, &[common, &extra].concat()));
    for_batches(&cases, |batch, chunk, boxes, shapes, jobs| {
        if boxes {
            return;
        }
        let mut src = prepare(&lab, &shapes, &jobs);
        src.candidates = chunk.iter().map(|c| c.2).max().unwrap();
        let cap = src.slots + 4096;
        for reverse in [false, true] {
            let order = if reverse {
                (0..jobs.len() as u32)
                    .map(|j| PairJob::new(2 * j + 1, 2 * j, 1, 1))
                    .collect()
            } else {
                jobs.clone()
            };
            let fresh = || Pair::new(&lab, &src, &order, layout);
            let op = Op::Difference;
            let p = fresh();
            let want = super::tables::run(&lab, &kernels[0], &p, cap, true).1;
            for k in &kernels[1..] {
                let got = super::tables::run(&lab, k, &p, cap, true).1;
                assert!(got == want, "batch {batch}, reversed {reverse}");
            }

            for turn in 0..10 {
                for j in 0..4 {
                    let i = (j + turn / 2) % 4;
                    let i = if turn % 2 == 0 { i } else { 3 - i };
                    let start = Instant::now();
                    let pair = fresh();
                    let mut e = lab.d.create_command_encoder(&Default::default());
                    let out = pair.encode(&lab, &kernels[i], &mut e, op, cap, None);
                    let raw = app::finish(&lab.d, &lab.q, e, &[&out.reports, &out.counts]);
                    let ms = start.elapsed().as_secs_f64() * 1000.;
                    assert_eq!(raw, want[..jobs.len() * (RESULT + 2)]);
                    if turn >= 2 {
                        println!("TEAM_BATCH,{reverse},{batch},{i},{turn},{ms:.6}");
                    }
                }
            }
        }
    });
}
