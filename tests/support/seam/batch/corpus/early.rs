//! A single-operation diagnostic. There is no reusable arrangement.
use super::*;

pub(super) fn check_output(
    lab: &Lab,
    shapes: &[Shape; 2],
    op: Op,
    output: &Output,
    cap: u32,
    report: &[u32],
) -> Shape {
    let mesh = lab
        .runtime
        .indexed_mesh(
            &output.positions,
            &output.indices,
            &output.counts,
            1,
            3 * cap,
            cap,
        )
        .unwrap();
    let checks = mesh.validate(Checks::ALL).unwrap();
    let mut e = lab.d.create_command_encoder(&Default::default());
    checks.encode(&mut e);
    let raw = app::finish(
        &lab.d,
        &lab.q,
        e,
        &[
            checks.reports(),
            &output.counts,
            &output.positions,
            &output.indices,
        ],
    );
    let result = MeshCheckReport::from_bytes(bytemuck::cast_slice(&raw[..26])).unwrap();
    let vertices = raw[26] as usize;
    let faces = raw[27] as usize;
    assert_eq!([report[55], report[56]], [faces as u32, vertices as u32]);
    let shape = Shape {
        xyz: raw[28..][..4 * vertices]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| p.map(f32::from_bits))
            .collect(),
        faces: raw[28 + 12 * cap as usize..][..3 * faces]
            .as_chunks::<3>()
            .0
            .to_vec(),
    };
    println!(
        "EARLY_OUTPUT,{op:?},{faces},{vertices},{:?},{:?}",
        result.failed, result.unresolved
    );
    assert_eq!(result.failed, Checks::empty());
    assert_eq!(result.unresolved, Checks::empty());
    sat::check(&shape);
    let check = sat::audit::audit(&shapes[0], &shapes[1], &shape, op).unwrap();
    assert!(check.agrees_at_far_samples(), "{check:?}");
    println!(
        "EARLY_REGION,{op:?},{},{},{},{},{}",
        check.probes, check.missed, check.near_probes, check.near_missed, check.ambiguous
    );
    shape
}

#[test]
#[ignore = "strict Metal, directed cells and original vertices, without full verification"]
fn original_components() {
    compare_selected("EARLY_TOTAL", &[]);
}

#[test]
#[ignore = "strict Metal, quality order on the selected cells"]
fn ear_priority() {
    compare_selected("EARLY_PRIORITY", &["bench_cell_ears"]);
}

#[test]
#[ignore = "strict Metal, cyclic order on the selected cells"]
fn ear_first() {
    compare_selected("EARLY_FIRST", &["bench_cell_ears", "bench_first_ear"]);
}

#[test]
#[ignore = "strict Metal, score both triangles of the final quadrilateral"]
fn ear_quad() {
    compare_selected("EARLY_QUAD", &["bench_cell_ears", "bench_ear_both"]);
}

#[test]
#[ignore = "strict Metal, skipping repair must expose collapsed children"]
fn ear_no_repair() {
    let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    else {
        return;
    };
    let lab = device();
    let layout = SplitLayout::Wide;
    let shapes = real(Path::new(&root), "teapot", [0.47, 0.043, -0.029]);
    let jobs = [PairJob::new(0, 1, 1, 1)];
    let src = prepare(&lab, &shapes, &jobs);
    for (flags, witness) in [
        (&["bench_lex_split"][..], 515),
        (&["bench_cell_ears", "bench_lex_split"][..], 415),
    ] {
        let kernel = selected(&lab, layout, flags);
        let pair = Pair::new(&lab, &src, &jobs, layout);
        let mut e = lab.d.create_command_encoder(&Default::default());
        let out = pair.encode(&lab, &kernel, &mut e, Op::Difference, 4096, None);
        let raw = app::finish(&lab.d, &lab.q, e, &[&out.reports, &out.counts]);
        assert_eq!(
            [raw[4], raw[20], raw[27], raw[28], raw[36], raw[53]],
            [2, 6, witness, 4, 2, 4]
        );
        assert_eq!(&raw[RESULT..], &[0, 0]);
    }
    // Force a stored child failure on every pass of the dense face.
    // The final row records the number of attempts, even on refusal.
    for extra in [
        &["bench_ear_exhaust"][..],
        &["bench_ear_exhaust", "bench_edge_order"][..],
    ] {
        let flags = [RETRY, extra].concat();
        let kernel = selected(&lab, layout, &flags);
        let pair = Pair::new(&lab, &src, &jobs, layout);
        let mut e = lab.d.create_command_encoder(&Default::default());
        let out = pair.encode(&lab, &kernel, &mut e, Op::Difference, 4096, None);
        let raw = app::finish(
            &lab.d,
            &lab.q,
            e,
            &[&out.reports, &out.counts, &pair.bindings[8]],
        );
        assert_eq!([raw[20], raw[27], raw[28], raw[53]], [6, 571, 4, 4]);
        assert_eq!(&raw[RESULT..RESULT + 2], &[0, 0]);
        let end = RESULT + 2 + 572 * layout.face_bytes() as usize / 4;
        assert_eq!(&raw[end - 3..end], &[0, 4, 4]);
    }
}

fn selected(lab: &Lab, layout: SplitLayout, flags: &[&str]) -> Kernels {
    let features = [
        &["bench_survivors", "bench_first_only", "bench_paths_only"][..],
        flags,
    ]
    .concat();
    Kernels::with_features(lab, layout, true, 256, &features)
}

#[test]
#[ignore = "strict Metal, cost-based scheduling during single-selection construction"]
fn bands_selected() {
    for (label, flags) in BAND_FLAGS {
        let tag = format!("SELECTED_{label}");
        let options = [RETRY, flags].concat();
        compare_selected(&tag, &options);
    }
}

fn compare_selected(tag: &str, flags: &[&str]) {
    let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    else {
        return;
    };
    let lab = if flags.contains(&"subgroups") {
        subgroup_device()
    } else {
        device()
    };
    let layout = SplitLayout::Wide;
    let shapes = real(Path::new(&root), "teapot", [0.47, 0.043, -0.029]);
    let jobs = [PairJob::new(0, 1, 1, 1)];
    let src = prepare(&lab, &shapes, &jobs);
    let cap = 4096;
    let full = Kernels::new(&lab, layout, true, 256);
    let early = selected(&lab, layout, flags);
    let run = |prune: bool, op: Op, audit: bool| {
        let start = Instant::now();
        let pair = Pair::new(&lab, &src, &jobs, layout);
        let mut e = lab.d.create_command_encoder(&Default::default());
        let output = pair.encode(
            &lab,
            if prune { &early } else { &full },
            &mut e,
            op,
            cap,
            None,
        );
        let raw = app::finish(&lab.d, &lab.q, e, &[&output.reports]);
        let ms = start.elapsed().as_secs_f64() * 1000.;
        assert_eq!(raw[53], 2, "{prune} {op:?} {raw:?}");
        assert_eq!(raw[36], if prune { 2 } else { 1 });
        let evidence = if audit {
            if prune && early.row_masks {
                assert!(uses_masks(&raw));
            }
            let shape = check_output(&lab, &shapes, op, &output, cap, &raw);
            let rows = read(&lab, &[&pair.bindings[8], &pair.bindings[12]]);
            let (faces, sides) = rows.split_at(pair.bindings[8].size() as usize / 4);
            Some((shape, faces.to_vec(), sides.to_vec()))
        } else {
            None
        };
        (ms, raw[48..64].to_vec(), evidence)
    };
    let reference = OPS.map(|op| {
        let (_, want, base) = run(false, op, true);
        let (_, got, trial) = run(true, op, true);
        assert_eq!(got, want);
        let (a, faces, sides) = base.unwrap();
        let (b, selected, labels) = trial.unwrap();
        let positions = |s: &Shape| {
            let mut v = s
                .xyz
                .iter()
                .map(|x| x.map(f32::to_bits))
                .collect::<Vec<_>>();
            v.sort_unstable();
            v
        };
        assert_eq!(positions(&a), positions(&b));
        super::super::survivors::verify(
            &faces,
            &sides,
            &selected,
            layout,
            shapes[0].faces.len(),
            op,
        );
        let stride = layout.face_bytes() as usize / 4;
        for (i, r) in faces.chunks_exact(stride).enumerate() {
            if r[stride - 3] == 1 {
                let p = i * layout.pieces() as usize;
                assert_eq!(sides[p], labels[p], "{op:?} {i}");
            }
        }
        want
    });
    for round in 0..20 {
        for j in 0..8 {
            let i = (j + round) % 8;
            let i = if round < 10 { i } else { 7 - i };
            let prune = i % 2 == 1;
            let (ms, report, _) = run(prune, OPS[i / 2], false);
            assert_eq!(report, reference[i / 2]);
            if round % 10 >= 2 {
                println!("{tag},{prune},{:?},{round},{ms:.6}", OPS[i / 2]);
            }
        }
    }
}

#[test]
#[ignore = "strict Metal, disjoint, nested, coplanar, stale and mixed source components"]
fn early_limits() {
    let lab = device();
    let cube = |l, h| Shape::default().block(l, h, false);
    let a = cube([8.; 3], [10.; 3]);
    let b = cube([8.3125, 8.8125, 9.3125], [11.25, 11.625, 10.875]);
    let extra = a.clone().block([15.; 3], [16.; 3], false);
    let shapes = [
        a,
        b,
        cube([8.25; 3], [8.5; 3]),
        cube([12.; 3], [13.; 3]),
        extra,
    ];
    let jobs = [
        PairJob::new(0, 2, 1, 1),
        PairJob::new(0, 1, 1, 1),
        PairJob::new(0, 3, 1, 1),
        PairJob::new(0, 1, 2, 1),
        PairJob::new(4, 1, 1, 1),
        PairJob::new(0, 0, 1, 1),
        PairJob::new(1, 0, 1, 1),
    ];
    let src = prepare(&lab, &shapes, &jobs);
    for layout in [SplitLayout::Compact, SplitLayout::Wide] {
        let early = Kernels::with_features(
            &lab,
            layout,
            true,
            256,
            &["bench_survivors", "bench_first_only", "bench_paths_only"],
        );
        let dense = Kernels::new(&lab, layout, true, 256);
        let pair = Pair::new(&lab, &src, &jobs, layout);
        for op in OPS {
            let run = |kernels: &Kernels, cap| {
                let mut e = lab.d.create_command_encoder(&Default::default());
                let out = pair.encode(&lab, kernels, &mut e, op, cap, None);
                let reports = app::finish(&lab.d, &lab.q, e, &[&out.reports, &out.counts]);
                (out, reports)
            };
            let (_, original) = run(&dense, 96);
            let (small, short) = run(&early, 1);
            assert_eq!(short[RESULT + 53], 6);
            assert!(short[RESULT * jobs.len()..].iter().all(|&v| v == 0));
            for i in [8, 11, 12] {
                let b = &pair.bindings[i];
                lab.q.write_buffer(b, 0, &vec![0xff; b.size() as usize]);
            }
            let (_, got) = run(&early, 96);
            let (reports, counts) = got.split_at(RESULT * jobs.len());
            for (i, r) in reports.as_chunks::<RESULT>().0.iter().enumerate() {
                assert_ne!(r[36], 1);
                if matches!(i, 1 | 6) {
                    assert_eq!(r[53], 2, "{i} {op:?} {r:?}");
                    assert_eq!(&r[48..64], &original[RESULT * i + 48..][..16]);
                } else {
                    assert_ne!(r[53], 2);
                    assert_eq!(&counts[2 * i..][..2], &[0, 0]);
                }
            }
            // Partial results must never authorize another selection.
            let mut e = lab.d.create_command_encoder(&Default::default());
            let again = pair.encode(&lab, &dense, &mut e, op, 96, Some(&small.reports));
            let rejected = app::finish(&lab.d, &lab.q, e, &[&again.reports, &again.counts]);
            assert!(
                rejected[..RESULT * jobs.len()]
                    .as_chunks::<RESULT>()
                    .0
                    .iter()
                    .all(|r| r[53] != 2)
            );
            assert!(rejected[RESULT * jobs.len()..].iter().all(|&v| v == 0));
        }
    }
}

// Check the attempted geometry on every finished job, even when
// the full link and membership passes would have refused it.
pub(super) fn diagnostics(lab: &Lab, out: &Output, n: u32, cap: u32) -> Vec<MeshCheckReport> {
    let indexed = lab
        .runtime
        .indexed_mesh(&out.positions, &out.indices, &out.counts, n, 3 * cap, cap)
        .unwrap();
    let tests = indexed.validate(Checks::ALL).unwrap();
    let mut e = lab.d.create_command_encoder(&Default::default());
    tests.encode(&mut e);
    app::finish(&lab.d, &lab.q, e, &[tests.reports()])
        .as_chunks::<26>()
        .0
        .iter()
        .map(|r| MeshCheckReport::from_bytes(bytemuck::cast_slice(r)).unwrap())
        .collect()
}

#[test]
#[ignore = "strict Metal, selective construction and final mesh checks for every attempted placement"]
fn early_batches() {
    selected_batches("EARLY_BATCH", &[]);
}

#[test]
#[ignore = "strict Metal, ear clipping quality and contact outcomes at each placement"]
fn ear_batches() {
    selected_batches("EAR_PRIORITY_BATCH", &["bench_cell_ears"]);
}

#[test]
#[ignore = "strict Metal, score the remaining quadrilateral across the corpus"]
fn ear_quad_batches() {
    selected_batches("EAR_QUAD_BATCH", &["bench_cell_ears", "bench_ear_both"]);
}

const RETRY: &[&str] = &["bench_cell_ears", "bench_ear_both", "bench_ear_retry"];

#[test]
#[ignore = "strict Metal, retry stored-coordinate failures in the original order"]
fn ear_recovery() {
    compare_selected("EARLY_RETRY", RETRY);
}

#[test]
#[ignore = "strict Metal, check recovery at each precision refusal"]
fn ear_recovery_batches() {
    selected_batches("EAR_RETRY_BATCH", RETRY);
}

fn selected_batches(tag: &str, flags: &[&str]) {
    use super::super::super::super::differences::{corpus_cases, for_batches};
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let cases = corpus_cases();
    let lab = device();
    for layout in [SplitLayout::Compact, SplitLayout::Wide] {
        let early = selected(&lab, layout, flags);
        let original = flags
            .contains(&"bench_ear_retry")
            .then(|| selected(&lab, layout, &[]));
        let full = Kernels::new(&lab, layout, true, 256);
        let mut summary = [[0u32; 10]; 4];
        let stride = layout.face_bytes() as usize / 4;
        for_batches(&cases, |id, chunk, boxes, shapes, jobs| {
            let mut src = prepare(&lab, &shapes, &jobs);
            src.candidates = chunk.iter().map(|c| c.2).max().unwrap();
            let cap = src.slots + 4096;
            let dense = Pair::new(&lab, &src, &jobs, layout);
            let test = Pair::new(&lab, &src, &jobs, layout);
            let mut saved = None;
            for (k, op) in OPS.into_iter().enumerate() {
                let control = original.as_ref().map(|kernel| {
                    let mut e = lab.d.create_command_encoder(&Default::default());
                    let c = test.encode(&lab, kernel, &mut e, op, cap, None);
                    app::finish(&lab.d, &lab.q, e, &[&c.reports])
                });
                let mut e = lab.d.create_command_encoder(&Default::default());
                let a = dense.encode(&lab, &full, &mut e, op, cap, saved.as_ref());
                let b = test.encode(&lab, &early, &mut e, op, cap, None);
                let raw = app::finish(&lab.d, &lab.q, e, &[&a.reports, &b.reports, &b.counts]);
                if k == 0 {
                    saved = Some(a.reports.clone());
                }
                let (prior, rest) = raw.split_at(RESULT * jobs.len());
                let (output, counts) = rest.split_at(RESULT * jobs.len());
                let baseline = diagnostics(&lab, &a, dense.count, cap);
                let check = diagnostics(&lab, &b, test.count, cap);
                let faces = read(&lab, &[&dense.bindings[8]]);
                let sides = read(&lab, &[&dense.bindings[12]]);
                let chosen = read(&lab, &[&test.bindings[8]]);
                let votes = read(&lab, &[&test.bindings[12]]);
                let left = read(&lab, &[&a.positions]);
                let right = read(&lab, &[&b.positions]);
                for (i, r) in output.as_chunks::<RESULT>().0.iter().enumerate() {
                    let d = &prior[i * RESULT..][..RESULT];
                    assert_eq!(&r[..4], &jobs[i].words());
                    assert_ne!(r[36], 1);
                    let ok = r[53] == 2;
                    let admitted = d[53] == 2;
                    if let Some(previous) = &control {
                        let prior = &previous[RESULT * i..][..RESULT];
                        assert_eq!(&prior[..4], &jobs[i].words());
                        if admitted {
                            assert_eq!(ok, prior[53] == 2, "{layout:?} {op:?} {}", chunk[i].0);
                        }
                    }
                    if layout == SplitLayout::Wide
                        && chunk[i].0 == "holder,grille,3,y"
                        && matches!(op, Op::Union | Op::ReverseDifference)
                    {
                        assert!(admitted);
                        if flags.contains(&"bench_cell_ears") && !flags.contains(&"bench_ear_retry")
                        {
                            assert!(!ok);
                            assert_eq!([r[20], r[27], r[28]], [6, 1020, 4]);
                        } else {
                            assert!(ok);
                        }
                    }
                    let stats = &mut summary[k];
                    stats[usize::from(ok) + 2 * usize::from(admitted)] += 1;
                    if !ok {
                        if admitted {
                            println!(
                                "EARLY_REFUSAL,{tag},{layout:?},{id},{op:?},{i},{},{},{},{},{}",
                                r[20], r[27], r[28], r[53], chunk[i].0
                            );
                        }
                        assert_eq!(&counts[i * 2..][..2], &[0, 0]);
                        continue;
                    }
                    let quality = check[i];
                    assert_eq!(&counts[i * 2..][..2], &[r[56], r[55]]);
                    assert_eq!((quality.vertices, quality.faces), (r[56], r[55]));
                    stats[4] += u32::from(quality.passed().contains(Checks::ALL));
                    stats[5] += u32::from(quality.failed.intersects(Checks::SOLID));
                    stats[6] += u32::from(quality.failed.intersects(Checks::QUALITY));
                    stats[7] += u32::from(quality.unresolved != Checks::empty());
                    if !admitted {
                        stats[8] += u32::from(quality.passed().contains(Checks::ALL));
                        println!(
                            "EARLY_EXTRA,{layout:?},{id},{op:?},{i},{:?},{:?}",
                            quality.failed, quality.unresolved
                        );
                        continue;
                    }
                    if (baseline[i].passed().bits() & !quality.passed().bits()) != 0 {
                        stats[9] += 1;
                        println!(
                            "EARLY_REGRESSION,{layout:?},{id},{op:?},{i},{:?},{:?}",
                            baseline[i], quality
                        );
                    }
                    assert_eq!(&r[48..64], &d[48..64], "{layout:?} {id} {op:?} {i}");
                    let first = d[37] as usize;
                    let end = first + (d[38] + d[39]) as usize;
                    let range = first * stride..end * stride;
                    super::super::survivors::verify(
                        &faces[range.clone()],
                        &sides[first * layout.pieces() as usize..],
                        &chosen[range],
                        layout,
                        d[38] as usize,
                        op,
                    );
                    for j in first..end {
                        if faces[(j + 1) * stride - 3] == 1 {
                            let v = j * layout.pieces() as usize;
                            assert_eq!(sides[v], votes[v], "{layout:?} {id} {op:?} {i} row {j}");
                        }
                    }
                    let positions = |data: &[u32]| {
                        let mut pts = data[12 * i * cap as usize..][..4 * r[56] as usize]
                            .as_chunks::<4>()
                            .0
                            .to_vec();
                        pts.sort_unstable();
                        pts
                    };
                    assert!(
                        positions(&left) == positions(&right),
                        "{layout:?} {id} {op:?} {i}"
                    );
                }
            }
            println!("{tag},{layout:?},{id},{boxes},{summary:?}");
        });
        for s in summary {
            // Refuse any loss of a previously positive verdict.
            // Some outputs fail the separate frame quality test.
            assert!(s[3] >= 32);
            assert_eq!([s[5], s[7], s[9]], [0, 0, 0], "{layout:?} {s:?}");
        }
    }
}

#[test]
#[ignore = "strict Metal, convert segment endpoints before directed cell selection"]
fn endpoint_selection() {
    for (tag, extra) in [
        ("FACE", &[][..]),
        ("ROUND", &["bench_cache_rounding"][..]),
        (
            "PROJECT",
            &["bench_cache_rounding", "bench_cache_projection"][..],
        ),
    ] {
        let flags = [RETRY, &["subgroups"][..], extra].concat();
        compare_selected(&format!("EARLY_CACHE_{tag}"), &flags);
    }
}

#[test]
#[ignore = "strict Metal, finer masks for one early selection"]
fn row_mask_selection() {
    for (tag, extra) in [("RANGES", &[][..]), ("MASKS", &["fine_cut_ranges"][..])] {
        let flags = [RETRY, &["subgroups"][..], extra].concat();
        compare_selected(&format!("EARLY_ROW_{tag}"), &flags);
    }
}

// Capture only live words, including the intermediate donor rows
// while this operation owns them. A consumed pair cannot select again.
fn selection_record(
    lab: &Lab,
    pair: &Pair,
    k: &Kernels,
    layout: SplitLayout,
    op: Op,
    cap: u32,
) -> (Vec<u32>, usize, usize) {
    let mut e = lab.d.create_command_encoder(&Default::default());
    let output = pair.encode(lab, k, &mut e, op, cap, None);
    let raw = app::finish(&lab.d, &lab.q, e, &[&output.reports, &output.counts]);
    let jobs = pair.count as usize;
    let (reports, counts) = raw.split_at(RESULT * jobs);
    let mut data = raw.clone();
    let rows = read(lab, &[&pair.bindings[8]]);
    let sides = read(lab, &[&pair.bindings[12]]);
    let positions = read(lab, &[&output.positions]);
    let indices = read(lab, &[&output.indices]);
    let origins = read(lab, &[&output.origins]);
    let stride = layout.face_bytes() as usize / 4;
    let first_piece = 8 * layout.corners() as usize;
    let mut total = 0;
    let mut repaired = 0;
    for (i, r) in reports.as_chunks::<RESULT>().0.iter().enumerate() {
        assert_ne!(r[36], 1);
        let count = &counts[2 * i..][..2];
        if r[53] != 2 {
            assert_eq!(count, [0, 0]);
            continue;
        }
        assert_eq!(count, [r[56], r[55]]);
        total += 1;
        let base = i * cap as usize;
        data.extend_from_slice(&positions[12 * base..][..4 * r[56] as usize]);
        data.extend_from_slice(&indices[3 * base..][..3 * r[55] as usize]);
        data.extend_from_slice(&origins[base..][..r[55] as usize]);
        let slots = rows.len() / stride / jobs;
        assert_eq!(r[20], 0x53454c31);
        assert_eq!(r[21] as usize, i * slots);
        assert_eq!(r[22] as usize, slots);
        let n = (r[23] + r[24]) as usize;
        assert!((1..=slots).contains(&n));
        for f in i * slots..i * slots + n {
            let row = &rows[stride * f..][..stride];
            let v = row[stride - 4] as usize;
            let p = row[stride - 3] as usize;
            assert_eq!(row[stride - 2], 1);
            // Three nonzero weights exclude corners and source edges.
            if row[stride - 1] >> 6 == 1
                && row[..8 * v]
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .any(|c| c[4..7].iter().all(|&x| f32::from_bits(x) != 0.))
            {
                repaired += 1;
            }
            data.extend_from_slice(&row[stride - 4..]);
            data.extend_from_slice(&row[..8 * v]);
            data.extend_from_slice(&row[first_piece..][..4 * p]);
            if k.row_sides {
                assert_eq!((sides[f] >> 2) as usize, if k.row_sizes { p } else { 0 });
                data.extend(std::iter::repeat_n(sides[f] & 3, p));
            } else {
                data.extend_from_slice(&sides[f * layout.pieces() as usize..][..p]);
            }
        }
    }
    (data, total, repaired)
}

fn compare_selection_rows(tag: &str, variants: &[&[&str]]) {
    use super::super::super::super::differences::{corpus_cases, for_batches};
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let cases = corpus_cases();
    let lab = if variants.iter().any(|f| f.contains(&"subgroups")) {
        subgroup_device()
    } else {
        device()
    };
    for layout in [SplitLayout::Compact, SplitLayout::Wide] {
        let tracing = variants.iter().all(|f| f.contains(&"bench_ear_witness"));
        let flags = if tracing {
            [RETRY, &["bench_ear_witness"]].concat()
        } else {
            RETRY.to_vec()
        };
        let control = selected(&lab, layout, &flags);
        let mut repairs = 0;
        let tests = variants
            .iter()
            .map(|flags| selected(&lab, layout, &[RETRY, *flags].concat()))
            .collect::<Vec<_>>();
        let mut totals = [0usize; 4];
        for_batches(&cases, |id, chunk, boxes, shapes, jobs| {
            let mut src = prepare(&lab, &shapes, &jobs);
            src.candidates = chunk.iter().map(|c| c.2).max().unwrap();
            let cap = src.slots + 4096;
            let a = Pair::new(&lab, &src, &jobs, layout);
            let b = Pair::new(&lab, &src, &jobs, layout);
            let short = tests
                .iter()
                .any(|k| k.row_sides)
                .then(|| Pair::allocate(&lab, &src, &jobs, layout, true));
            for op in OPS {
                let (expected, count, fixed) =
                    selection_record(&lab, &a, &control, layout, op, cap);
                if !boxes {
                    repairs += fixed;
                }
                let slot = 2 * usize::from(boxes);
                totals[slot] += count;
                totals[slot + 1] += jobs.len() - count;
                for (j, test) in tests.iter().enumerate() {
                    let (got, _, matched) = selection_record(
                        &lab,
                        if test.row_sides {
                            short.as_ref().unwrap()
                        } else {
                            &b
                        },
                        test,
                        layout,
                        op,
                        cap,
                    );
                    assert_eq!(fixed, matched);
                    if expected != got {
                        let word = expected.iter().zip(&got).position(|(a, b)| a != b);
                        panic!("{tag} {layout:?} {id} {op:?} variant {j} word {word:?}");
                    }
                }
            }
        });
        if tracing {
            println!("SELECT_REPAIRS,{layout:?},{repairs}");
            assert!(repairs > 0);
        }
        println!("SELECT_MATCH,{tag},{layout:?},{totals:?}");
    }
}

#[test]
#[ignore = "strict Metal, delay interior ranks until repair or an original-order retry"]
fn boundary_selection() {
    for (tag, extra) in [
        ("ALL", &[][..]),
        ("EDGE", &["bench_edge_order"][..]),
        ("ROUND", &["bench_edge_order", "bench_cache_rounding"][..]),
        (
            "MASK",
            &[
                "bench_edge_order",
                "bench_cache_rounding",
                "fine_cut_ranges",
            ][..],
        ),
    ] {
        let flags = [RETRY, &["subgroups"][..], extra].concat();
        compare_selected(&format!("EARLY_SORT_{tag}"), &flags);
    }
}

#[test]
#[ignore = "strict Metal, same selected meshes, interpolation and partial-split refusals"]
fn boundary_batches() {
    compare_selection_rows(
        "boundary",
        &[
            &["bench_edge_order", "bench_edge_audit"],
            &["bench_edge_order"],
            &[
                "subgroups",
                "bench_edge_order",
                "bench_cache_rounding",
                "fine_cut_ranges",
                "bench_cache_audit",
            ],
            &[
                "subgroups",
                "bench_edge_order",
                "bench_cache_rounding",
                "fine_cut_ranges",
            ],
        ],
    );
}

#[test]
#[ignore = "strict Metal, require successful first repairs on rows with interior nodes"]
fn boundary_repairs() {
    compare_selection_rows("repairs", &[&["bench_ear_witness", "bench_edge_order"]]);
}

#[test]
#[ignore = "strict Metal, allocate only the scratch needed by a single selection"]
fn row_side_cost() {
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
    let cap = 4096;
    let opts = [
        RETRY,
        &[
            "subgroups",
            "bench_edge_order",
            "bench_cache_rounding",
            "fine_cut_ranges",
        ],
    ]
    .concat();
    let settings = [
        opts.as_slice(),
        &[&opts[..], &["bench_row_sides"]].concat(),
        &[&opts[..], &["bench_row_sides", "bench_row_sizes"]].concat(),
    ];
    let kernels = settings.map(|s| selected(&lab, layout, s));
    let pairs = [false, true].map(|slim| Pair::allocate(&lab, &src, &jobs, layout, slim));
    for (j, pair) in pairs.iter().enumerate() {
        let bytes = pair.bindings[6..]
            .iter()
            .map(wgpu::Buffer::size)
            .sum::<u64>();
        println!("SELECT_MEMORY,{j},{bytes}");
    }
    for op in OPS {
        let expected = selection_record(&lab, &pairs[0], &kernels[0], layout, op, cap);
        assert_eq!(expected.1, 1);
        for p in &pairs {
            for k in &kernels[1..] {
                assert!(expected == selection_record(&lab, p, k, layout, op, cap));
            }
        }
    }
    // The reuse column retains allocation only. Each operation
    // recomputes candidates, intersections and cut cells from scratch.
    for op in OPS {
        let reference = selection_record(&lab, &pairs[0], &kernels[0], layout, op, cap).0;
        // After two warmups, exercise all 7 starts at each of the 6 strides.
        for turn in 0..44 {
            // Vary the preceding allocation as well as the starting
            // point. All six nonzero strides permute seven variants.
            for j in 0..7 {
                let step = 1 + turn % 6;
                let i = (j * step + turn) % 7;
                let tag = [
                    "old",
                    "row",
                    "slim",
                    "size",
                    "reuse",
                    "reuse_slim",
                    "reuse_size",
                ][i];
                let slim = matches!(i, 2 | 3 | 5 | 6);
                let k = &kernels[[0, 1, 1, 2, 0, 1, 2][i]];
                let start = Instant::now();
                let new;
                let p = if i < 4 {
                    new = Pair::allocate(&lab, &src, &jobs, layout, slim);
                    &new
                } else {
                    &pairs[usize::from(slim)]
                };
                let mut e = lab.d.create_command_encoder(&Default::default());
                let output = p.encode(&lab, k, &mut e, op, cap, None);
                let raw = app::finish(&lab.d, &lab.q, e, &[&output.reports]);
                let ms = start.elapsed().as_secs_f64() * 1000.;
                assert_eq!(raw, reference[..RESULT]);
                if turn >= 2 {
                    println!("SIDE_TIME,{op:?},{tag},{turn},{ms:.6}");
                }
            }
        }
    }
}

#[test]
#[ignore = "strict Metal, live donor and output parity with one side per row"]
fn row_side_batches() {
    compare_selection_rows(
        "sides",
        &[
            &["bench_row_sides"],
            &["bench_row_sides", "bench_row_sizes"],
            &[
                "subgroups",
                "bench_row_sides",
                "bench_row_sizes",
                "bench_edge_order",
                "bench_cache_rounding",
                "fine_cut_ranges",
            ],
        ],
    );
}

#[test]
#[ignore = "strict Metal, short scratch fails only its last source slot"]
fn row_side_limits() {
    let lab = device();
    let shapes = [
        Shape::default().block([8.; 3], [10.; 3], false),
        Shape::default().block([8.3125, 8.8125, 9.3125], [11.25, 11.625, 10.875], false),
    ];
    let jobs = [PairJob::new(0, 1, 1, 1), PairJob::new(1, 0, 1, 1)];
    let src = prepare(&lab, &shapes, &jobs);
    for layout in [SplitLayout::Compact, SplitLayout::Wide] {
        for extra in [
            &["bench_row_sides"][..],
            &["bench_row_sides", "bench_row_sizes"][..],
        ] {
            let flags = [RETRY, extra].concat();
            let k = selected(&lab, layout, &flags);
            let mut pair = Pair::allocate(&lab, &src, &jobs, layout, true);
            let run = |pair: &Pair| {
                for b in &pair.bindings[11..=12] {
                    lab.q.write_buffer(b, 0, &vec![0xff; b.size() as usize]);
                }
                let mut e = lab.d.create_command_encoder(&Default::default());
                let out = pair.encode(&lab, &k, &mut e, Op::Difference, 96, None);
                app::finish(&lab.d, &lab.q, e, &[&out.reports, &out.counts])
            };
            let reference = run(&pair);
            for j in [0, RESULT] {
                assert_eq!(reference[j + 53], 2);
            }
            let n = reference[RESULT + 21] + reference[RESULT + 23] + reference[RESULT + 24];
            let live = (reference[23] + reference[24]) as usize;
            let prefix = read(&lab, &[&pair.bindings[12]])[..live].to_vec();
            // Isolate the selector from the earlier scratch checks.
            // Only in this guard test, synthesize the internal handoff.
            let select_again = |pair: &Pair, tag: Option<u32>| {
                let mut prior = reference[..2 * RESULT].to_vec();
                for j in [0, RESULT] {
                    assert_eq!(prior[j + 46], 0);
                    assert_eq!(prior[j + 36], 2);
                    if let Some(tag) = tag {
                        prior[j + 36] = 1;
                        prior[j + 46] = tag;
                    }
                }
                let prior = app::storage(&lab.d, "test-only classified rows", &prior);
                let mut e = lab.d.create_command_encoder(&Default::default());
                let out = pair.encode(&lab, &k, &mut e, Op::Difference, 96, Some(&prior));
                app::finish(&lab.d, &lab.q, e, &[&out.reports, &out.counts])
            };
            assert_eq!(select_again(&pair, None)[2 * RESULT..], [0; 4]);
            let tag = if k.row_sizes { 0x53495a03 } else { 0x53494403 };
            assert_eq!(
                &select_again(&pair, Some(tag))[2 * RESULT..],
                &reference[2 * RESULT..]
            );
            for bad in [0, tag ^ 1, tag ^ 0x1e00] {
                assert_eq!(select_again(&pair, Some(bad))[2 * RESULT..], [0; 4]);
            }
            for (slot, words) in [(11, 6), (12, 1)] {
                pair.bindings[slot] = buffer(&lab, 4 * u64::from(words * n - 1));
                if slot == 12 {
                    lab.q
                        .write_buffer(&pair.bindings[slot], 0, bytemuck::cast_slice(&prefix));
                    let rejected = select_again(&pair, Some(tag));
                    assert_eq!(rejected[2 * RESULT..][..2], reference[2 * RESULT..][..2]);
                    assert_eq!(rejected[RESULT + 53], 7);
                    assert_eq!(rejected[2 * RESULT + 2..], [0, 0]);
                }
                let bad = run(&pair);
                assert_eq!(read(&lab, &[&pair.bindings[12]])[..live], prefix);
                for (j, factor) in [(11, 6), (12, 1)] {
                    let words = read(&lab, &[&pair.bindings[j]]);
                    assert!(words[factor * live..].iter().all(|&word| word == u32::MAX));
                }
                assert_eq!(bad[..RESULT], reference[..RESULT]);
                assert_eq!(bad[2 * RESULT..][..2], reference[2 * RESULT..][..2]);
                assert_eq!(bad[RESULT + 20], 0x53454c31);
                assert_eq!(bad[RESULT + 53], 4);
                assert_eq!(bad[2 * RESULT + 2..], [0, 0]);
                pair.bindings[slot] = buffer(&lab, 4 * u64::from(words * n));
                assert_eq!(run(&pair), reference);
            }
        }
    }
}
