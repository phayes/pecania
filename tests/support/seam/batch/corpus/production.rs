//! Public Rust dispatch, including automatic selection and staged fallback.
use super::*;

use crate::booleans::one::{options, reports, upload};

#[test]
#[ignore = "strict Metal, cell reference against complete Fast on all four selections"]
fn cell_batches() {
    check_batches(Strategy::Cells);
}

#[test]
#[ignore = "strict Metal, production boundary construction against complete Fast on the corpus"]
fn production_batches() {
    check_batches(Strategy::Donors);
}

#[test]
#[ignore = "strict Metal, geometry-only selection and deferred projection quality"]
fn geometry_batches() {
    check_batches(Strategy::Geometry);
}

// Replay the portable batch where a validation row once failed to decode.
// Separately recapture the complete wide corpus, including thin children.
#[test]
#[ignore = "strict Metal, repeated validation and recapture of direct results"]
fn boundary_replay() {
    use super::super::super::super::differences::{corpus_cases, for_batches};
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let cases = corpus_cases();
    assert_eq!(cases.len(), 134);
    for (layout, rounds) in [(SplitLayout::Compact, 8), (SplitLayout::Wide, 1)] {
        let wide = layout == SplitLayout::Wide;
        let lab = if wide { subgroup_device() } else { device() };
        let mut captured = [[0u32; 2]; 2];
        let mut baseline = [0; 3];
        let mut lost = 0;
        for_batches(&cases, |batch, chunk, boxes, shapes, jobs| {
            if boxes || (!wide && batch != 4) {
                return;
            }
            let src = prepare(&lab, &shapes, &jobs);
            let input = upload(&lab, &jobs);
            let count = jobs.len();
            let candidates = chunk.iter().map(|c| c.2).max().unwrap();
            let cuts = || {
                src.solid
                    .intersections(&input, count as u32, candidates)
                    .unwrap()
            };
            let cap = src.slots + 4096;
            let slots = src.slots + extra_rows(layout);
            let pair = (!wide).then(|| {
                let mut e = lab.d.create_command_encoder(&Default::default());
                let pair = cuts().encode_pair(&mut e, slots, options(layout)).unwrap();
                lab.q.submit([e.finish()]);
                pair
            });
            for op in OPS {
                let mut first = None;
                for attempt in 0..rounds {
                    let mut e = lab.d.create_command_encoder(&Default::default());
                    let a = if let Some(pair) = &pair {
                        pair.construct(op, cap).unwrap().encode(&mut e)
                    } else {
                        cuts()
                            .benchmark_cells(&mut e, src.slots, options(layout), op, cap)
                            .unwrap()
                            .into_mesh()
                    };
                    let b = cuts()
                        .encode_one(&mut e, slots, options(layout), op, cap)
                        .unwrap()
                        .into_mesh();
                    let old = a.validate(Checks::ALL).unwrap();
                    let new = b.validate(Checks::ALL).unwrap();
                    old.encode(&mut e);
                    new.encode(&mut e);
                    let mut buffers = vec![a.reports(), b.reports(), old.reports(), new.reports()];
                    let solids = wide.then(|| {
                        [
                            a.prepare_geometry()
                                .unwrap()
                                .validate_solid()
                                .unwrap()
                                .encode(&mut e),
                            b.prepare_geometry()
                                .unwrap()
                                .validate_solid()
                                .unwrap()
                                .encode(&mut e),
                        ]
                    });
                    if let Some([baseline, direct]) = &solids {
                        buffers.extend([baseline.reports(), direct.reports()]);
                    }
                    let raw = app::finish(&lab.d, &lab.q, e, &buffers);
                    let (both, rest) = raw.split_at(32 * count);
                    let (checks, captures) = rest.split_at(52 * count);
                    let flags: Vec<_> = checks.as_chunks::<26>().0.iter().enumerate().map(|(i, r)| {
                        MeshCheckReport::from_bytes(bytemuck::cast_slice(r))
                            .unwrap_or_else(|| panic!("bad {layout:?} batch={batch} {op:?} attempt={attempt} row={i} {r:?}"))
                            .passed()
                    }).collect();
                    assert_eq!(flags.len(), 2 * count);
                    let snapshot = (both.to_vec(), flags.clone());
                    assert_eq!(first.get_or_insert_with(|| snapshot.clone()), &snapshot);
                    let results = reports(both, layout);
                    let solids = reports(captures, layout);
                    for i in 0..count {
                        assert_eq!(results[count + i].status, Status::Indexed);
                        let current = flags[count + i];
                        assert!(current.contains(Checks::SOLID));
                        assert!(current.contains(flags[i]));
                        if wide {
                            baseline[0] += u32::from(results[i].status == Status::Indexed);
                            baseline[1] += u32::from(flags[i].contains(Checks::ALL));
                            baseline[2] += u32::from(solids[i].status == Status::Valid);
                        }
                        let certified = wide && solids[count + i].status == Status::Valid;
                        if wide && !certified {
                            let row = &solids[count + i];
                            // The mesh was built but the thin frame could
                            // not be captured for further projections.
                            assert_eq!((row.build, row.solid), (1, 4), "{row:?}");
                        }
                        captured[usize::from(current.contains(Checks::QUALITY))]
                            [usize::from(certified)] += 1;
                        if wide && solids[i].status == Status::Valid && !certified {
                            lost += 1;
                            println!(
                                "BOUNDARY_RECAPTURE_LOST,{}, {op:?}, {:?}",
                                chunk[i].0,
                                solids[count + i]
                            );
                        }
                    }
                }
            }
        });
        println!("BOUNDARY_RECAPTURE,{layout:?},{rounds},{baseline:?},{captured:?},{lost}");
        assert_eq!(lost, 0);
        if wide {
            assert_eq!(baseline, [452, 286, 286]);
            assert_eq!(captured, [[217, 0], [0, 319]]);
        } else {
            assert_eq!(captured.iter().flatten().sum::<u32>(), 8 * 8 * 4);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Strategy {
    Cells,
    Donors,
    Geometry,
}

// The independent ring study found peak page counts of 98 and 63.
// Allow enough spare rows in the coverage tests. Matched timing needs none.
pub(super) fn extra_rows(layout: SplitLayout) -> u32 {
    match layout {
        SplitLayout::Compact => 100,
        SplitLayout::Wide => 64,
    }
}

fn check_batches(method: Strategy) {
    let boundary = method != Strategy::Cells;
    use super::super::super::super::differences::{corpus_cases, for_batches};
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let cases = corpus_cases();
    assert_eq!(cases.len(), 134);
    for groups in [false, true] {
        let lab = if groups { subgroup_device() } else { device() };
        for layout in [SplitLayout::Compact, SplitLayout::Wide] {
            let mut totals = [0u32; 3];
            let mut direct = [0u32; 2];
            let mut extras = 0u32;
            let mut deferred = 0u32;
            let mut sparse = 0u32;
            let mut teams = 0usize;
            let mut spilled_rows = 0usize;
            for_batches(&cases, |batch, chunk, boxes, shapes, jobs| {
                let src = prepare(&lab, &shapes, &jobs);
                let input = upload(&lab, &jobs);
                let candidates = chunk.iter().map(|c| c.2).max().unwrap();
                let cuts = || {
                    src.solid
                        .intersections(&input, jobs.len() as u32, candidates)
                        .unwrap()
                };
                let cap = src.slots + 4096;
                let slots = src.slots + if boundary { extra_rows(layout) } else { 0 };
                let mut e = lab.d.create_command_encoder(&Default::default());
                let pair = cuts().encode_pair(&mut e, slots, options(layout)).unwrap();
                lab.q.submit([e.finish()]);
                for op in OPS {
                    let mut e = lab.d.create_command_encoder(&Default::default());
                    let a = pair.construct(op, cap).unwrap().encode(&mut e);
                    let (b, rows, fused) = if method == Strategy::Geometry {
                        cuts()
                            .benchmark_geometry(&mut e, slots, options(layout), op, cap)
                            .unwrap()
                    } else {
                        let result = if boundary {
                            cuts().encode_one(&mut e, slots, options(layout), op, cap)
                        } else {
                            cuts().benchmark_cells(&mut e, src.slots, options(layout), op, cap)
                        }
                        .unwrap();
                        let rows = result.faces().clone();
                        let fused = result.is_single_dispatch();
                        (result.into_mesh(), rows, fused)
                    };
                    assert!(fused);
                    let old = a.validate(Checks::ALL).unwrap();
                    let new = b.validate(Checks::ALL).unwrap();
                    old.encode(&mut e);
                    new.encode(&mut e);
                    let raw = app::finish(
                        &lab.d,
                        &lab.q,
                        e,
                        &[a.reports(), b.reports(), old.reports(), new.reports()],
                    );
                    let (both, checks) = raw.split_at(32 * jobs.len());
                    let (full, one) = both.split_at(16 * jobs.len());
                    let reference = reports(full, layout);
                    let flags = checks
                        .as_chunks::<26>()
                        .0
                        .iter()
                        .enumerate()
                        .map(|(i,r)| {
                            MeshCheckReport::from_bytes(bytemuck::cast_slice(r))
                                .unwrap_or_else(||panic!("invalid validation report for {method:?} {layout:?} subgroups={groups} batch={batch} {op:?} row={i} {r:?}"))
                        })
                        .collect::<Vec<_>>();
                    let xyz = read(&lab, &[b.positions()]);
                    let triangles = read(&lab, &[b.triangles()]);
                    let ids = read(&lab, &[b.origins()]);
                    let faces = read(&lab, &[&rows]);
                    for (i, r) in reports(one, layout).iter().enumerate() {
                        // Track oversized rows separately from the two
                        // precision refusals. The exact pool replay audits
                        // both sides of every wide overflow face.
                        let tag = &chunk[i].0;
                        let extra = boundary
                            && reference[i].status == Status::NoPair
                            && r.status == Status::Indexed;
                        let start = i * cap as usize;
                        let origins = &ids[start..][..r.faces as usize];
                        let spill = boundary
                            && r.status == Status::Indexed
                            && origins
                                .iter()
                                .any(|&id| mopmesh::workgroup::BooleanOrigin(id).page() != 0);
                        if spill {
                            assert!(extra);
                            assert!(
                                origins
                                    .iter()
                                    .all(|id| mopmesh::workgroup::BooleanOrigin(*id).source_face()
                                        < r.source_faces.iter().sum::<u32>())
                            );
                            sparse += 1;
                        } else if extra {
                            assert!(
                                matches!(tag.as_str(), "teapot,blub,3,x" | "teapot,blub,3,y"),
                                "{tag} {op:?}"
                            );
                            extras += 1;
                        } else {
                            assert_eq!(
                                &full[i * 16..i * 16 + 16],
                                &one[i * 16..i * 16 + 16],
                                "{method:?} {layout:?} {groups} {tag} {op:?}"
                            );
                        }
                        if r.status != Status::Indexed {
                            assert!(!boxes);
                            continue;
                        }
                        let status = flags[i + jobs.len()].passed();
                        assert!(status.contains(Checks::SOLID));
                        assert!(status.contains(flags[i].passed()));
                        let shape = Shape {
                            xyz: xyz[12 * start..][..4 * r.vertices as usize]
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .map(|p| p.map(f32::from_bits))
                                .collect(),
                            faces: triangles[3 * start..][..3 * r.faces as usize]
                                .as_chunks::<3>()
                                .0
                                .to_vec(),
                        };
                        let offset = r.source_base as usize * layout.face_bytes() as usize / 4;
                        let weights = super::recovery::history::weights(
                            layout,
                            &faces[offset..][..slots as usize * layout.face_bytes() as usize / 4],
                            origins,
                            &shape,
                        );
                        if boundary {
                            if spill {
                                let stride = layout.face_bytes() as usize / 4;
                                for row in faces[offset..]
                                    .chunks_exact(stride)
                                    .take(r.source_faces.iter().sum::<u32>() as usize)
                                {
                                    if row[stride - 2] == 0x53504c31 {
                                        spilled_rows += 1;
                                        teams += usize::from(row[stride - 1] == 32);
                                    }
                                }
                            }
                            let marker = faces[offset + layout.face_bytes() as usize / 4 - 1];
                            let selected = marker == crate::booleans::one::DIRECT_BOUNDARY;
                            assert!(!extra || selected);
                            direct[usize::from(boxes)] += u32::from(selected);
                            if selected && !status.contains(Checks::QUALITY) {
                                deferred += 1;
                            }
                        }
                        if method == Strategy::Donors {
                            let [a, b] = &chunk[i].1;
                            let _ = crate::chain::transfer_indexed(
                                &shape,
                                op,
                                (origins, &weights),
                                a,
                                &crate::chain::styles(a, 0),
                                b,
                                1,
                            );
                            for w in weights.iter().flatten() {
                                assert!(w.iter().all(|x| x.is_finite() && *x >= 0.));
                                assert!((w.iter().sum::<f64>() - 1.).abs() < 1e-5);
                            }
                        }
                        if boxes {
                            totals[2] += 1;
                            continue;
                        }
                        totals[0] += 1;
                        totals[1] += u32::from(status.contains(Checks::ALL));
                        let inputs = &chunk[i].1;
                        let audit = if extra && !spill {
                            let report =
                                sat::audit::audit_every_face(&inputs[0], &inputs[1], &shape, op)
                                    .unwrap();
                            assert_eq!(report.sampled_faces, report.total_faces);
                            assert_eq!(report.ambiguous, 0, "{tag} {op:?}");
                            assert_eq!(report.probes, 2 * report.total_faces);
                            assert_eq!(report.near_probes, report.probes);
                            println!(
                                "BOUNDARY_EXTRA,{method:?},{layout:?},{groups},{tag},{op:?},{},{},{},{},{},{},{},{},{},{}",
                                r.vertices,
                                r.faces,
                                report.thin,
                                report.components,
                                report.genus,
                                report.probes,
                                report.missed,
                                report.near_probes,
                                report.near_missed,
                                report.ambiguous
                            );
                            report
                        } else {
                            sat::audit::audit(&inputs[0], &inputs[1], &shape, op).unwrap()
                        };
                        if spill {
                            println!(
                                "SPARSE_RESULT,{method:?},{layout:?},{groups},{tag},{op:?},{},{},{},{},{},{},{}",
                                r.vertices,
                                r.faces,
                                audit.thin,
                                audit.probes,
                                audit.missed,
                                audit.near_probes,
                                audit.near_missed
                            );
                        }
                        assert!(audit.agrees_at_far_samples(), "{tag} {op:?} {audit:?}");
                    }
                }
                println!("PRODUCTION_PROGRESS,{groups},{layout:?},{batch},{totals:?}");
            });
            assert_eq!(
                totals[0] - extras - sparse,
                if layout == SplitLayout::Compact {
                    364
                } else {
                    452
                }
            );
            assert_eq!(totals[2], 128);
            if boundary {
                println!(
                    "BOUNDARY_TOTAL,{method:?},{groups},{layout:?},{totals:?},{direct:?},{extras},{deferred},{sparse}"
                );
                println!("BOUNDARY_TEAMS,{method:?},{groups},{layout:?},{teams},{spilled_rows}");
                assert_eq!(
                    spilled_rows,
                    if layout == SplitLayout::Wide {
                        160
                    } else {
                        420
                    }
                );
                assert_eq!(teams > 0, groups);
                assert_eq!(direct[1], 128);
                // Separate coverage of the old successes from results
                // accepted only after selecting the retained boundary.
                // Matched direct results, precision recoveries, deferred
                // frames, spill recoveries and total all-check results.
                let expected = match layout {
                    SplitLayout::Compact => (364, 8, 217, 164, 319),
                    SplitLayout::Wide => (452, 8, 217, 76, 319),
                };
                assert_eq!(
                    (
                        direct[0] - extras - sparse,
                        extras,
                        deferred,
                        sparse,
                        totals[1]
                    ),
                    expected
                );
            }
        }
    }
}

#[test]
#[ignore = "strict Metal, prepared public one-shot and staged Fast subtraction"]
fn production_cost() {
    let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    else {
        return;
    };
    for groups in [false, true] {
        let lab = if groups { subgroup_device() } else { device() };
        let shapes = real(Path::new(&root), "teapot", [0.47, 0.043, -0.029]);
        let jobs = [PairJob::new(0, 1, 1, 1)];
        let input = upload(&lab, &jobs);
        let src = prepare(&lab, &shapes, &jobs);
        let opts = BooleanOptions::fast();
        let op = Op::Difference;
        for turn in 0..26 {
            for direct in [turn % 2 == 0, turn % 2 != 0] {
                let start = Instant::now();
                let mut e = lab.d.create_command_encoder(&Default::default());
                let plan = src.solid.intersections(&input, 1, src.candidates).unwrap();
                let output = if direct {
                    let result = plan.encode_one(&mut e, src.slots, opts, op, 4096).unwrap();
                    assert!(result.is_single_dispatch());
                    result.into_mesh()
                } else {
                    let pair = plan.encode_pair(&mut e, src.slots, opts).unwrap();
                    pair.construct(op, 4096).unwrap().encode(&mut e)
                };
                let words = app::finish(&lab.d, &lab.q, e, &[output.reports()]);
                let ms = start.elapsed().as_secs_f64() * 1000.;
                assert_eq!(reports(&words, output.layout())[0].status, Status::Indexed);
                if turn == 0 {
                    let (_, shape, validation) = audit(&lab, &output, op);
                    assert!(validation.passed().contains(Checks::ALL));
                    assert!(
                        sat::audit::audit(&shapes[0], &shapes[1], &shape, op)
                            .unwrap()
                            .agrees_at_far_samples()
                    );
                }
                if turn >= 2 {
                    println!("PRODUCTION_MS,{groups},{direct},{turn},{ms:.6}");
                }
            }
        }
    }
}
