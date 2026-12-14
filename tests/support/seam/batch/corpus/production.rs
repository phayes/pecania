//! Public Rust dispatch, including automatic selection and staged fallback.
use super::*;

use crate::booleans::one::{options, reports, upload};

#[test]
#[ignore = "strict Metal, public one-shot against complete Fast on all four selections"]
fn production_batches() {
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
                let mut e = lab.d.create_command_encoder(&Default::default());
                let pair = cuts()
                    .encode_pair(&mut e, src.slots, options(layout))
                    .unwrap();
                lab.q.submit([e.finish()]);
                for op in OPS {
                    let mut e = lab.d.create_command_encoder(&Default::default());
                    let a = pair.construct(op, cap).unwrap().encode(&mut e);
                    let b = cuts()
                        .encode_one(&mut e, src.slots, options(layout), op, cap)
                        .unwrap();
                    assert!(b.is_single_dispatch());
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
                    assert_eq!(full, one, "{layout:?} {groups} {batch} {op:?}");
                    let flags = checks
                        .as_chunks::<26>()
                        .0
                        .iter()
                        .map(|r| MeshCheckReport::from_bytes(bytemuck::cast_slice(r)).unwrap())
                        .collect::<Vec<_>>();
                    let xyz = read(&lab, &[b.positions()]);
                    let triangles = read(&lab, &[b.triangles()]);
                    let ids = read(&lab, &[b.origins()]);
                    let faces = read(&lab, &[b.faces()]);
                    for (i, r) in reports(one, layout).iter().enumerate() {
                        if r.status != Status::Indexed {
                            assert!(!boxes);
                            continue;
                        }
                        let status = flags[i + jobs.len()].passed();
                        assert!(status.contains(Checks::SOLID));
                        assert!(status.contains(flags[i].passed()));
                        let start = i * cap as usize;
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
                        let _weights = super::recovery::history::weights(
                            layout,
                            &faces[offset..],
                            &ids[start..][..r.faces as usize],
                            &shape,
                        );
                        if boxes {
                            totals[2] += 1;
                            continue;
                        }
                        totals[0] += 1;
                        totals[1] += u32::from(status.contains(Checks::ALL));
                        let inputs = &chunk[i].1;
                        let audit = sat::audit::audit(&inputs[0], &inputs[1], &shape, op).unwrap();
                        assert!(audit.agrees_at_far_samples(), "{audit:?}");
                    }
                }
                println!("PRODUCTION_PROGRESS,{groups},{layout:?},{batch},{totals:?}");
            });
            assert_eq!(
                totals[0],
                if layout == SplitLayout::Compact {
                    364
                } else {
                    452
                }
            );
            assert_eq!(totals[2], 128);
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
