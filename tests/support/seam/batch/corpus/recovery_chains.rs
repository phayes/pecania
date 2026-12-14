//! Repeat both analytic sequences with the actual f32 indexed result of
//! each call. Read back only for independent checks and fresh capture.
//! These are correctness tests, not resident-chain timing measurements.
use super::*;
use crate::{chain, trials::volume};
use mopmesh::workgroup::Batch;

pub(in super::super) fn weights(
    layout: SplitLayout,
    raw: &[u32],
    origins: &[u32],
    shape: &Shape,
) -> Vec<[[f64; 3]; 3]> {
    assert_eq!(origins.len(), shape.faces.len());
    origins
        .iter()
        .zip(&shape.faces)
        .map(|(&word, tri)| {
            let corners = mopmesh::workgroup::BooleanOrigin(word)
                .corners(layout, raw)
                .unwrap();
            [0, 1, 2].map(|k| {
                let point = shape.xyz[tri[k] as usize];
                assert_eq!(corners[k].position, point[..3]);
                corners[k].weights.map(f64::from)
            })
        })
        .collect()
}

fn sequence(case: usize) -> (Shape, Vec<Shape>, Vec<[f64; 3]>) {
    match case {
        0 => {
            let (slab, t) = chain::holes();
            (slab, t, vec![])
        }
        1 => chain::cuts([4.875, 1.875, 5.5]),
        2 => chain::cuts([6.5625, 2.8125, 2.5]),
        3 => chain::cuts([6.5, 3., 2.5]),
        4 => chain::cuts([6.640625, 2.765625, 2.3125]),
        _ => unreachable!(),
    }
}

fn check_step(shape: &Shape, initial: &Shape, tools: &[Shape], centers: &[[f64; 3]]) -> f64 {
    let step = tools.len();
    sat::check(shape);
    let batch = Batch::build(&[shape.input()]).unwrap();
    let topology = batch.mesh(0).unwrap().surface_topology().unwrap();
    assert_eq!((topology.components(), topology.boundary_loops()), (1, 0));
    let vol = volume(shape);
    if centers.is_empty() {
        assert_eq!(topology.total_genus(), step as u32);
        assert!((vol - (2304. - 16. * step as f64)).abs() < 1e-4);
        chain::slab_membership(shape, initial, tools);
    } else {
        assert_eq!(topology.total_genus(), 0);
        chain::carved_membership(shape, vol, step, centers);
    }
    vol
}

fn replay(
    lab: &Lab,
    layout: SplitLayout,
    full: &Kernels,
    k: &Kernels,
    tag: &str,
    variant: usize,
    case: usize,
) -> usize {
    let (initial, tools, centers) = sequence(case);
    let mut current = initial.clone();
    let mut paints = chain::styles(&current, 0);
    let jobs = [PairJob::new(0, 1, 1, 1)];
    let cap = if case == 0 { 1024 } else { 2048 };
    for (idx, tool) in tools.iter().enumerate() {
        let step = idx + 1;
        let shapes = [current.clone(), tool.clone()];
        let mut src = prepare(lab, &shapes, &jobs);
        src.candidates = src.slots * 8;
        let p = Pair::new(lab, &src, &jobs, layout);
        // Compare each fallback on its own inputs. An earlier direct
        // result can change the diagonals that reach a later step.
        let op = Op::Difference;
        let reference = run(lab, &p, full, op, cap);
        let trial = (variant != 0).then(|| run(lab, &p, k, op, cap));
        let result = trial.as_ref().unwrap_or(&reference);
        let r = result.report(0);
        // Compare the guarded control with the matching cell implementation, including
        // failures. Use its donor rows for the attribute transfer below.
        let published = if variant == 2 {
            let input = app::storage(&lab.d, "history job", &jobs[0].words());
            let mut e = lab.d.create_command_encoder(&Default::default());
            let options = BooleanOptions {
                layout: Some(layout),
                ..BooleanOptions::fast()
            };
            let value = src
                .solid
                .intersections(&input, 1, src.candidates)
                .unwrap()
                .benchmark_cells(&mut e, src.slots, options, op, cap)
                .unwrap();
            assert!(value.is_single_dispatch());
            let raw = app::finish(
                &lab.d,
                &lab.q,
                e,
                &[
                    value.reports(),
                    value.positions(),
                    value.triangles(),
                    value.origins(),
                ],
            );
            assert_eq!(raw[..16], r[48..64]);
            if r[53] == 2 {
                let (positions, rest) = raw[16..].split_at(12 * cap as usize);
                let (triangles, origins) = rest.split_at(3 * cap as usize);
                let v = 4 * r[56] as usize;
                let t = r[55] as usize;
                assert!(positions[..v] == result.xyz[..v]);
                assert!(triangles[..3 * t] == result.ids[..3 * t]);
                assert!(origins[..t] == result.origins[..t]);
            }
            Some(value)
        } else {
            None
        };
        let direct = r[20] == DIRECT;
        if variant == 1 {
            // Can we predict a declined direct attempt from the
            // initial events alone? Slot 2 of a segment stores its vote.
            let cuts = read(lab, &[&p.bindings[7]]);
            let start = r[6] as usize;
            let rows = &cuts.as_chunks::<124>().0[start..][..r[5] as usize];
            let uncertain = rows
                .iter()
                .filter(|c| c[121] == 3 && (c[122] != 0 || !matches!(c[56], 1 | 2)))
                .count();
            if r[12] != 0 || r[14] != 0 || uncertain != 0 {
                assert!(!direct);
            }
            println!(
                "HISTORY_CUTS,{tag},{layout:?},{case},{step},{direct},{},{},{},{uncertain}",
                r[12], r[13], r[14]
            );
        }
        if variant != 0 && !direct {
            result.same_retry(&reference, 0, cap);
        }
        if r[53] != 2 {
            println!(
                "HISTORY_REFUSE,{tag},{layout:?},{variant},{case},{step},{},{},{},{},{},{},{}",
                r[4], r[20], r[27], r[28], r[36], r[46], r[53]
            );
            assert_ne!(reference.report(0)[53], 2);
            assert_eq!((case, step), (2, 7));
            assert_eq!([r[20], r[27], r[28], r[53]], [6, 465, 4, 4]);
            return idx;
        }
        assert_eq!(r[57], 0);
        assert_eq!(r[58] as usize, current.faces.len());
        assert_eq!(r[59] as usize, tool.faces.len());
        let check = result.checks[0];
        assert!(
            check.passed().contains(Checks::ALL),
            "{tag} {layout:?} {variant} {case} {step} {check:?}"
        );
        let shape = Shape {
            xyz: result
                .points(0, cap)
                .iter()
                .map(|p| p.map(f32::from_bits))
                .collect(),
            faces: result.triangles(0, cap).to_vec(),
        };
        let vol = check_step(&shape, &initial, &tools[..step], &centers);
        let origins = &result.origins[..shape.faces.len()];
        let donor = published.as_ref().map_or(&p.bindings[8], |m| m.faces());
        let rows = read(lab, &[donor]);
        let coords = weights(layout, &rows, origins, &shape);
        let (next, error) = chain::transfer_indexed(
            &shape,
            op,
            (origins, &coords),
            &current,
            &paints,
            tool,
            step as u32,
        );
        for id in 0..=step as u32 {
            assert!(next.iter().any(|paint| paint.id == id));
        }
        if case == 0 {
            assert_eq!(error, 0.);
        } else {
            assert!(error < 1e-5);
        }
        println!(
            "HISTORY,{tag},{layout:?},{variant},{case},{step},{direct},{},{},{},{},{},{vol:.10},{error:.12}",
            r[46],
            r[5],
            r[55],
            r[56],
            check.failed.bits()
        );
        paints = next;
        current = shape;
    }
    tools.len()
}

#[test]
#[ignore = "strict Metal, five analytic sequences with transfer after every indexed output"]
fn indexed_history() {
    for (tag, groups) in [("portable", false), ("subgroup", true)] {
        let lab = if groups { subgroup_device() } else { device() };
        let flags = if groups { &["subgroups"][..] } else { &[] };
        for layout in [SplitLayout::Compact, SplitLayout::Wide] {
            let control = plan(&lab, layout, flags, None);
            let normal = plan(&lab, layout, flags, Some(&[]));
            let marked = [COUNTED, &["bench_one_frame"]].concat();
            let guarded = plan(&lab, layout, flags, Some(&marked));
            let events = plan(&lab, layout, flags, Some(EVENTS));
            let edges = plan(&lab, layout, flags, Some(EDGES));
            for (variant, k) in [&control, &normal, &guarded, &events, &edges]
                .into_iter()
                .enumerate()
            {
                let steps = [0, 1, 2, 3, 4]
                    .map(|case| replay(&lab, layout, &control, k, tag, variant, case));
                println!("HISTORY_TOTAL,{tag},{layout:?},{variant},{steps:?}");
                assert_eq!(steps, [9, 9, 6, 9, 9]);
            }
        }
    }
}

// Recapture actual indexed results, including the new triangulations,
// before the next cut. A changed diagonal can affect a later operation.
#[test]
#[ignore = "strict Metal, attribute transfer and topology after each boundary subtraction"]
fn boundary_history() {
    use crate::booleans::one::{DIRECT_BOUNDARY, options, reports, upload};
    let jobs = [PairJob::new(0, 1, 1, 1)];
    let layout = SplitLayout::Wide;
    let stride = layout.face_bytes() as usize / 4;
    let op = Op::Difference;
    for groups in [false, true] {
        let lab = if groups { subgroup_device() } else { device() };
        let input = upload(&lab, &jobs);
        let mut direct = 0;
        let steps = [0, 1, 2, 3, 4].map(|case| {
            let (initial, tools, centers) = sequence(case);
            let mut current = initial.clone();
            let mut paints = chain::styles(&current, 0);
            let cap = if case == 0 { 1024 } else { 2048 };
            for (idx, tool) in tools.iter().enumerate() {
                let step = idx + 1;
                let src = prepare(&lab, &[current.clone(), tool.clone()], &jobs);
                let mut e = lab.d.create_command_encoder(&Default::default());
                let out = src
                    .solid
                    .intersections(&input, 1, src.slots * 8)
                    .unwrap()
                    .encode_one(
                        &mut e,
                        src.slots + super::super::production::extra_rows(layout),
                        options(layout),
                        op,
                        cap,
                    )
                    .unwrap();
                assert!(out.is_single_dispatch());
                let raw = app::finish(&lab.d, &lab.q, e, &[out.reports()]);
                let r = reports(&raw, layout)[0];
                if r.status != Status::Indexed {
                    println!("BOUNDARY_HISTORY_REFUSAL,{groups},{case},{step},{r:?}");
                    assert_eq!(r.status, Status::NoPair);
                    return idx;
                }
                let (record, shape, check) = audit(&lab, &out, op);
                assert!(
                    check.passed().contains(Checks::ALL),
                    "{groups} {case} {step} {check:?}"
                );
                let vol = check_step(&shape, &initial, &tools[..step], &centers);
                let origins = &record[record.len() - shape.faces.len()..];
                let rows = read(&lab, &[out.faces()]);
                let selected = rows[stride - 1] == DIRECT_BOUNDARY;
                direct += usize::from(selected);
                let coords = weights(layout, &rows, origins, &shape);
                let (next, error) = chain::transfer_indexed(
                    &shape,
                    op,
                    (origins, &coords),
                    &current,
                    &paints,
                    tool,
                    step as u32,
                );
                for id in 0..=step as u32 {
                    assert!(next.iter().any(|paint| paint.id == id));
                }
                if case == 0 {
                    assert_eq!(error, 0.);
                } else {
                    assert!(error < 1e-5);
                }
                println!(
                    "BOUNDARY_HISTORY,{groups},{case},{step},{selected},{vol:.10},{error:.12}"
                );
                paints = next;
                current = shape;
            }
            tools.len()
        });
        println!("BOUNDARY_HISTORY_TOTAL,{groups},{steps:?},{direct}");
        assert_eq!(steps, [9, 9, 6, 9, 9]);
        assert_eq!(direct, 26);
    }
}
