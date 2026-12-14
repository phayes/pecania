//! Isolate Manifold's selection order on the transverse path walker.
//! The survivors kernel deliberately refuses to publish a subdivision.
use super::*;
use std::collections::BTreeMap;

const REQUEST: u32 = 0x5345_4c00;

fn boundary(pieces: &[[u32; 4]], vertices: u32) -> BTreeMap<(u32, u32), u32> {
    let mut edges = BTreeMap::new();
    for p in pieces {
        for j in 0..3 {
            let a = p[j];
            let b = p[(j + 1) % 3];
            assert!(a < vertices && b < vertices && a != b);
            assert!(edges.insert((a, b), (p[3] >> j) & 1).is_none());
        }
    }
    let mut boundary = BTreeMap::new();
    for (&(a, b), &flag) in &edges {
        if edges.contains_key(&(b, a)) {
            assert_eq!(flag, 0);
        } else {
            boundary.insert((a, b), flag);
        }
    }
    boundary
}

pub(super) fn verify(
    original: &[u32],
    sides: &[u32],
    trial: &[u32],
    layout: SplitLayout,
    a_faces: usize,
    op: Op,
) {
    let stride = layout.face_bytes() as usize / 4;
    let at = layout.corners() as usize * 8;
    let mut affected = 0;
    let mut old = 0;
    let mut kept = 0;
    let mut dense = 0;
    let mut different = 0;
    assert_eq!(original.len(), trial.len());
    for (i, (a, b)) in original
        .chunks_exact(stride)
        .zip(trial.chunks_exact(stride))
        .enumerate()
    {
        let last = stride - 4;
        assert_eq!(a[last + 2], 1);
        assert_eq!(b[last + 2], 1, "{op:?} row {i} {:?}", &b[last..]);
        let vertices = a[last];
        let n = a[last + 1] as usize;
        assert_eq!(vertices, b[last]);
        let m = b[last + 1] as usize;
        assert!(m > 0 && m <= n);
        assert_eq!(&a[..8 * vertices as usize], &b[..8 * vertices as usize]);
        let pieces = a[at..at + 4 * n].as_chunks::<4>().0;
        let output = b[at..at + 4 * m].as_chunks::<4>().0;
        if n == 1 {
            assert_eq!(pieces, output);
            continue;
        }
        let want_inside = match op {
            Op::Difference => i >= a_faces,
            Op::ReverseDifference => i < a_faces,
            Op::Intersection => true,
            Op::Union => false,
            _ => unreachable!(),
        };
        let expected = pieces
            .iter()
            .enumerate()
            .filter_map(|(j, p)| {
                let side = sides[i * layout.pieces() as usize + j];
                assert!(matches!(side, 1 | 2));
                ((side == 1) == want_inside).then_some(*p)
            })
            .collect::<Vec<_>>();
        assert_eq!(expected.len(), m, "{op:?} row {i}");
        assert_eq!(
            boundary(&expected, vertices),
            boundary(output, vertices),
            "{op:?} row {i}"
        );
        if expected != output {
            let triangles = |pieces: &[[u32; 4]]| {
                let mut faces = pieces
                    .iter()
                    .map(|p| {
                        let mut t = [p[0], p[1], p[2]];
                        while t[0] > t[1] || t[0] > t[2] {
                            t.rotate_left(1);
                        }
                        t
                    })
                    .collect::<Vec<_>>();
                faces.sort_unstable();
                faces
            };
            if triangles(&expected) != triangles(output) {
                different += 1;
                println!("SURVIVOR_DIAGONAL,{op:?},{i},{vertices},{m}");
            }
        }
        old += n;
        affected += 1;
        kept += m;
        if i == 571 {
            dense = m;
        }
    }
    println!("SURVIVORS,{op:?},{affected},{old},{kept},{dense},{different}");
}

fn plan(src: &Operands, ids: &wgpu::Buffer, layout: SplitLayout) -> (Intersections, Refinement) {
    let cuts = src
        .solid
        .intersections(ids, (ids.size() / 16) as u32, src.candidates)
        .unwrap();
    let split = cuts
        .corefine_with_options(
            src.slots,
            BooleanOptions {
                triangulation: BooleanTriangulation::Lexicographic,
                layout: Some(layout),
                effort: 0.,
                ..Default::default()
            },
        )
        .unwrap();
    (cuts, split)
}

#[test]
#[ignore = "strict Metal, early directed selection on the transverse bunny and teapot"]
fn selected_cells() {
    let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    else {
        return;
    };
    let (d, q) = test_device(&[]);
    let timer = Timer::new(&d);
    let shapes = real(Path::new(&root), "teapot", [0.47, 0.043, -0.029]);
    let jobs = [PairJob::new(0, 1, 1, 1)];
    let layout = SplitLayout::Wide;
    let ids = app::storage(&d, "selected cells", &jobs[0].words());
    let full = Lab {
        runtime: Runtime::new(&d),
        d: d.clone(),
        q: q.clone(),
    };
    let src = prepare(&full, &shapes, &jobs);
    let (cuts, split) = plan(&src, &ids, layout);
    let pair = split.classify().unwrap();
    let mut e = d.create_command_encoder(&Default::default());
    cuts.encode(&mut e);
    split.encode(&mut e);
    pair.encode(&mut e);
    let report = app::finish(&d, &q, e, &[pair.reports()]);
    assert_eq!(report[4], 1);
    let original = read(&full, &[pair.faces()]);
    let sides = read(&full, &[pair.sides()]);
    let variants = [
        (
            "all",
            &["collective256", "path_split", "bench_paths_only"][..],
        ),
        (
            "early",
            &[
                "collective256",
                "path_split",
                "bench_paths_only",
                "bench_survivors",
            ][..],
        ),
    ];
    let cases = variants.map(|(_, flags)| {
        let lab = Lab {
            runtime: control(&d, layout, Mode::Fast, flags),
            d: d.clone(),
            q: q.clone(),
        };
        let src = prepare(&lab, &shapes, &jobs);
        let (cuts, split) = plan(&src, &ids, layout);
        (lab, cuts, split)
    });
    for round in 0..20 {
        for j in 0..2 {
            let id = (round + j) % 2;
            let (lab, cuts, _) = &cases[id];
            let start = timer.start();
            let mut e = d.create_command_encoder(&Default::default());
            cuts.encode(&mut e);
            let report = app::finish(&d, &q, e, &[cuts.reports()]);
            let timing = timer.stop(lab, start, true);
            assert_eq!(report[4], 2);
            if round % 10 >= 2 {
                println!("DIRECTED_CUTS,{id},{round},{:.6}", timing.cuts);
            }
        }
        for j in 0..5 {
            let id: usize = (j + round) % 5;
            let id = if round < 10 { id } else { 4 - id };
            let which = usize::from(id != 0);
            let (lab, cuts, split) = &cases[which];
            let op = OPS[id.saturating_sub(1)];
            let code = if which == 0 { 0u32 } else { op as u32 };
            q.write_buffer(cuts.reports(), 44, bytemuck::bytes_of(&(REQUEST | code)));
            if round == 0 {
                let mut e = d.create_command_encoder(&Default::default());
                e.clear_buffer(split.faces(), 0, None);
                q.submit([e.finish()]);
            }
            let start = timer.start();
            let mut e = d.create_command_encoder(&Default::default());
            let result = split.benchmark_split(&mut e);
            let report = app::finish(&d, &q, e, &[result]);
            let time = timer.stop(lab, start, true);
            assert_eq!(report[4], if which == 0 { 1 } else { 5 });
            assert_eq!(report[15], if which == 0 { 0 } else { REQUEST | code });
            assert_eq!(report[11], u32::MAX, "{op:?} {report:?}");
            if round == 0 {
                let live = read(lab, &[split.faces()]);
                if which == 0 {
                    assert!(original == live);
                } else {
                    verify(&original, &sides, &live, layout, shapes[0].faces.len(), op);
                }
            }
            if round % 10 >= 2 {
                println!("SELECT_CELLS,{code},{round},{:.6}", time.split);
            }
        }
    }
}

#[test]
#[ignore = "strict Metal, transverse edge signals, invalid votes and degeneracies"]
fn survivor_guards() {
    let (d, q) = test_device(&[]);
    let cube = |l, h| Shape::default().block(l, h, false);
    let a = cube([8.; 3], [10.; 3]);
    // Different offsets on all axes avoid crossing a face diagonal.
    let b = cube([8.3125, 8.8125, 9.3125], [11.25, 11.625, 10.875]);
    let jobs = [PairJob::new(0, 1, 1, 1)];
    let ids = app::storage(&d, "directed signals", &jobs[0].words());
    for layout in [SplitLayout::Compact, SplitLayout::Wide] {
        let full = Lab {
            runtime: Runtime::new(&d),
            d: d.clone(),
            q: q.clone(),
        };
        let lab = Lab {
            runtime: control(
                &d,
                layout,
                Mode::Fast,
                &[
                    "collective256",
                    "path_split",
                    "bench_paths_only",
                    "bench_survivors",
                ],
            ),
            d: d.clone(),
            q: q.clone(),
        };
        let mut reversed = [b.clone(), a.clone()];
        for m in &mut reversed {
            m.faces.reverse();
            for tri in &mut m.faces {
                tri.rotate_left(1);
            }
        }
        for shapes in [[a.clone(), b.clone()], reversed] {
            let reference = prepare(&full, &shapes, &jobs);
            let (base, split) = plan(&reference, &ids, layout);
            let pair = split.classify().unwrap();
            let mut e = d.create_command_encoder(&Default::default());
            base.encode(&mut e);
            split.encode(&mut e);
            pair.encode(&mut e);
            let report = app::finish(&d, &q, e, &[pair.reports()]);
            assert_eq!(report[4], 1);
            let original = read(&full, &[pair.faces()]);
            let sides = read(&full, &[pair.sides()]);
            let src = prepare(&lab, &shapes, &jobs);
            let (cuts, split) = plan(&src, &ids, layout);
            let mut e = d.create_command_encoder(&Default::default());
            cuts.encode(&mut e);
            let report = app::finish(&d, &q, e, &[cuts.reports()]);
            assert_eq!(report[4], 2);
            assert!(report[13] > 0);
            let run = |op: u32| {
                q.write_buffer(cuts.reports(), 44, bytemuck::bytes_of(&op));
                let mut e = d.create_command_encoder(&Default::default());
                e.clear_buffer(split.faces(), 0, None);
                let result = split.benchmark_split(&mut e);
                let report = app::finish(&d, &q, e, &[result]);
                assert_eq!(report[4], 5);
                assert_eq!(&report[9..11], &[0, 0]);
                report
            };
            for op in OPS {
                let r = run(REQUEST | op as u32);
                assert_eq!(r[15], REQUEST | op as u32);
                assert_eq!(r[11], u32::MAX, "{op:?} {r:?}");
                let raw = read(&lab, &[split.faces()]);
                verify(&original, &sides, &raw, layout, shapes[0].faces.len(), op);
            }
            for invalid in [report[11], 0, 3, REQUEST, REQUEST | 5] {
                let refused = run(invalid);
                assert_eq!([refused[12], refused[15]], [3, 0]);
            }
            let raw = read(&lab, &[cuts.cuts()]);
            // 124 words per cut. The spare on_a of endpoint slot 2
            // is at word 56. Remove the direction of one segment.
            let k = raw
                .as_chunks::<124>()
                .0
                .iter()
                .take(report[5] as usize)
                .position(|c| c[121] == 3 && c[120] == 2)
                .unwrap();
            assert!(matches!(raw[124 * k + 56], 1 | 2));
            q.write_buffer(
                cuts.cuts(),
                4 * (124 * k + 56) as u64,
                bytemuck::bytes_of(&0u32),
            );
            assert_eq!(run(REQUEST | 3)[12], 3);
            // A valid-looking but reversed direction contradicts
            // another segment in the same cell on at least one side.
            let reversed = 3u32 - raw[124 * k + 56];
            q.write_buffer(
                cuts.cuts(),
                4 * (124 * k + 56) as u64,
                bytemuck::bytes_of(&reversed),
            );
            let conflict = run(REQUEST | 3);
            assert_eq!([conflict[12], conflict[15]], [3, 0]);
        }
        // Coplanarity and shared edges do not belong to this kernel.
        let shapes = [a.clone(), a.clone()];
        let src = prepare(&lab, &shapes, &jobs);
        let (cuts, split) = plan(&src, &ids, layout);
        let mut e = d.create_command_encoder(&Default::default());
        cuts.encode(&mut e);
        let raw = app::finish(&d, &q, e, &[cuts.reports()]);
        assert!(raw[14] > 0);
        q.write_buffer(cuts.reports(), 44, bytemuck::bytes_of(&(REQUEST | 3)));
        let mut e = d.create_command_encoder(&Default::default());
        let result = split.benchmark_split(&mut e);
        let r = app::finish(&d, &q, e, &[result]);
        assert_eq!([r[4], r[12]], [5, 3]);
    }
}

#[test]
#[ignore = "strict Metal, directed candidate cells versus complete classifications"]
fn survivor_batches() {
    use super::super::super::differences::{corpus_cases, for_batches};
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let (d, q) = test_device(&[]);
    let cases = corpus_cases();
    for layout in [SplitLayout::Compact, SplitLayout::Wide] {
        let full = Lab {
            runtime: Runtime::new(&d),
            d: d.clone(),
            q: q.clone(),
        };
        let early = Lab {
            runtime: control(
                &d,
                layout,
                Mode::Fast,
                &[
                    "collective128",
                    "path_split",
                    "bench_paths_only",
                    "bench_survivors",
                ],
            ),
            d: d.clone(),
            q: q.clone(),
        };
        let mut counts = [[0u32; 4]; 4];
        for_batches(&cases, |id, chunk, boxes, shapes, jobs| {
            let ids = app::storage(
                &d,
                "survivor jobs",
                &jobs.iter().map(|j| j.words()).collect::<Vec<_>>(),
            );
            let mut operands = prepare(&full, &shapes, &jobs);
            operands.candidates = chunk.iter().map(|x| x.2).max().unwrap();
            let (cuts, split) = plan(&operands, &ids, layout);
            let pair = split.classify().unwrap();
            let mut test = prepare(&early, &shapes, &jobs);
            test.candidates = operands.candidates;
            let (directed, partial) = plan(&test, &ids, layout);
            let mut e = d.create_command_encoder(&Default::default());
            cuts.encode(&mut e);
            split.encode(&mut e);
            pair.encode(&mut e);
            directed.encode(&mut e);
            let prior = app::finish(&d, &q, e, &[pair.reports(), directed.reports()]);
            let (dense, raw) = prior.split_at(16 * jobs.len());
            let original = read(&full, &[pair.faces()]);
            let sides = read(&full, &[pair.sides()]);
            let stride = layout.face_bytes() as usize / 4;
            for (k, op) in OPS.into_iter().enumerate() {
                let mut codes = raw.to_vec();
                for r in codes.as_chunks_mut::<16>().0 {
                    r[11] = REQUEST | op as u32;
                }
                q.write_buffer(directed.reports(), 0, bytemuck::cast_slice(&codes));
                let mut e = d.create_command_encoder(&Default::default());
                e.clear_buffer(partial.faces(), 0, None);
                let result = partial.benchmark_split(&mut e);
                let reports = app::finish(&d, &q, e, &[result]);
                let trial = read(&early, &[partial.faces()]);
                for (slot, r) in reports.as_chunks::<16>().0.iter().enumerate() {
                    let reference = &dense[16 * slot..][..16];
                    assert_eq!(r[4], 5);
                    assert_eq!(&r[..4], &reference[..4]);
                    assert_eq!(&r[9..11], &[0, 0]);
                    let successful = r[15] == REQUEST | op as u32;
                    if successful {
                        assert_eq!([r[11], raw[16 * slot + 4]], [u32::MAX, 2]);
                    }
                    counts[k][2 * usize::from(reference[4] == 1) + usize::from(successful)] += 1;
                    if reference[4] != 1 || !successful {
                        continue;
                    }
                    assert_eq!(&r[5..6], &reference[5..6]);
                    assert_eq!(&r[7..9], &reference[6..8]);
                    let first = r[5] as usize;
                    let end = first + (r[7] + r[8]) as usize;
                    let range = first * stride..end * stride;
                    verify(
                        &original[range.clone()],
                        &sides[first * layout.pieces() as usize..],
                        &trial[range],
                        layout,
                        r[7] as usize,
                        op,
                    );
                }
            }
            println!("SURVIVOR_BATCH,{layout:?},{id},{boxes},{counts:?}");
        });
        assert!(counts.iter().all(|c| c[3] > 0));
    }
}
