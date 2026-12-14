//! Compare every live piece with an analytic reference, including
//! coincident patches and a shell with a reversed cavity.
use super::{app, pairs::Shape};
use mopmesh::workgroup::{
    Batch, ClassificationReport as Report, ClassificationStatus as S, PairJob, Side,
    gpu::Preparation,
};
use std::collections::{BTreeMap, BTreeSet};

pub fn fixtures() -> (Vec<Shape>, Vec<(u32, u32)>) {
    let mut shell = Shape::default()
        .block([-5.; 3], [5.; 3], true)
        .block([-2.; 3], [2.; 3], false);
    for f in &mut shell.faces[12..] {
        f.swap(1, 2);
    }
    let shapes = vec![
        Shape::default().block([-3.; 3], [3.; 3], false),
        Shape::default().block([0.; 3], [6.; 3], false),
        Shape::default().block([-3.; 3], [3.; 3], true),
        Shape::default().block([-1., -1., -5.], [1., 1., 5.], false),
        Shape::default().block([3., -2., -2.], [5., 2., 2.], false),
        Shape::default().block([-1.; 3], [1.; 3], false),
        Shape::default().block([6.; 3], [8.; 3], false),
        Shape::default(),
        shell,
        Shape::default()
            .block([0.; 3], [3.; 3], false)
            .block([10., 0., 0.], [13., 3., 3.], true),
        Shape::default().block([-1., 1., -1.], [16., 2., 5.], false),
        Shape::default().block([3., 3., -3.], [6., 6., 3.], false),
        Shape::default().block([3.; 3], [6.; 3], false),
        Shape::default().block([3., -3., -3.], [6., 3., 3.], true),
        Shape::default().block([0., -3., -3.], [6., 3., 3.], false),
    ];
    let jobs = vec![
        (0, 1),
        (1, 0),
        (0, 2),
        (0, 3),
        (0, 4),
        (0, 0),
        (0, 5),
        (0, 6),
        (0, 7),
        (7, 7),
        (8, 5),
        (8, 0),
        (9, 10),
        (0, 11),
        (0, 12),
        (0, 13),
        (0, 14),
    ];
    (shapes, jobs)
}

// Disjoint or nested boxes with optional x shear along z. Parity
// gives exact membership away from their faces, including cavities.
pub fn inside(s: &Shape, p: [f64; 3]) -> bool {
    s.xyz.as_chunks::<8>().0.iter().fold(false, |parity, b| {
        let t = (p[2] - f64::from(b[0][2])) / f64::from(b[4][2] - b[0][2]);
        let x = p[0] - t * f64::from(b[4][0] - b[0][0]);
        parity
            ^ (0. < t
                && t < 1.
                && f64::from(b[0][0]) < x
                && x < f64::from(b[1][0])
                && f64::from(b[0][1]) < p[1]
                && p[1] < f64::from(b[2][1]))
    })
}

fn expected(row: &[u32], t: &[u32], other: &Shape) -> Side {
    let [a, b, c] = [0, 1, 2].map(|i| {
        let v = 8 * t[i] as usize;
        [0, 1, 2].map(|j| f64::from(f32::from_bits(row[v + j])))
    });
    let mut p = [0.; 3];
    let mut q = [0.; 3];
    for i in 0..3 {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        let n = (b[j] - a[j]) * (c[k] - a[k]) - (b[k] - a[k]) * (c[j] - a[j]);
        let mid = (a[i] + b[i] + c[i]) / 3.;
        let step = if n == 0. { 0. } else { n.signum() * 1e-6 };
        p[i] = mid - step;
        q[i] = mid + step;
    }
    match (inside(other, p), inside(other, q)) {
        (true, true) => Side::Inside,
        (false, false) => Side::Outside,
        (true, false) => Side::Aligned,
        (false, true) => Side::Opposed,
    }
}

fn report(raw: &[u32], j: usize) -> Report {
    let row = &raw[j * 16..][..16];
    Report::from_bytes(bytemuck::cast_slice(row)).unwrap_or_else(|| panic!("{row:?}"))
}

#[test]
#[ignore = "requires a GPU adapter"]
fn classify_uniform_regions_once() {
    let (d, q) = app::device();
    let (mut shapes, mut jobs) = fixtures();
    let mut tilted = Shape::default().block([8., 4., -1.], [16., 8., 32.], false);
    for v in &mut tilted.xyz[4..] {
        v[0] += 1.;
    }
    shapes.push(Shape::default().block([-32., -32., 0.], [32., 32., 16.], false));
    shapes.push(tilted);
    jobs.push((15, 16));
    // A large separation along the ray is irrelevant to the projection.
    shapes.push(Shape::default().block([-128., -128., -192.], [128., 128., -96.], false));
    shapes.push(Shape::default().block([-128., -128., f32::EPSILON], [128., 128., 192.], false));
    jobs.push((17, 18));
    // A large projected span still needs a wider signed difference.
    shapes.push(Shape::default().block([-32., -128., -192.], [192., 128., -96.], false));
    shapes.push(Shape::default().block([-192., -128., 96.], [f32::EPSILON, 128., 192.], false));
    jobs.push((19, 20));
    let batch = Batch::build(&shapes.iter().map(Shape::input).collect::<Vec<_>>()).unwrap();
    let gpu = batch.upload(&d).unwrap();
    let points = app::storage(
        &d,
        "source",
        &shapes
            .iter()
            .flat_map(|s| s.xyz.iter().copied())
            .collect::<Vec<_>>(),
    );
    let positions = gpu.positions(&points).unwrap();
    let solid = gpu
        .prepare_geometry(&positions, Preparation::new(32))
        .unwrap()
        .validate_solid()
        .unwrap();
    let data = app::storage(
        &d,
        "pairs",
        &jobs
            .iter()
            .map(|&(a, b)| PairJob::new(a, b, 1, 1).words())
            .collect::<Vec<_>>(),
    );
    let cuts = solid.intersections(&data, jobs.len() as u32, 400).unwrap();
    let split = cuts.corefine(48).unwrap();
    let pair = split.classify().unwrap();
    let short = cuts.corefine(12).unwrap();
    let retry = short.classify().unwrap();
    let mut e = d.create_command_encoder(&Default::default());
    positions.mark_written(&mut e);
    solid.encode_capture(&mut e);
    solid.encode_validation(&mut e);
    cuts.encode(&mut e);
    short.encode(&mut e);
    retry.encode(&mut e);
    split.encode(&mut e);
    pair.encode(&mut e);
    let raw = app::finish(
        &d,
        &q,
        e,
        &[
            retry.reports(),
            split.reports(),
            pair.reports(),
            pair.faces(),
            pair.labels(),
            pair.sides(),
        ],
    );
    let n = jobs.len();
    let (small, rest) = raw.split_at(16 * n);
    let (source, rest) = rest.split_at(16 * n);
    let (reports, rest) = rest.split_at(16 * n);
    let (faces, rest) = rest.split_at(48 * 368 * n);
    let (labels, sides) = rest.split_at(48 * 43 * n);
    assert_eq!(report(small, 0).status, S::NoSplit);
    assert_eq!(report(small, 8).status, S::Classified);
    let mut totals = [0; 3];
    for (j, &(a, b)) in jobs.iter().enumerate() {
        let r = report(reports, j);
        if j + 1 == n {
            assert_eq!(
                r.status,
                S::Uncertain,
                "{r:?} {:?}",
                &source[j * 16..][..16]
            );
            assert_eq!(r.first, Some([0, 0]));
            continue;
        }
        assert_eq!(
            r.status,
            S::Classified,
            "job {j} {r:?} split {:?}",
            &source[j * 16..][..16]
        );
        let mut seeds = BTreeSet::new();
        let mut edges = BTreeMap::new();
        let mut graph = BTreeMap::<u32, Vec<u32>>::new();
        let mut count = [0; 3];
        for i in 0..r.faces.iter().sum::<u32>() {
            let other = &shapes[if i < r.faces[0] { b } else { a } as usize];
            let slot = (r.base + i) as usize;
            let row = &faces[368 * slot..][..368];
            for k in 0..row[365] as usize {
                let t = &row[192 + 4 * k..][..4];
                let side = expected(row, t, other);
                let index = slot * 43 + k;
                assert_eq!(
                    Side::from_word(sides[index]),
                    Some(side),
                    "job {j} face {i} piece {k}"
                );
                let root = labels[index];
                assert!(root <= i * 43 + k as u32);
                let id = r.base as usize * 43 + root as usize;
                assert_eq!(sides[id], sides[index]);
                assert_eq!(labels[id], root);
                let local = (i * 43) + k as u32;
                graph.entry(local).or_default();
                if matches!(side, Side::Inside | Side::Outside) {
                    let key = |j: usize| {
                        let corner = t[j] as usize * 8;
                        [row[corner + 3], row[corner + 7]]
                    };
                    for l in 0..3 {
                        if t[3] & (1 << l) != 0 {
                            continue;
                        }
                        let (x, y) = (key(l), key((l + 1) % 3));
                        if let Some(other) =
                            edges.insert((i < r.faces[0], x.min(y), x.max(y)), local)
                        {
                            graph.get_mut(&local).unwrap().push(other);
                            graph.get_mut(&other).unwrap().push(local);
                        }
                    }
                }
                count[0] += 1;
                if matches!(side, Side::Inside | Side::Outside) {
                    seeds.insert(root);
                    count[1] += u32::from(side == Side::Inside);
                } else {
                    count[2] += 1;
                }
            }
        }
        while let Some(&start) = graph.keys().next() {
            let mut todo = vec![start];
            while let Some(piece) = todo.pop() {
                if let Some(adjacent) = graph.remove(&piece) {
                    assert_eq!(labels[(r.base * 43 + piece) as usize], start);
                    todo.extend(adjacent);
                }
            }
        }
        assert_eq!(count, [r.pieces, r.inside, r.coincident]);
        assert_eq!(seeds.len(), r.queries as usize);
        match j {
            0 | 1 => assert_eq!(r.queries, 4),
            2 | 5 | 9 => assert_eq!(r.queries, 0),
            6 | 7 => assert_eq!(r.queries, 2),
            8 => assert_eq!(r.queries, 1),
            10 | 11 => assert_eq!(r.queries, 3),
            17 => assert_eq!(r.queries, 6), // two disks, wall, exterior and two ends
            _ => {}
        }
        totals[0] += r.pieces - r.coincident;
        totals[1] += r.queries;
        totals[2] += r.coincident;
    }
    assert_eq!(totals, [744, 56, 104]);
    // Rebind the same verified job with different lane counts and
    // deliberately short bindings. Never write neighboring jobs.
    for (lanes, words, short) in [
        (7, 7, false),
        (32, 32, false),
        (32, 31, false),
        (32, 32, true),
    ] {
        let kernel = super::pairs::kernel_with(&d, "prepared_classify", lanes, words);
        let slots = 48 * 43;
        let sentinel = 0xdeadbeefu32;
        let label = app::storage(
            &d,
            "test labels",
            &vec![sentinel; if short { 1 } else { 2 * slots }],
        );
        let temp = app::storage(&d, "test scratch", &vec![sentinel; 2 * slots]);
        let output = app::storage(&d, "test sides", &vec![sentinel; 2 * slots]);
        let check = app::storage(&d, "one report", &[0u32; 16]);
        let mut e = d.create_command_encoder(&Default::default());
        kernel
            .bind(&[
                (0, solid.surface().descriptors()),
                (1, split.reports()),
                (2, split.faces()),
                (3, split.links()),
                (4, &label),
                (5, &temp),
                (6, &output),
                (7, &check),
            ])
            .encode(&mut e, 2);
        let result = app::finish(&d, &q, e, &[&check, &output, &label]);
        let r = report(&result, 0);
        assert!(
            result[16 + slots..16 + 2 * slots]
                .iter()
                .all(|&v| v == sentinel)
        );
        if !short {
            assert!(result[16 + 3 * slots..].iter().all(|&v| v == sentinel));
        }
        if short || words < lanes {
            assert_eq!(r.status, S::Resource);
            assert!(result[16..16 + slots].iter().all(|&v| v == sentinel));
        } else {
            assert_eq!(r, report(reports, 0));
            for i in 0..slots {
                if sides[i] != 0 {
                    assert_eq!(result[16 + i], sides[i]);
                    assert_eq!(result[16 + 2 * slots + i], labels[i]);
                } else {
                    assert_eq!(result[16 + i], sentinel);
                }
            }
        }
    }
    let mut e = d.create_command_encoder(&Default::default());
    solid.surface().encode(&mut e);
    pair.encode(&mut e);
    let stale = app::finish(&d, &q, e, &[pair.reports()]);
    for j in 0..n {
        assert_eq!(report(&stale, j).status, S::Stale);
    }
}
