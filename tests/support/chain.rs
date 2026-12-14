//! Repeated cuts with fresh captures of the actual published buffers.
use super::{
    app,
    pairs::Shape,
    sat,
    trials::{Classified, Lab, Operands, Output},
};
use mopmesh::{
    wgpu,
    workgroup::{
        BooleanOp as Op, BooleanStatus as S, PairJob,
        gpu::{CheckedMesh, Preparation, PreparedSolid},
    },
};

pub(super) fn source(lab: &Lab, shapes: &[Shape], e: &mut wgpu::CommandEncoder) -> Operands {
    let src = lab.operands(shapes, &[(0, 0)], 1);
    src.positions.mark_written(e);
    src.solid.encode_capture(e);
    src.solid.encode_validation(e);
    src
}
pub(super) fn recapture(
    out: &CheckedMesh,
    faces: u32,
    e: &mut wgpu::CommandEncoder,
) -> PreparedSolid {
    let solid = out
        .batch()
        .prepare_geometry(out.positions(), Preparation::new(faces.max(1)))
        .unwrap()
        .validate_solid()
        .unwrap();
    solid.encode_capture(e);
    solid.encode_validation(e);
    solid
}
pub(super) fn pair(
    lab: &Lab,
    a: &PreparedSolid,
    b: &PreparedSolid,
    slot: u32,
    faces: u32,
    e: &mut wgpu::CommandEncoder,
) -> (Classified, u64) {
    let packed = a.pack_with(b, e).unwrap();
    let job = app::storage(&lab.d, "pair", &PairJob::new(0, 1 + slot, 1, 1).words());
    let cuts = packed.intersections(&job, 1, faces * 8).unwrap();
    (lab.refine(cuts, 1, faces, e), packed.storage_bytes())
}
pub(super) fn valid(s: &Output) {
    assert_eq!(
        s.boolean.status,
        S::Valid,
        "{:?} {:?} {:?} {:?}",
        s.pairs,
        s.split,
        s.labels,
        s.boolean
    );
    eprintln!(
        "{} unique added points, {} split faces",
        s.cut_vertices, s.split_faces
    );
    sat::check(&s.shape);
}
pub(super) fn holes() -> (Shape, Vec<Shape>) {
    let slab = Shape::default().block([8., 8., 16.], [32., 32., 20.], false);
    let tools = (0..9)
        .map(|i| {
            let x = 11. + (i % 3) as f32 * 8.;
            let y = 11. + (i / 3) as f32 * 8.;
            Shape::default().block([x, y, 14.], [x + 2., y + 2., 22.], i % 2 == 0)
        })
        .collect();
    (slab, tools)
}
#[test]
#[ignore = "requires a GPU adapter"]
fn nine_holes() {
    let lab = Lab::new();
    let (slab, tools) = holes();
    let mut e = lab.d.create_command_encoder(&Default::default());
    let cutters = source(&lab, &tools, &mut e);
    let mut current = source(&lab, std::slice::from_ref(&slab), &mut e).solid;
    let mut shape = slab.clone();
    let mut colors = styles(&shape, 0);
    let mut n = 12;
    for i in 0..9 {
        let (set, bytes) = pair(&lab, &current, &cutters.solid, i, n + 12, &mut e);
        let (mut results, published) = lab.publish(&set, Op::Difference, 1024, e, true);
        let out = results.remove(0);
        eprintln!(
            "step {} {} candidates, {} faces, {} vertices, {} origins, {} bytes, volume {:.9}",
            i + 1,
            out.pairs.count,
            out.boolean.faces,
            out.boolean.vertices,
            out.origins.len(),
            bytes,
            out.volume
        );
        valid(&out);
        assert_eq!((out.components, out.genus), (1, i + 1));
        assert!((out.volume - (2304. - 16. * f64::from(i + 1))).abs() < 0.0001);
        e = lab.d.create_command_encoder(&Default::default());
        membership(&out, &slab, &tools[..=i as usize]);
        let (next, err) = transfer(&out, &shape, &colors, &tools[i as usize], i + 1);
        assert_eq!(err, 0.);
        for id in 0..=i + 1 {
            assert!(next.iter().any(|p| p.id == id));
        }
        colors = next;
        shape = out.shape;
        n = out.boolean.faces;
        current = recapture(&published, n, &mut e);
    }
}

type Point = [f64; 3];
type Tri = [Point; 3];
pub(super) fn vertices(s: &Shape) -> Vec<Tri> {
    s.faces
        .iter()
        .map(|t| t.map(|v| [0, 1, 2].map(|k| f64::from(s.xyz[v as usize][k]))))
        .collect()
}
fn sub(a: Point, b: Point) -> Point {
    std::array::from_fn(|i| a[i] - b[i])
}
fn dot(a: Point, b: Point) -> f64 {
    (0..3).map(|i| a[i] * b[i]).sum()
}
fn cross([x, y, z]: Point, [a, b, c]: Point) -> Point {
    [y * c - z * b, z * a - x * c, x * b - y * a]
}
fn normal([a, b, c]: Tri) -> Point {
    cross(sub(b, a), sub(c, a))
}
fn norm(v: Point) -> f64 {
    dot(v, v).sqrt()
}

#[derive(Clone, Copy)]
pub(super) struct Paint {
    pub(super) id: u32,
    original: Tri,
    reversed: bool,
    uv: [[f64; 2]; 3],
}
fn paint(id: u32, p: Point) -> [f64; 2] {
    [
        p[0] + 2. * p[1] + f64::from(id),
        p[1] - 3. * p[2] - f64::from(id),
    ]
}
pub(super) fn styles(s: &Shape, id: u32) -> Vec<Paint> {
    vertices(s)
        .into_iter()
        .map(|t| Paint {
            id,
            original: t,
            reversed: false,
            uv: t.map(|p| paint(id, p)),
        })
        .collect()
}
pub(super) fn transfer(
    out: &Output,
    a: &Shape,
    paints: &[Paint],
    b: &Shape,
    id: u32,
) -> (Vec<Paint>, f64) {
    transfer_indexed(
        &out.shape,
        out.boolean.operation,
        (&out.origins, &out.weights),
        a,
        paints,
        b,
        id,
    )
}

// Apply exactly the same checks to a caller-owned indexed output
// before a mesh or a reusable report has been published.
pub(super) fn transfer_indexed(
    output: &Shape,
    op: Op,
    (origins, weights): (&[u32], &[[[f64; 3]; 3]]),
    a: &Shape,
    paints: &[Paint],
    b: &Shape,
    id: u32,
) -> (Vec<Paint>, f64) {
    assert_eq!(origins.len(), output.faces.len());
    assert_eq!(weights.len(), output.faces.len());
    let mut sources = vertices(a);
    sources.extend(vertices(b));
    let mut inputs = paints.to_vec();
    inputs.extend(styles(b, id));
    let mut error = 0f64;
    let result = vertices(output)
        .into_iter()
        .zip(origins)
        .zip(weights)
        .map(|((tri, &word), weights)| {
            let origin = mopmesh::workgroup::BooleanOrigin(word);
            let face = origin.source_face() as usize;
            let mut p = inputs[face];
            let reverse = origin.reversed();
            if op == Op::Difference {
                assert_eq!(reverse, face >= a.faces.len());
            }
            p.reversed ^= reverse;
            let org = normal(p.original);
            assert_eq!(dot(normal(tri), org) < 0., p.reversed);
            let [x, y, z] = sources[face];
            let n = normal([x, y, z]);
            let denom = dot(n, n);
            assert!(denom > 0.);
            p.uv = [0, 1, 2].map(|j| {
                let q = tri[j];
                let d = sub(q, x);
                let u = dot(cross(d, sub(z, x)), n) / denom;
                let v = dot(cross(sub(y, x), d), n) / denom;
                let w = weights[j];
                assert!((w.iter().sum::<f64>() - 1.).abs() < 1e-6);
                let uv = std::array::from_fn(|k| {
                    let reference = p.uv[0][k] * (1. - u - v) + u * p.uv[1][k] + v * p.uv[2][k];
                    let gpu = (0..3).map(|i| w[i] * p.uv[i][k]).sum::<f64>();
                    assert!((gpu - reference).abs() < 0.0001, "{gpu} vs {reference}");
                    gpu
                });
                let reference = paint(p.id, q);
                for k in 0..2 {
                    assert!((reference[k] - uv[k]).abs() < 0.0001);
                }
                error = error.max(dot(sub(q, p.original[0]), org).abs() / norm(org));
                uv
            });
            p
        })
        .collect::<Vec<_>>();
    assert_eq!(result.len(), output.faces.len());
    (result, error)
}

// Every open cell of the arrangement of the original box planes
// has constant reference membership. Include the outside on all sides.
fn membership(out: &Output, first: &Shape, tools: &[Shape]) {
    slab_membership(&out.shape, first, tools);
}
pub(super) fn slab_membership(shape: &Shape, first: &Shape, tools: &[Shape]) {
    let triangles = vertices(shape);
    let bounds = |s: &Shape| {
        [0, 1, 2].map(|k| {
            s.xyz
                .iter()
                .fold([f64::INFINITY, f64::NEG_INFINITY], |[a, b], p| {
                    [a.min(p[k].into()), b.max(p[k].into())]
                })
        })
    };
    let all: Vec<_> = std::iter::once(first).chain(tools).map(bounds).collect();
    let axes = [0, 1, 2].map(|k| {
        let mut planes = vec![0., 64.];
        for b in &all {
            planes.extend(b[k]);
        }
        planes.sort_by(f64::total_cmp);
        planes.dedup();
        planes
            .windows(2)
            .map(|s| 0.5 * (s[0] + s[1]))
            .collect::<Vec<_>>()
    });
    for &x in &axes[0] {
        for &y in &axes[1] {
            for &z in &axes[2] {
                let p = [x, y, z];
                let inside = |b: &[[f64; 2]; 3]| (0..3).all(|k| b[k][0] < p[k] && p[k] < b[k][1]);
                let want = inside(&all[0]) && !all[1..].iter().any(inside);
                let actual = super::booleans::winding(&triangles, p);
                assert!(
                    (actual - f64::from(want)).abs() < 1e-6,
                    "{p:?}: {actual} vs {want}"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn self_and_identity() {
    let lab = Lab::new();
    let (shape, tools) = holes();
    let src = lab.operands(std::slice::from_ref(&shape), &[(0, 0)], 192);
    let mut e = lab.d.create_command_encoder(&Default::default());
    let set = lab.classify(&src, true, &mut e);
    let cutters = source(&lab, &tools[..1], &mut e);
    let colors = styles(&shape, 0);
    for op in [Op::Union, Op::Intersection, Op::Difference] {
        let (mut results, published) = lab.publish(&set, op, 48, e, true);
        let out = results.remove(0);
        valid(&out);
        transfer(&out, &shape, &colors, &shape, 0);
        if op == Op::Difference {
            assert!(out.shape.faces.is_empty());
            membership(&out, &shape, std::slice::from_ref(&shape));
        } else {
            assert_eq!((out.volume, out.components, out.genus), (2304., 1, 0));
            membership(&out, &shape, &[]);
        }
        e = lab.d.create_command_encoder(&Default::default());
        let current = recapture(&published, out.boolean.faces, &mut e);
        let (p, _) = pair(
            &lab,
            &current,
            &cutters.solid,
            0,
            out.boolean.faces + 12,
            &mut e,
        );
        let (mut next, _) = lab.publish(&p, Op::Difference, 128, e, true);
        let checked = next.remove(0);
        valid(&checked);
        if op == Op::Difference {
            assert!(checked.shape.faces.is_empty());
        } else {
            assert!((checked.volume - 2288.).abs() < 1e-6);
            membership(&checked, &shape, &tools[..1]);
        }
        e = lab.d.create_command_encoder(&Default::default());
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn repeat_cut_and_retry() {
    let lab = Lab::new();
    let (s, t) = holes();
    let mut e = lab.d.create_command_encoder(&Default::default());
    let a = source(&lab, std::slice::from_ref(&s), &mut e);
    let b = source(&lab, &t[..1], &mut e);
    let freeze = a.solid.pack_with(&b.solid, &mut e).unwrap();
    // Queue a new epoch before using the immutable copy.
    b.solid.encode_capture(&mut e);
    b.solid.encode_validation(&mut e);
    let jobs = app::storage(
        &lab.d,
        "old and wrong epoch",
        &[
            PairJob::new(0, 1, 1, 1).words(),
            PairJob::new(0, 1, 1, 2).words(),
        ],
    );
    let cuts = freeze.intersections(&jobs, 2, 96).unwrap();
    let set = lab.refine(cuts, 2, 24, &mut e);
    let short = lab.select(&set, Op::Difference, 1, e);
    assert_eq!(short[0].boolean.status, S::Capacity);
    assert_eq!(short[1].pairs.status, mopmesh::workgroup::PairStatus::Stale);
    let e = lab.d.create_command_encoder(&Default::default());
    let (out, published) = lab.publish(&set, Op::Difference, short[0].boolean.faces, e, true);
    valid(&out[0]);
    membership(&out[0], &s, &t[..1]);
    let (colors, err) = transfer(&out[0], &s, &styles(&s, 0), &t[0], 1);
    assert_eq!(err, 0.);
    assert!(out[1].shape.faces.is_empty());
    let mut e = lab.d.create_command_encoder(&Default::default());
    let current = recapture(&published, out[0].boolean.faces, &mut e);
    let again = current.pack_with(&b.solid, &mut e).unwrap();
    let j = app::storage(&lab.d, "recut", &PairJob::new(0, 2, 1, 2).words());
    let set = lab.refine(
        again.intersections(&j, 1, 512).unwrap(),
        1,
        out[0].boolean.faces + 12,
        &mut e,
    );
    let (results, _) = lab.publish(&set, Op::Difference, 256, e, true);
    let r = &results[0];
    valid(r);
    assert_eq!((r.components, r.genus), (1, 1));
    assert_eq!(r.volume, out[0].volume);
    membership(r, &s, &t[..1]);
    let (next, err) = transfer(r, &out[0].shape, &colors, &t[0], 2);
    assert_eq!(err, 0.);
    assert!(next.iter().all(|p| p.id != 2));
}

// Rotate a piecewise-linear meridian through the eight corners of
// an octagon. A closed nonzero meridian produces an annular tool.
fn revolution(profile: &[(f32, f32)], closed: bool) -> Shape {
    let mut s = Shape::default();
    let mut rings = Vec::new();
    for &(z, r) in profile {
        let first = s.xyz.len() as u32;
        let mut ring = [first; 8];
        if r == 0. {
            s.xyz.push([24., 24., 24. + z, 1.]);
        } else {
            for (i, [x, y]) in [
                [1., 0.],
                [0.75, 0.75],
                [0., 1.],
                [-0.75, 0.75],
                [-1., 0.],
                [-0.75, -0.75],
                [0., -1.],
                [0.75, -0.75],
            ]
            .into_iter()
            .enumerate()
            {
                ring[i] += i as u32;
                s.xyz.push([24. + r * x, 24. + r * y, 24. + z, 1.]);
            }
        }
        rings.push(ring);
    }
    if closed {
        rings.push(rings[0]);
    }
    for pair in rings.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        for i in 0..8 {
            let j = (i + 1) % 8;
            if a[i] != a[j] {
                s.faces.push([a[i], a[j], b[i]]);
            }
            if b[i] != b[j] {
                s.faces.push([b[i], a[j], b[j]]);
            }
        }
    }
    s
}
const PROFILE: [(f32, f32); 8] = [
    (-8., 0.),
    (-6., 5.),
    (-4., 7.),
    (-1., 8.),
    (1., 8.),
    (4., 7.),
    (6., 5.),
    (8., 0.),
];
const BANDS: [(f32, f32); 3] = [(-4., 5.5), (0., 7.), (4., 5.5)];
pub(super) fn cuts(center: [f32; 3]) -> (Shape, Vec<Shape>, Vec<Point>) {
    let first = revolution(&PROFILE, false);
    let mut tools = BANDS
        .map(|(z, r)| {
            revolution(
                &[(z - 1., r), (z - 1., 9.), (z + 1., 9.), (z + 1., r)],
                true,
            )
        })
        .to_vec();
    let mut centers = Vec::new();
    for i in 0..6 {
        let [mut x, mut y, z] = center;
        for _ in 0..i % 3 {
            (x, y) = (-y, x);
        }
        let center = [x, y, if i < 3 { -z } else { z }];
        centers.push(center.map(f64::from));
        let mut ball = revolution(&[(-0.375, 0.), (0., 0.375), (0.375, 0.)], false);
        for v in &mut ball.xyz {
            for k in 0..3 {
                v[k] += center[k];
            }
        }
        tools.push(ball);
    }
    (first, tools, centers)
}
fn radius(z: f64) -> f64 {
    let h = z.abs();
    if h <= 1. {
        8.
    } else if h <= 4. {
        8. - (h - 1.) / 3.
    } else if h <= 6. {
        11. - h
    } else {
        2.5 * (8. - h)
    }
}
fn carved_volume(n: usize) -> f64 {
    // The cross-sectional area is 3 r^2. Each small octagonal
    // bipyramid is bisected by a single plane of the target.
    let mut sum = 0.;
    for h in -8..8 {
        let z = f64::from(h);
        let (mut a, mut b) = (radius(z), radius(z + 1.));
        for &(mid, r) in BANDS.iter().take(n) {
            if (z + 0.5 - f64::from(mid)).abs() < 1. {
                a = r.into();
                b = r.into();
            }
        }
        sum += a * a + a * b + b * b;
    }
    sum - n.saturating_sub(3) as f64 * 0.375f64.powi(3)
}
fn gauge(x: f64, y: f64) -> f64 {
    x.abs().max(y.abs()) + x.abs().min(y.abs()) / 3.
}
pub(super) fn check_carved(out: &Output, n: usize, centers: &[Point]) {
    assert_eq!((out.components, out.genus), (1, 0));
    carved_membership(&out.shape, out.volume, n, centers);
}
pub(super) fn carved_membership(shape: &Shape, volume: f64, n: usize, centers: &[Point]) {
    let dv = volume - carved_volume(n);
    assert!(dv.abs() < 0.001, "step {n} volume delta {dv}");
    let ts = vertices(shape);
    let mut points = Vec::new();
    for i in 1..=512 {
        points.push(
            [0.2718281828, 0.6180339887, 0.4142135624]
                .map(|a| (f64::from(i) * a).fract() * 17. - 8.5),
        );
    }
    for &c in centers {
        points.push([c[0] * 0.985, c[1] * 0.985, c[2]]);
    }
    for [x, y, z] in points {
        let d = gauge(x, y);
        let want = d < radius(z)
            && !BANDS
                .iter()
                .take(n)
                .any(|&(h, r)| (z - f64::from(h)).abs() < 1. && d > f64::from(r))
            && !centers
                .iter()
                .take(n.saturating_sub(3))
                .any(|&[a, b, c]| gauge(x - a, y - b) + (z - c).abs() < 0.375);
        let actual = super::booleans::winding(&ts, [24. + x, 24. + y, 24. + z]);
        assert!(
            (actual - f64::from(want)).abs() < 1e-6,
            "step {n} at {x} {y} {z}"
        );
    }
}
#[test]
#[ignore = "requires a GPU adapter"]
fn carved_sphere() {
    carve([4.875, 1.875, 5.5], None);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn carved_difficult_cuts() {
    carve([6.5625, 2.8125, 2.5], Some(7));
    carve([6.5, 3., 2.5], None);
    carve([6.640625, 2.765625, 2.3125], None);
}

fn carve(center: [f32; 3], refused: Option<usize>) {
    let lab = Lab::new();
    let (mut shape, tools, centers) = cuts(center);
    let mut e = lab.d.create_command_encoder(&Default::default());
    let cutters = source(&lab, &tools, &mut e);
    let mut current = source(&lab, std::slice::from_ref(&shape), &mut e).solid;
    let mut colors = styles(&shape, 0);
    for (i, tool) in tools.iter().enumerate() {
        let faces = (shape.faces.len() + tool.faces.len()) as u32;
        let (set, _) = pair(&lab, &current, &cutters.solid, i as u32, faces, &mut e);
        let (mut results, published) = lab.publish(&set, Op::Difference, 2048, e, true);
        let out = results.remove(0);
        eprintln!(
            "carved {} candidates={} triangles={} volume={:.8} expected={:.8}",
            i + 1,
            out.pairs.count,
            out.boolean.faces,
            out.volume,
            carved_volume(i + 1)
        );
        if refused == Some(i + 1) {
            assert_eq!(out.boolean.status, S::NoPair);
            assert_eq!(
                out.split.failure.unwrap().1,
                mopmesh::workgroup::RefinementFault::Precision
            );
            assert!(out.shape.faces.is_empty() && out.shape.xyz.is_empty());
            return;
        }
        valid(&out);
        check_carved(&out, i + 1, &centers);
        let (next, error) = transfer(&out, &shape, &colors, tool, i as u32 + 1);
        eprintln!("carved error={error:.10}");
        assert!(error < 0.00001);
        for id in 0..=i as u32 + 1 {
            assert!(next.iter().any(|p| p.id == id));
        }
        colors = next;
        shape = out.shape;
        e = lab.d.create_command_encoder(&Default::default());
        current = recapture(&published, out.boolean.faces, &mut e);
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn transformed_thin_wall() {
    let lab = Lab::new();
    // Coincident top and bottom faces, cut through two original
    // boundary edges, then trim opposite faces to a 1/32 wall.
    // Also try a wall too thin for the triangle frame bound.
    for (scale, turn, width) in [
        (1., false, 1. / 8192.),
        (1., false, 1. / 256.),
        (1., false, 1. / 32.),
        (0.5, true, 1. / 32.),
        (1., false, 1. / 16.),
        (0.5, true, 1. / 16.),
        (2., true, 1. / 16.),
    ] {
        let block = |lo, hi| {
            let mut s = Shape::default().block(lo, hi, false);
            for p in &mut s.xyz {
                let [x, y, z, _] = *p;
                let q = if turn { [24. - y, x, z] } else { [x, y, z] };
                for k in 0..3 {
                    p[k] = q[k] * scale + if turn { 4. } else { 0. };
                }
            }
            s
        };
        let a = block([8.; 3], [16.; 3]);
        let b = [
            block([4., 8., 8.], [12., 16., 16.]),
            block([12. + width, 6., 6.], [17.; 3]),
        ];
        let mut e = lab.d.create_command_encoder(&Default::default());
        let cutters = source(&lab, &b, &mut e);
        let mut current = source(&lab, std::slice::from_ref(&a), &mut e).solid;
        let mut shape = a.clone();
        let mut colors = styles(&shape, 0);
        for i in 0..2 {
            let (set, _) = pair(
                &lab,
                &current,
                &cutters.solid,
                i as u32,
                shape.faces.len() as u32 + 12,
                &mut e,
            );
            let (mut results, published) = lab.publish(&set, Op::Difference, 256, e, true);
            let out = results.remove(0);
            if width == 1. / 8192. && i == 1 {
                assert_eq!(out.boolean.status, S::NoPair);
                assert_eq!(
                    out.split.failure.unwrap().1,
                    mopmesh::workgroup::RefinementFault::Precision
                );
                assert!(out.shape.faces.is_empty());
                break;
            }
            valid(&out);
            assert_eq!((out.components, out.genus), (1, 0));
            let want =
                if i == 0 { 256. } else { 64. * f64::from(width) } * f64::from(scale).powi(3);
            assert!((out.volume - want).abs() < 1e-8);
            membership(&out, &a, &b[..=i]);
            let (next, error) = transfer(&out, &shape, &colors, &b[i], i as u32 + 1);
            assert_eq!(error, 0.);
            shape = out.shape;
            colors = next;
            e = lab.d.create_command_encoder(&Default::default());
            current = recapture(&published, out.boolean.faces, &mut e);
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn second_batch_can_supply_either_operand() {
    let lab = Lab::new();
    let (a, tools) = holes();
    let mut e = lab.d.create_command_encoder(&Default::default());
    let left = source(&lab, &tools[..2], &mut e);
    let right = source(&lab, &[a.clone(), tools[2].clone()], &mut e);
    let all = left.solid.pack_with(&right.solid, &mut e).unwrap();
    let jobs = app::storage(
        &lab.d,
        "permuted",
        &[0, 1, 3].map(|i| PairJob::new(i, 2, 1, 1).words()),
    );
    let set = lab.refine(all.intersections(&jobs, 3, 192).unwrap(), 3, 24, &mut e);
    let (results, published) = lab.publish(&set, Op::ReverseDifference, 64, e, true);
    for (t, o) in tools.iter().zip(&results) {
        valid(o);
        assert_eq!((o.components, o.genus, o.volume), (1, 1, 2288.));
        membership(o, &a, std::slice::from_ref(t));
        transfer(o, t, &styles(t, 1), &a, 0);
    }
    let mut e = lab.d.create_command_encoder(&Default::default());
    let jobs = app::storage(
        &lab.d,
        "right side first",
        &[0, 1, 3].map(|i| PairJob::new(2, i, 1, 1).words()),
    );
    let set = lab.refine(all.intersections(&jobs, 3, 192).unwrap(), 3, 24, &mut e);
    let (other, _) = lab.publish(&set, Op::Difference, 64, e, true);
    for (o, t) in other.iter().zip(&tools) {
        valid(o);
        membership(o, &a, std::slice::from_ref(t));
        assert_eq!((o.components, o.genus, o.volume), (1, 1, 2288.));
        transfer(o, &a, &styles(&a, 0), t, 1);
    }
    // Deliberately insufficient capture budget. Rebase keeps the refusal.
    let mut e = lab.d.create_command_encoder(&Default::default());
    let refused = recapture(&published, 1, &mut e);
    let both = left.solid.pack_with(&refused, &mut e).unwrap();
    let job = app::storage(&lab.d, "refused capture", &PairJob::new(0, 2, 1, 1).words());
    let set = lab.refine(both.intersections(&job, 1, 192).unwrap(), 1, 96, &mut e);
    let out = lab.select(&set, Op::Difference, 128, e);
    assert_ne!(out[0].boolean.status, S::Valid);
    assert!(out[0].shape.faces.is_empty());
}

#[test]
#[ignore = "requires a GPU adapter"]
fn raw_empty_mesh_does_not_retain_a_failed_boolean_status() {
    let lab = Lab::new();
    let (a, tools) = holes();
    let mut e = lab.d.create_command_encoder(&Default::default());
    let left = source(&lab, &[a], &mut e);
    let right = source(&lab, &tools[..1], &mut e);
    let (set, _) = pair(&lab, &left.solid, &right.solid, 0, 24, &mut e);
    let (out, published) = lab.publish(&set, Op::Difference, 1, e, true);
    assert_eq!(out[0].boolean.status, S::Capacity);
    // Diagnostic only. Applications must gate on the report above.
    let mut e = lab.d.create_command_encoder(&Default::default());
    let empty = recapture(&published, 1, &mut e);
    let (set, _) = pair(&lab, &empty, &right.solid, 0, 12, &mut e);
    let out = lab.select(&set, Op::Difference, 32, e);
    assert_eq!(out[0].boolean.status, S::Valid);
    assert!(out[0].shape.faces.is_empty());
}

#[test]
#[ignore = "strict Metal"]
fn indexed_chain_reuses_a_single_capture_and_blocks_failures() {
    use mopmesh::workgroup::{
        BooleanReport, Checks, PairReport, PairStatus, SolidReport, SolidStatus,
    };
    let lab = Lab::new();
    let (a, tools) = holes();
    let mut e = lab.d.create_command_encoder(&Default::default());
    let left = source(&lab, &[a], &mut e);
    let right = source(&lab, &tools[..3], &mut e);
    let (first, _) = pair(&lab, &left.solid, &right.solid, 0, 24, &mut e);
    let intermediate = first
        .pair
        .construct(Op::Difference, 96)
        .unwrap()
        .encode(&mut e);
    let failed = first
        .pair
        .construct(Op::Difference, 1)
        .unwrap()
        .encode(&mut e);
    let plan = intermediate.prepare_geometry().unwrap();
    assert!(plan.checks().is_none());
    let geometry = plan.encode(&mut e);
    let refused = failed.prepare_geometry().unwrap().encode(&mut e);
    let checked = geometry.validate_solid().unwrap();
    let limited = geometry.validate_solid_with_budget(0, 0).unwrap();
    let ids = app::storage(
        &lab.d,
        "two more cutters",
        &[
            PairJob::new(0, 2, 1, 1).words(),
            PairJob::new(0, 3, 1, 1).words(),
        ],
    );
    let mut outputs = Vec::new();
    for pass in 0..3 {
        let source = if pass == 0 {
            &geometry
        } else {
            if pass == 1 {
                checked.encode_validation(&mut e);
            }
            &*checked
        };
        let packed = source.pack_with(&right.solid, &mut e).unwrap();
        let set = lab.refine(packed.intersections(&ids, 2, 1024).unwrap(), 2, 108, &mut e);
        outputs.push(
            set.pair
                .construct(Op::Difference, 160)
                .unwrap()
                .encode(&mut e),
        );
    }
    limited.encode_validation(&mut e);
    let mut failures = Vec::new();
    for source in [&refused, &*limited] {
        let packed = source.pack_with(&right.solid, &mut e).unwrap();
        let cuts = packed.intersections(&ids, 2, 1024).unwrap();
        cuts.encode(&mut e);
        failures.push(cuts);
    }
    let check = outputs[0].validate(Checks::SOLID).unwrap();
    check.encode(&mut e);
    let words = app::finish(
        &lab.d,
        &lab.q,
        e,
        &[
            checked.reports(),
            limited.reports(),
            failures[0].reports(),
            failures[1].reports(),
            check.reports(),
        ],
    );
    let certification = SolidReport::from_bytes(bytemuck::cast_slice(&words[..8])).unwrap();
    assert_eq!(
        (certification.status, certification.epoch),
        (SolidStatus::Solid, 1)
    );
    assert_eq!(
        SolidReport::from_bytes(bytemuck::cast_slice(&words[8..16]))
            .unwrap()
            .status,
        SolidStatus::Budget
    );
    for row in words[16..80].as_chunks::<16>().0 {
        let r = PairReport::from_bytes(bytemuck::cast_slice(row)).unwrap();
        assert!(
            !matches!(r.status, PairStatus::Intersections | PairStatus::Candidates),
            "{r:?}"
        );
    }
    for row in words[80..].as_chunks::<26>().0 {
        let r = mopmesh::workgroup::MeshCheckReport::from_bytes(bytemuck::cast_slice(row)).unwrap();
        assert_eq!(r.passed(), Checks::SOLID, "{r:?}");
    }
    let mut reference = None;
    for output in outputs {
        let e = lab.d.create_command_encoder(&Default::default());
        let words = app::finish(
            &lab.d,
            &lab.q,
            e,
            &[
                output.reports(),
                output.positions(),
                output.triangles(),
                output.origins(),
            ],
        );
        let mut active = words[..32].to_vec();
        for i in 0..2 {
            let r =
                BooleanReport::from_bytes(bytemuck::cast_slice(&words[16 * i..][..16])).unwrap();
            assert_eq!(r.status, S::Indexed);
            let v = 32 + 1920 * i;
            let t = 32 + 3840 + 480 * i;
            let f = 32 + 4800 + 160 * i;
            active.extend_from_slice(&words[v..][..4 * r.vertices as usize]);
            active.extend_from_slice(&words[t..][..3 * r.faces as usize]);
            active.extend_from_slice(&words[f..][..r.faces as usize]);
        }
        if let Some(ref prior) = reference {
            assert_eq!(prior, &active);
        } else {
            reference = Some(active);
        }
    }
}
