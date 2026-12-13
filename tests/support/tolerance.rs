//! Experimental bounded shortcuts on explicit vertical extrusion fixtures.
use super::{
    pairs::Shape,
    trials::{Lab, Output},
};
use mopmesh::workgroup::{BooleanOp as Op, BooleanStatus as S};

type P = [i32; 2];
const UNIT: f32 = 1. / 128.;
const SQUARE: [P; 8] = [
    [1024, 0],
    [1024, 1024],
    [0, 1024],
    [-1024, 1024],
    [-1024, 0],
    [-1024, -1024],
    [0, -1024],
    [1024, -1024],
];
fn ring(n: usize) -> Vec<P> {
    assert!(n >= 8 && n.is_power_of_two());
    (0..n)
        .map(|i| {
            let t = i as f64 * std::f64::consts::TAU / n as f64;
            [t.cos(), t.sin()].map(|x| (512. * x).round() as i32)
        })
        .collect()
}
fn prism(points: &[P], z: [f32; 2]) -> Shape {
    let mut s = Shape::default();
    let n = points.len() as u32;
    for h in z {
        s.xyz.push([16., 16., h, 1.]);
        for &[x, y] in points {
            s.xyz
                .push([16. + x as f32 * UNIT, 16. + y as f32 * UNIT, h, 1.]);
        }
    }
    let top = n + 1;
    for i in 0..n {
        let (a, b) = (i + 1, (i + 1) % n + 1);
        s.faces.extend([
            [0, b, a],
            [top, top + a, top + b],
            [a, b, b + top],
            [a, b + top, a + top],
        ]);
    }
    s
}
fn area2(points: &[P]) -> i64 {
    (0..points.len())
        .map(|i| {
            let a = points[i];
            let b = points[(i + 1) % points.len()];
            i64::from(a[0]) * i64::from(b[1]) - i64::from(a[1]) * i64::from(b[0])
        })
        .sum()
}
fn check_bore(out: &Output, points: &[P]) {
    assert_eq!(
        out.boolean.status,
        S::Valid,
        "{:?} {:?} {:?} {:?}",
        out.pairs,
        out.split,
        out.labels,
        out.boolean
    );
    assert_eq!((out.components, out.genus), (1, 1));
    let expected = 4. * f64::from(UNIT).powi(2) * (area2(&SQUARE) - area2(points)) as f64;
    assert!(
        (expected - out.volume).abs() < 1e-6,
        "{expected} v {}",
        out.volume
    );
    assert_eq!(out.shape.faces.len() as u32, out.boolean.faces);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn through_cut() {
    let lab = Lab::new();
    for n in [8, 16, 32, 64] {
        let p = ring(n);
        let operands = lab.operands(
            &[prism(&SQUARE, [12., 20.]), prism(&p, [8., 24.])],
            &[(0, 1)],
            8192,
        );
        let out = lab
            .run(&operands, Op::Difference, 1024, true)
            .pop()
            .unwrap();
        eprintln!(
            "{n} {:?} {} {:?} {} {:?}",
            out.pairs.status,
            out.pairs.count,
            out.split.pieces,
            out.boolean.faces,
            out.split.failure
        );
        check_bore(&out, &p);
    }
}

// 0 use original, 1 accept this local edit, 2 bad input.
fn authorize([max_deviation, feature_tolerance, bound, width]: [f32; 4]) -> u32 {
    if ![max_deviation, feature_tolerance, bound, width]
        .iter()
        .all(|&v| v == 0. || (v.is_normal() && (0. ..=1073741824.).contains(&v)))
    {
        return 2;
    }
    u32::from(max_deviation > 0. && bound <= max_deviation && width <= feature_tolerance)
}

fn decisions(lab: &Lab, rows: &[[f32; 4]]) -> Vec<u32> {
    use super::app;
    use mopmesh::wgpu;
    let d = &lab.d;
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/shaders");
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("tolerance trial"),
        source: wgpu::ShaderSource::Wgsl(app::shader_from(path, "flat_tolerance").into()),
    });
    let input = app::storage(d, "controls", rows);
    let out = app::storage(d, "decisions", &vec![u32::MAX; rows.len()]);
    let mut e = d.create_command_encoder(&Default::default());
    app::Kernel::new(d, &module, "decide", None)
        .bind(&[(0, &input), (1, &out)])
        .encode(&mut e, (rows.len() as u32).div_ceil(64));
    let gpu = app::finish(d, &lab.q, e, &[&out]);
    assert_eq!(gpu, rows.iter().copied().map(authorize).collect::<Vec<_>>());
    gpu
}

fn det(a: P, b: P, p: P) -> i64 {
    i64::from(b[0] - a[0]) * i64::from(p[1] - a[1])
        - i64::from(b[1] - a[1]) * i64::from(p[0] - a[0])
}

#[derive(Debug, Clone, Copy)]
struct Envelope {
    bound_ticks: u32,
    numerator: u64,
    denominator: u64,
}
impl Envelope {
    fn distance(self) -> f64 {
        f64::from(UNIT) * (self.numerator as f64 / self.denominator as f64).sqrt()
    }
}

// Every omitted vertex must project onto the chord. Squared distance
// is a rational with the same denominator along the entire chain.
fn envelope(p: &[P], start: usize, end: usize) -> Option<Envelope> {
    let a = p[start];
    let b = p[end % p.len()];
    // Both caps use a fan. Keep its center strictly inside every replacement.
    if det(a, b, [0, 0]) <= 0 {
        return None;
    }
    let d = [0, 1].map(|k| i64::from(b[k] - a[k]));
    let den = d[0] * d[0] + d[1] * d[1];
    let mut area = 0i64;
    for &v in &p[start + 1..end] {
        let dot = d[0] * i64::from(v[0] - a[0]) + d[1] * i64::from(v[1] - a[1]);
        if !(0..=den).contains(&dot) {
            return None;
        }
        area = area.max(det(a, b, v).abs());
    }
    let numerator = (area * area) as u64;
    let denominator = den as u64;
    let low = (numerator / denominator).isqrt();
    let bound_ticks = (low + u64::from(low * low * denominator < numerator)) as u32;
    Some(Envelope {
        bound_ticks,
        numerator,
        denominator,
    })
}

struct Section<'a> {
    p: &'a [P],
    clearance: i32,
    cached: std::collections::BTreeMap<(usize, usize), Option<Envelope>>,
}
#[derive(Debug, PartialEq)]
struct Plan {
    profile: Vec<P>,
    worst: f64,
    bound: f32,
    restored: u32,
}

impl<'a> Section<'a> {
    fn new(p: &'a [P], z: [f32; 2]) -> Option<Self> {
        if p.len() < 8
            || p.len() > 128
            || !p.len().is_power_of_two()
            || !z[0].is_finite()
            || !z[1].is_finite()
            || z[0] >= 12.
            || z[1] <= 20.
            || p.iter().flatten().any(|v| v.unsigned_abs() >= 1024)
        {
            return None;
        }
        // Strict convexity, counterclockwise winding, center interior.
        for (i, &a) in p.iter().enumerate() {
            let b = p[(i + 1) % p.len()];
            if a == b
                || det(a, b, [0, 0]) <= 0
                || p.iter()
                    .enumerate()
                    .any(|(j, &v)| j != i && j != (i + 1) % p.len() && det(a, b, v) <= 0)
            {
                return None;
            }
        }
        let clearance = 1024 - p.iter().flatten().map(|x| x.abs()).max()?;
        Some(Self {
            p,
            clearance,
            cached: Default::default(),
        })
    }
    fn prepare(&mut self) {
        let mut step = self.p.len() / 8;
        while step > 1 {
            for start in (0..self.p.len()).step_by(step) {
                self.cached
                    .insert((start, start + step), envelope(self.p, start, start + step));
            }
            step /= 2;
        }
    }
    fn plan(&self, max_deviation: f32, locked: &[usize]) -> Plan {
        let mut result = Plan {
            profile: vec![],
            worst: 0.,
            bound: 0.,
            restored: 0,
        };
        let step = self.p.len() / 8;
        for i in 0..8 {
            self.choose(i * step, (i + 1) * step, max_deviation, locked, &mut result);
        }
        result
    }
    fn choose(&self, start: usize, end: usize, limit: f32, locked: &[usize], out: &mut Plan) {
        if start + 1 == end {
            out.profile.push(self.p[start]);
            return;
        }
        let e = self
            .cached
            .get(&(start, end))
            .copied()
            .unwrap_or_else(|| envelope(self.p, start, end));
        if let Some(e) = e
            && e.bound_ticks < self.clearance as u32
            && !locked.iter().any(|&v| start < v && v < end)
            && authorize([limit, 0., e.bound_ticks as f32 * UNIT, 0.]) == 1
        {
            out.profile.push(self.p[start]);
            out.worst = out.worst.max(e.distance());
            out.bound = out.bound.max(e.bound_ticks as f32 * UNIT);
            return;
        }
        out.restored += 1;
        let mid = (start + end) / 2;
        self.choose(start, mid, limit, locked, out);
        self.choose(mid, end, limit, locked, out);
    }
}

#[test]
fn chord_bounds_are_local_conservative_and_reusable() {
    // The original polygon contains the fan center. Removing its
    // leftmost point would put the center outside the new profile.
    let mut shifted = ring(16)
        .into_iter()
        .map(|[x, y]| [x / 2 + 248, y / 2])
        .collect::<Vec<_>>();
    shifted.rotate_left(1);
    let edge = Section::new(&shifted, [8., 24.]).unwrap().plan(1., &[]);
    assert!(edge.profile.contains(&[-8, 0]));
    assert_eq!(edge.profile.len(), 9);
    assert!((0..edge.profile.len()).all(|i| det(
        edge.profile[i],
        edge.profile[(i + 1) % edge.profile.len()],
        [0, 0]
    ) > 0));
    for n in [16, 32, 64] {
        let p = ring(n);
        let fresh = Section::new(&p, [8., 24.]).unwrap();
        let mut cached = Section::new(&p, [8., 24.]).unwrap();
        cached.prepare();
        let largest = cached.plan(1., &[]);
        assert_eq!(largest.profile, ring(8));
        let width = largest.bound;
        let protected = cached.plan(width, &[1]);
        assert!(protected.profile.contains(&p[1]));
        assert!(protected.profile.len() > 8 && protected.profile.len() < n);
        for limit in [0., width.next_down(), width, width.next_up(), 1.] {
            let plan = fresh.plan(limit, &[]);
            assert_eq!(plan, cached.plan(limit, &[]));
            assert!(plan.bound <= limit && plan.worst <= f64::from(plan.bound));
            assert_eq!(plan.profile.len() == 8, limit >= width);
            if limit == 0. {
                assert_eq!(plan.profile, p);
            }
        }
        assert!(Section::new(&p, [8., 19.]).is_none());
        let mut thin = p.clone();
        for a in &mut thin {
            a[0] = a[0] / 2 + 384;
        }
        assert!(Section::new(&thin, [8., 24.]).is_none()); // no longer contains center
        let thin = ring(n)
            .into_iter()
            .map(|v| v.map(|x| (1.998 * x as f64).round() as i32))
            .collect::<Vec<_>>();
        let near = Section::new(&thin, [8., 24.]).unwrap();
        assert_eq!(near.plan(1., &[]).profile, thin); // one tick of separation
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn threshold_sweeps_for_gap_and_through_hole() {
    let lab = Lab::new();
    let mut policy = vec![
        [0.4, 1., 0.5, 1.],
        [0.5, 1., 0.5, 1.],
        [0.1, 0.1, 0.005, 0.01],
        [0., 1., 0., 1.],
        [f32::NAN, 1., 0., 0.],
        [1., -1., 0., 0.],
        [f32::from_bits(1), 0., 0., 0.],
    ];
    for w in [0.01f32, 0.125, 1., 4.] {
        let d = w / 2.;
        for max in [d.next_down(), d, d.next_up()] {
            for feature in [w.next_down(), w, w.next_up()] {
                policy.push([max, feature, d, w]);
            }
        }
    }
    let section = ring(64);
    let mut level = Section::new(&section, [8., 24.]).unwrap();
    level.prepare();
    for proof in level.cached.values().flatten() {
        let d = proof.bound_ticks as f32 * UNIT;
        for max in [d.next_down(), d, d.next_up()] {
            policy.push([max, 0., d, 0.]);
        }
    }
    let answers = decisions(&lab, &policy);
    assert_eq!(&answers[..7], &[0, 1, 1, 0, 2, 2, 2]);
    for i in 0..4 {
        assert_eq!(&answers[7 + 9 * i..][..9], &[0, 0, 0, 0, 1, 1, 0, 1, 1]);
    }
    for threshold in answers[43..].as_chunks::<3>().0 {
        assert_eq!(threshold, &[0, 1, 1]);
    }

    // The two certificates are analytic and specific to these families.
    // Use the left face for the vanishing seam. The changed volume lies
    // within half the gap of the nearer original face, even for a seam
    // whose midpoint cannot be represented on the combined grid.
    // A plug omits the cutter of the declared straight square through-hole.
    let original = lab.operands(
        &[
            Shape::default().block([-2., 0., 0.], [0., 2., 2.], false),
            Shape::default().block([1., 0., 0.], [3., 2., 2.], true),
        ],
        &[(0, 1)],
        160,
    );
    let mut encoder = lab.d.create_command_encoder(&Default::default());
    let retained = lab.classify(&original, true, &mut encoder);
    let unedited = lab.select(&retained, Op::Union, 96, encoder);
    assert_eq!(unedited[0].boolean.status, S::Valid);
    assert_eq!(unedited[0].components, 2);
    for op in [Op::Union, Op::Difference] {
        let mut shapes = vec![];
        let mut jobs = vec![];
        let mut expected = vec![];
        for (i, &[_, _, drift, width]) in policy[..43].iter().enumerate() {
            if (3..7).contains(&i) || (op == Op::Difference && (width < 0.125 || width > 1.)) {
                continue;
            }
            assert_eq!(drift * 2., width);
            let change = answers[i] == 1;
            let first = shapes.len() as u32;
            jobs.push((first, first + 1));
            if op == Op::Union {
                let end = width + 2.;
                shapes.push(Shape::default().block([-2., 0., 0.], [0., 2., 2.], false));
                shapes.push(Shape::default().block(
                    [if change { 0. } else { width }, 0., 0.],
                    [end, 2., 2.],
                    true,
                ));
                let volume =
                    4. * (2. + f64::from(end) - if change { 0. } else { f64::from(width) });
                expected.push((if change { 1 } else { 2 }, 0, volume));
            } else {
                let r = width / 2.;
                shapes.push(Shape::default().block([-2.; 3], [2.; 3], false));
                shapes.push(if change {
                    Shape::default()
                } else {
                    Shape::default().block([-r, -r, -4.], [r, r, 4.], false)
                });
                expected.push((
                    1,
                    u32::from(!change),
                    64. - if change {
                        0.
                    } else {
                        4. * f64::from(width).powi(2)
                    },
                ));
            }
        }
        let operands = lab.operands(&shapes, &jobs, 160);
        let outputs = lab.run(&operands, op, 96, true);
        for (i, (o, (components, genus, v))) in outputs.iter().zip(expected).enumerate() {
            assert_eq!(
                o.boolean.status,
                S::Valid,
                "{op:?} {i} {:?} {:?} {:?}",
                o.pairs,
                o.split,
                o.labels
            );
            assert_eq!((o.components, o.genus), (components, genus));
            assert!((o.volume - v).abs() < 1e-7, "{i}: {} {v}", o.volume);
        }
        if op == Op::Union {
            // The derivative for the unit-gap merge has an extended B.
            // The retained original classification must still return the old B.
            let derivative = lab.run(&operands, Op::ReverseDifference, 96, false);
            let original = lab.select(
                &retained,
                Op::ReverseDifference,
                96,
                lab.d.create_command_encoder(&Default::default()),
            );
            for (o, x, v) in [(&derivative[1], 0., 12.), (&original[0], 1., 8.)] {
                assert_eq!(o.boolean.status, S::Valid);
                assert!((o.volume - v).abs() < 1e-7);
                assert_eq!(
                    o.shape
                        .xyz
                        .iter()
                        .map(|p| p[0])
                        .fold(f32::INFINITY, f32::min),
                    x
                );
            }
        }
    }
}

// Post-cut baseline for this fixture only. Retain actual vertices from
// the Boolean's two rims and outer corners, rebuild the wall strips,
// then triangulate each annular sector with a fan from its outer start.
fn simplify_bore(exact: &Shape, profile: &[P]) -> Shape {
    let mut s = Shape::default();
    for z in [12., 20.] {
        for &[x, y] in SQUARE.iter().chain(profile) {
            let p = [16. + x as f32 * UNIT, 16. + y as f32 * UNIT, z];
            s.xyz.push(*exact.xyz.iter().find(|v| v[..3] == p).unwrap());
        }
    }
    let n = profile.len() as u32;
    let top = 8 + n;
    let inner = |i: u32| 8 + i % n;
    for i in 0..n {
        let (a, b) = (inner(i), inner(i + 1));
        s.faces.extend([[a, b + top, b], [a, a + top, b + top]]);
    }
    let mut anchors = ring(8)
        .iter()
        .map(|q| profile.iter().position(|p| p == q).unwrap() as u32)
        .collect::<Vec<_>>();
    anchors.push(n);
    for (i, w) in anchors.windows(2).enumerate() {
        let i = i as u32;
        let j = (i + 1) % 8;
        s.faces.extend([[i, j, j + top], [i, j + top, i + top]]);
        let mut cap = |a, b, c| s.faces.extend([[a, c, b], [a + top, b + top, c + top]]);
        cap(i, j, inner(w[1]));
        for k in w[0]..w[1] {
            cap(i, inner(k + 1), inner(k));
        }
    }
    s
}

fn check_profile(shape: &Shape, profile: &[P]) {
    // Independent geometric check of the published sheet locations.
    // Every vertex must lie on a cap, the outer wall or a retained chord.
    // The through-cuts here intersect at exactly representable fractions.
    let inside = |a: P, b: P, v: P| det(a, b, v) >= 0;
    for face in &shape.faces {
        let xyz = face.map(|i| shape.xyz[i as usize]);
        let points = xyz.map(|p| {
            [0, 1].map(|k| {
                let ticks = (p[k] - 16.) * (4. / UNIT);
                assert_eq!(ticks.fract(), 0.);
                ticks as i32
            })
        });
        assert!(xyz.iter().all(|p| (12. ..=20.).contains(&p[2])));
        assert!(points.iter().flatten().all(|v| v.abs() <= 4096));
        let mut bore = false;
        let mut outside = [false; 3];
        for i in 0..profile.len() {
            let [a, b] = [profile[i], profile[(i + 1) % profile.len()]].map(|p| p.map(|x| x * 4));
            bore |= points.iter().all(|&v| det(a, b, v) == 0);
            for k in 0..3 {
                outside[k] |= inside(b, a, points[k]);
            }
        }
        assert!(outside.into_iter().all(|b| b));
        let cap = [12., 20.].iter().any(|&z| xyz.iter().all(|p| p[2] == z));
        let side = (0..2).any(|k| {
            [-4096, 4096]
                .iter()
                .any(|&x| points.iter().all(|p| p[k] == x))
        });
        assert!(cap || side || bore);
    }
}

// Recover the actual top of the bore without using its source profile.
// Compare both directions to a segment soup, including all vertices.
fn rim(s: &Shape) -> Vec<[[f64; 2]; 2]> {
    let mut edges = vec![];
    for face in &s.faces {
        let points = face.map(|i| s.xyz[i as usize]);
        if !points
            .iter()
            .all(|p| (p[0] - 16.).abs() <= 4. && (p[1] - 16.).abs() <= 4.)
        {
            continue;
        }
        let top = points
            .into_iter()
            .filter(|v| v[2] == 20.)
            .map(|p| [p[0] as f64, p[1] as f64])
            .collect::<Vec<_>>();
        if let [a, b] = top[..] {
            edges.push([a, b]);
        }
    }
    assert!(!edges.is_empty());
    edges
}

fn sampled_distance(src: &Shape, dst: &Shape) -> f64 {
    let target = rim(dst);
    let mut worst = 0f64;
    for [a, b] in rim(src) {
        for t in 0..=8 {
            let [x, y] = [0, 1].map(|i| a[i] + (b[i] - a[i]) * t as f64 / 8.);
            let nearest = target
                .iter()
                .map(|&[[u, v], [r, s]]| {
                    let (dx, dy) = (r - u, s - v);
                    let t = (((x - u) * dx + (y - v) * dy) / (dx * dx + dy * dy)).clamp(0., 1.);
                    (x - u - dx * t).hypot(y - v - dy * t)
                })
                .fold(f64::INFINITY, f64::min);
            worst = worst.max(nearest);
        }
    }
    worst
}

fn prepare(lab: &Lab, p: &[P]) -> super::trials::Operands {
    lab.operands(
        &[prism(&SQUARE, [12., 20.]), prism(p, [8., 24.])],
        &[(0, 1)],
        64 + 8 * p.len() as u32,
    )
}

fn bore(lab: &Lab, src: &super::trials::Operands, p: &[P], capture: bool) -> Output {
    let out = lab
        .run(src, Op::Difference, 32 + 8 * p.len() as u32, capture)
        .pop()
        .unwrap();
    check_bore(&out, p);
    out
}

#[test]
#[ignore = "requires a GPU adapter"]
fn adaptive_cuts_preserve_the_hole_and_lock_seams() {
    let lab = Lab::new();
    let p = ring(64);
    let mut cache = Section::new(&p, [8., 24.]).unwrap();
    cache.prepare();
    let baseline = prepare(&lab, &p);
    let exact = bore(&lab, &baseline, &p, true);
    check_profile(&exact.shape, &p);
    for (limit, locks) in [
        (0.03125, &[][..]),
        (0.125, &[]),
        (0.5, &[]),
        (0.5, &[1, 31]),
    ] {
        let plan = cache.plan(limit, locks);
        assert!(plan.bound <= limit);
        assert!(locks.iter().all(|&i| plan.profile.contains(&p[i])));
        let q = &plan.profile;
        let candidate = bore(&lab, &prepare(&lab, q), q, true);
        let post = simplify_bore(&exact.shape, q);
        lab.certify(&post);
        check_profile(&post, q);
        check_profile(&candidate.shape, q);
        for actual in [&candidate.shape, &post] {
            let forward = sampled_distance(&exact.shape, actual);
            let reverse = sampled_distance(actual, &exact.shape);
            assert!((forward - plan.worst).abs() < 1e-10);
            assert!(reverse <= f64::from(plan.bound));
            eprintln!("actual displacement {forward} {reverse}");
        }
        assert!(candidate.pair_bytes < exact.pair_bytes);
        assert!((candidate.volume - super::trials::volume(&post)).abs() < 1e-6);
        assert!(candidate.volume > exact.volume);
        eprintln!(
            "limit={limit} locks={locks:?} n={} max={} bound={} restored={} added={} segments={} pair_bytes={}",
            q.len(),
            plan.worst,
            plan.bound,
            plan.restored,
            candidate.volume - exact.volume,
            candidate.pairs.segments,
            candidate.pair_bytes
        );
    }
    // The original prepared operands are still usable after every edit.
    let again = bore(&lab, &baseline, &p, false);
    assert_eq!(again.volume, exact.volume);
    for n in [8, 32, 64] {
        let p = ring(n);
        let slab = super::booleans::subdivide(prism(&SQUARE, [12., 20.]));
        let src = lab.operands(&[slab, prism(&p, [8., 24.])], &[(0, 1)], 4096);
        let result = lab.run(&src, Op::Difference, 1024, true).pop().unwrap();
        eprintln!(
            "subdivided n={n} candidates={} triangles={}",
            result.pairs.count, result.boolean.faces
        );
        check_bore(&result, &p);
    }
}

#[test]
#[ignore = "requires a GPU adapter and MOPMESH_BENCH=1"]
fn time_bores() {
    use std::time::Instant;
    if std::env::var_os("MOPMESH_BENCH").is_none() {
        return;
    }
    const REPEATS: usize = 21;
    const LIMITS: [f32; 4] = [0., 0.03125, 0.125, 0.5];
    let lab = Lab::new();
    let p = ring(64);
    let mut cached = Section::new(&p, [8., 24.]).unwrap();
    cached.prepare();
    let dense = std::env::var_os("MOPMESH_DENSE").is_some();
    let (slot_limit, candidate_limit, output_limit) = if dense {
        (384, 704, 624)
    } else {
        (288, 576, 544)
    };
    let equal_capacity = |profile: &[P]| {
        let slab = prism(&SQUARE, [12., 20.]);
        let slab = if dense {
            super::booleans::subdivide(slab)
        } else {
            slab
        };
        let mut src = lab.operands(
            &[slab, prism(profile, [8., 24.])],
            &[(0, 1)],
            candidate_limit,
        );
        src.slots = slot_limit;
        src
    };
    let run = |input: &super::trials::Operands, profile: &[P], capture| {
        let o = lab
            .run(input, Op::Difference, output_limit, capture)
            .pop()
            .unwrap();
        check_bore(&o, profile);
        o
    };
    let prepared = LIMITS.map(|limit| {
        let plan = cached.plan(limit, &[]);
        let src = equal_capacity(&plan.profile);
        let o = run(&src, &plan.profile, true);
        eprintln!(
            "level {} c={} v={} f={} bytes={} volume={}",
            plan.profile.len(),
            o.pairs.count,
            o.pairs.segments,
            o.boolean.faces,
            o.pair_bytes,
            o.volume
        );
        (plan, src)
    });
    let modes = ["fresh", "reuse", "post-fresh", "post-reuse", "levels-fresh"];
    let jobs = (0..LIMITS.len())
        .flat_map(|i| (0..if i == 0 { 2 } else { modes.len() }).map(move |m| (i, m)))
        .collect::<Vec<_>>();
    let mut times = vec![vec![]; jobs.len()];
    let mut certification = times.clone();
    // Rotate starting point and reverse order to interleave work, with one warmup.
    for rep in 0..=REPEATS {
        for j in 0..jobs.len() {
            let index = (5 * rep + if rep % 2 == 0 { j } else { jobs.len() - 1 - j }) % jobs.len();
            let (i, m) = jobs[index];
            let limit = LIMITS[i];
            let start = Instant::now();
            let post = matches!(m, 2 | 3);
            let reuse = matches!(m, 1 | 3);
            let plan = if i == 0 {
                None
            } else if reuse {
                Some(cached.plan(limit, &[]))
            } else {
                let mut section = Section::new(&p, [8., 24.]).unwrap();
                if m == 4 {
                    section.prepare();
                }
                Some(section.plan(limit, &[]))
            };
            let profile = plan.as_ref().map_or(p.as_slice(), |x| x.profile.as_slice());
            let cut = if post { &p[..] } else { profile };
            let src;
            let input = if reuse {
                let (expected, ready) = &prepared[if post { 0 } else { i }];
                assert_eq!(expected.profile, cut);
                ready
            } else {
                src = equal_capacity(cut);
                &src
            };
            let o = run(input, cut, !reuse);
            let mut check = 0.;
            if post {
                let shape = simplify_bore(&o.shape, profile);
                let before = Instant::now();
                lab.certify(&shape);
                check = before.elapsed().as_secs_f64() * 1000.;
                let v = super::trials::volume(&shape);
                assert!(
                    (v - 4. * f64::from(UNIT).powi(2) * (area2(&SQUARE) - area2(profile)) as f64)
                        .abs()
                        < 1e-6
                );
            }
            if rep > 0 {
                times[index].push(start.elapsed().as_secs_f64() * 1000.);
                certification[index].push(check);
            }
        }
        eprintln!("completed repetition {rep}");
    }
    for (((i, m), mut v), mut checks) in jobs.into_iter().zip(times).zip(certification) {
        v.sort_by(f64::total_cmp);
        checks.sort_by(f64::total_cmp);
        eprintln!(
            "bore,{},{},{:.3},{:.3},{:.3},{:.3},{:.3}",
            prepared[i].0.profile.len(),
            modes[m],
            v[REPEATS / 2],
            v[(95 * REPEATS).div_ceil(100) - 1],
            v[0],
            v[REPEATS - 1],
            checks[REPEATS / 2]
        );
    }
}

#[path = "boolean_bench.rs"]
mod comparison;
