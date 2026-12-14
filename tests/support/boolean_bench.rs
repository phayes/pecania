//! Compare two direct cuts at matched capacities. These shortcuts are
//! restricted to the proved extrusion fixtures in tolerance.rs.
use super::super::{
    app,
    booleans::{subdivide, winding},
    chain::{recapture, source, styles, transfer, valid, vertices},
    pairs::Shape,
    trials::{Lab, Operands, Output},
};
use super::{Op, P, S, SQUARE, Section, UNIT, area2, authorize, prism, ring, sampled_distance};
use mopmesh::{
    wgpu,
    workgroup::{PairJob, gpu::PreparedSolid},
};
use std::time::Instant;

// Join two square slabs on their common wall. Remove both copies of
// that wall and weld its columns. Each bore has a separate cap fan.
fn stock(dense: bool) -> Shape {
    let half = prism(&SQUARE, [12., 20.]);
    let mut s = Shape::default();
    for dx in [0., 16.] {
        let mut map = Vec::new();
        for &p in &half.xyz {
            let mut q = p;
            q[0] += dx;
            let id = s.xyz.iter().position(|&v| v == q).unwrap_or_else(|| {
                s.xyz.push(q);
                s.xyz.len() - 1
            });
            map.push(id as u32);
        }
        for &f in &half.faces {
            let t = f.map(|i| map[i as usize]);
            if !t.iter().all(|&v| s.xyz[v as usize][0] == 24.) {
                s.faces.push(t);
            }
        }
    }
    if dense { subdivide(s) } else { s }
}
fn profile(p: &[P], dx: f32) -> Shape {
    let mut s = prism(p, [8., 24.]);
    for q in &mut s.xyz {
        q[0] += dx;
    }
    s
}
fn tool_shapes(p: &[P]) -> [Shape; 2] {
    [profile(p, 0.), profile(p, 16.)]
}
fn removed(p: &[P]) -> f64 {
    4. * f64::from(UNIT).powi(2) * area2(p) as f64
}
fn distance(a: &Shape, b: &Shape, slot: usize) -> f64 {
    let translate = |s: &Shape| {
        let mut result = s.clone();
        for p in &mut result.xyz {
            p[0] -= 16. * slot as f32;
        }
        result
    };
    let (a, b) = (translate(a), translate(b));
    sampled_distance(&a, &b).max(sampled_distance(&b, &a))
}
fn check(out: &Output, profiles: &[&[P]]) {
    assert_eq!(
        out.boolean.status,
        S::Valid,
        "{:?} {:?} {:?} {:?}",
        out.pairs,
        out.split,
        out.labels,
        out.boolean
    );
    assert_eq!((out.components, out.genus), (1, profiles.len() as u32));
    let volume = 4096. - profiles.iter().map(|p| removed(p)).sum::<f64>();
    assert!(
        (out.volume - volume).abs() < 1e-5,
        "{} vs {volume}",
        out.volume
    );
}
fn reference(out: &Output, profiles: &[&[P]]) {
    check(out, profiles);
    valid(out);
    let ts = vertices(&out.shape);
    for j in 0..2 {
        for i in 0..160 {
            let a = i as f64 * std::f64::consts::TAU / 160. + 0.001;
            for r in [0., 3.9, 3.999, 4.1, 8.5] {
                let (x, y) = (r * a.cos(), r * a.sin());
                let inside = profiles.get(j).is_some_and(|p| {
                    (0..p.len()).all(|k| {
                        let [[u, v], [s, t]] = [p[k], p[(k + 1) % p.len()]]
                            .map(|q| q.map(|v| f64::from(v) * f64::from(UNIT)));
                        (s - u) * (y - v) > (t - v) * (x - u)
                    })
                });
                let q = [16. + 16. * j as f64 + x, 16. + y, 15.125];
                let want = !inside && q[0] > 8. && q[0] < 40. && q[1] > 8. && q[1] < 24.;
                assert!((winding(&ts, q) - f64::from(want)).abs() < 1e-5, "{q:?}");
            }
        }
    }
}
const CANDIDATES: u32 = 896;
const SLOTS: u32 = 1152;
const FACES: u32 = 1536;

fn machine(
    lab: &Lab,
    left: &PreparedSolid,
    tools: &PreparedSolid,
    slot: u32,
    mut e: wgpu::CommandEncoder,
) -> (Output, mopmesh::workgroup::gpu::CheckedMesh, u64) {
    let both = left.pack_with(tools, &mut e).unwrap();
    let job = app::storage(
        &lab.d,
        "chain pair",
        &PairJob::new(0, slot + 1, 1, 1).words(),
    );
    let set = lab.refine(
        both.intersections(&job, 1, CANDIDATES).unwrap(),
        1,
        SLOTS,
        &mut e,
    );
    let (mut out, mesh) = lab.publish(&set, Op::Difference, FACES, e, true);
    (out.remove(0), mesh, both.storage_bytes())
}
struct Trial {
    steps: Vec<Output>,
    packed: [u64; 2],
    millis: f64,
    local: Option<Output>,
}
fn run(
    lab: &Lab,
    slab: &Shape,
    p: &[P],
    limit: f32,
    retained: Option<&Operands>,
    audit: bool,
) -> Trial {
    let start = Instant::now();
    let plan = Section::new(p, [8., 24.]).unwrap().plan(limit, &[]);
    let small = &plan.profile;
    let mut e = lab.d.create_command_encoder(&Default::default());
    let fresh;
    let tools = if let Some(c) = retained {
        c
    } else {
        fresh = source(lab, &tool_shapes(small), &mut e);
        &fresh
    };
    let first = source(lab, std::slice::from_ref(slab), &mut e);
    let (a, mesh, pa) = machine(lab, &first.solid, &tools.solid, 0, e);
    check(&a, &[small]);
    let mut e = lab.d.create_command_encoder(&Default::default());
    let next = recapture(&mesh, a.boolean.faces, &mut e);
    let (b, _, pb) = machine(lab, &next, &tools.solid, 1, e);
    check(&b, &[small, small]);
    let millis = start.elapsed().as_secs_f64() * 1000.;
    let mut local = None;
    if audit {
        let tools = tool_shapes(small);
        reference(&a, &[small]);
        reference(&b, &[small, small]);
        let (first, deviation) = transfer(&a, slab, &styles(slab, 0), &tools[0], 1);
        assert!(deviation < 1e-6);
        let (last, deviation) = transfer(&b, &a.shape, &first, &tools[1], 2);
        assert!(deviation < 1e-6);
        for id in 0..3 {
            assert!(last.iter().any(|v| v.id == id));
        }
        if small != p {
            let mut e = lab.d.create_command_encoder(&Default::default());
            let exact = source(lab, &tool_shapes(p), &mut e);
            let (on_current, _, _) = machine(lab, &next, &exact.solid, 1, e);
            reference(&on_current, &[small, p]);
            let (last, err) = transfer(&on_current, &a.shape, &first, &profile(p, 16.), 2);
            assert!(err < 1e-6 && last.iter().any(|v| v.id == 2));
            local = Some(on_current);
        }
    }
    Trial {
        steps: vec![a, b],
        packed: [pa, pb],
        millis,
        local,
    }
}
#[test]
#[ignore = "requires a GPU adapter"]
fn two_bores() {
    let lab = Lab::new();
    for (n, dense) in [(32, false), (32, true), (64, false)] {
        let slab = stock(dense);
        let p = ring(n);
        let base = run(&lab, &slab, &p, 0., None, true);
        eprintln!(
            "peak {n} {dense} original {}",
            peak(&base, &slab, &tool_shapes(&p))
        );
        for limit in [0.03125, 0.125, 0.5] {
            let plan = Section::new(&p, [8., 24.]).unwrap().plan(limit, &[]);
            let result = run(&lab, &slab, &p, limit, None, true);
            eprintln!(
                "peak {n} {dense} {limit} {}",
                peak(&result, &slab, &tool_shapes(&plan.profile))
            );
            let (a, b) = (&result.steps[0], &result.steps[1]);
            let exact = result.local.as_ref().unwrap_or(&base.steps[1]);
            let local = distance(&exact.shape, &b.shape, 1);
            let d1 = distance(&base.steps[0].shape, &a.shape, 0);
            let d2 = distance(&base.steps[1].shape, &b.shape, 1).max(distance(
                &base.steps[1].shape,
                &b.shape,
                0,
            ));
            assert!(
                [d1, d2, local]
                    .iter()
                    .all(|&d| (d - plan.worst).abs() < 1e-6)
            );
            let dv = removed(&p) - removed(&plan.profile);
            assert!((b.volume - exact.volume - dv).abs() < 1e-6);
            assert!((b.volume - base.steps[1].volume - 2. * dv).abs() < 1e-6);
            eprintln!(
                "bores {n} {dense} {limit} {} pts {d1:.9}/{local:.9}/{d2:.9} delta {dv:.9} ms {:.3} packed {:?}",
                plan.profile.len(),
                result.millis,
                result.packed
            );
        }
    }
}

// Reservation model for the benchmark harness. Sum every distinct
// buffer requested in the peak submission and its live source handles.
// For step two also carry the previous publication and its recapture.
use mopmesh::workgroup::{
    Batch, BatchLayout, BuildReport, ContactReport, Counts, DESC_WORDS, HEADER_WORDS,
    InspectionReport, SolidReport, SplitLayout, VertexReport, gpu::Preparation,
};
fn allocation(l: &BatchLayout) -> u64 {
    let s = l.sizes();
    4 * (u64::from(s.mesh_words) + u64::from(s.claim_words.max(1)) + u64::from(s.edit_words.max(1)))
        + 16 * u64::from(s.rows.vertices.max(1))
        + l.meshes().len() as u64 * VertexReport::BYTES as u64
        + 8
}
fn prepare_bytes(l: &BatchLayout, limit: u32) -> u64 {
    let p = Preparation::new(limit)
        .with_features()
        .with_index()
        .storage(l);
    let m = l.meshes().len() as u64;
    let inspect = 24 * u64::from(l.sizes().rows.vertices.max(1));
    let reports = m * (InspectionReport::BYTES + ContactReport::BYTES + SolidReport::BYTES) as u64;
    p.triangles
        + p.captures
        + p.descriptors
        + p.features
        + p.items
        + p.branches
        + p.nodes
        + p.reservations
        + 4 * u64::from(p.levels)
        + 4
        + 16
        + inspect
        + reports
}
fn input_bytes(shapes: &[Shape]) -> u64 {
    let plan = Batch::plan(&shapes.iter().map(Shape::input).collect::<Vec<_>>()).unwrap();
    let l = plan.layout();
    let limit = shapes.iter().map(|s| s.faces.len() as u32).max().unwrap();
    // Conservatively reserve all upload scratch, even edits which can
    // be released as soon as the GpuBatch handle is dropped.
    allocation(l) + prepare_bytes(l, limit)
}
fn destination(jobs: u32, capacity: u32) -> BatchLayout {
    BatchLayout::empty(&vec![
        Counts {
            vertices: 3 * capacity,
            faces: capacity,
            edges: 3 * capacity
        };
        jobs as usize
    ])
    .unwrap()
}
fn published(l: &BatchLayout) -> u64 {
    let m = l.meshes().len() as u64;
    // Output retains the certification bindings, including build,
    // index and solid reports, counts for the operation and provenance.
    allocation(l)
        + 16 * u64::from(l.sizes().rows.faces)
        + 8
        + m * (128 + (BuildReport::BYTES + SolidReport::BYTES) as u64)
}
fn operation(jobs: u32, candidates: u32, slots: u32, capacity: u32, origins: bool) -> u64 {
    let l = destination(jobs, capacity);
    let m = u64::from(jobs);
    let f = u64::from(l.sizes().rows.faces);
    let split = SplitLayout::Compact;
    let pair = 16 * m
        + 8
        + 504 * m * u64::from(candidates)
        + 5 * 64 * m
        + (split.face_bytes() + split.link_bytes() + 12 * u64::from(split.pieces()))
            * m
            * u64::from(slots);
    let prefix = 4 * (HEADER_WORDS as u64 + DESC_WORDS as u64 * m);
    let selection = allocation(&l)
        + prefix
        // allocation already includes 3 vec4f positions per face.
        + (4 + 12 + 16) * f // origins, triangles and corner buckets
        + 8
        + 8 * m
        + m * (192 + BuildReport::BYTES as u64)
        + prepare_bytes(&l, capacity);
    let readback = 4 * 64 * m
        + 48 * f
        + 4 * u64::from(l.sizes().mesh_words)
        + if origins {
            16 * f + 1472 * m * u64::from(slots)
        } else {
            0
        };
    pair + selection + readback
}
fn peak(t: &Trial, slab: &Shape, tools: &[Shape]) -> u64 {
    let inputs = input_bytes(std::slice::from_ref(slab)) + input_bytes(tools) + 32;
    let old = destination(1, FACES);
    let prior = published(&old) + prepare_bytes(&old, t.steps[0].boolean.faces);
    inputs
        + operation(1, CANDIDATES, SLOTS, FACES, true)
        + 12
        + t.packed[0].max(prior + t.packed[1])
}

const REPEATS: usize = 21;
#[cfg(feature = "workgroup-bench")]
#[path = "verification.rs"]
mod verification;
fn percentiles(samples: &mut [f64]) -> (f64, f64) {
    assert_eq!(samples.len(), REPEATS);
    samples.sort_by(f64::total_cmp);
    (
        samples[REPEATS / 2],
        samples[(REPEATS * 95).div_ceil(100) - 1],
    )
}
#[test]
#[ignore = "benchmark, requires a GPU adapter and MOPMESH_BENCH=1"]
fn chain_times() {
    if std::env::var_os("MOPMESH_BENCH").is_none() {
        return;
    }
    let lab = Lab::new();
    let p = ring(32);
    let slab = stock(false);
    let limits = [0., 0.125, 0.5];
    let retained = limits.map(|limit| {
        let plan = Section::new(&p, [8., 24.]).unwrap().plan(limit, &[]);
        let mut e = lab.d.create_command_encoder(&Default::default());
        let tools = source(&lab, &tool_shapes(&plan.profile), &mut e);
        app::finish(&lab.d, &lab.q, e, &[tools.solid.reports()]);
        tools
    });
    let cases = limits.len() * 2;
    let mut times = vec![Vec::new(); cases];
    for round in 0..=REPEATS {
        for j in 0..cases {
            let k = if round % 2 == 0 { j } else { cases - j - 1 };
            let reuse = k % 2 == 1;
            let i = k / 2;
            let trial = run(
                &lab,
                &slab,
                &p,
                limits[i],
                reuse.then_some(&retained[i]),
                false,
            );
            if round == 0 {
                let plan = Section::new(&p, [8., 24.]).unwrap().plan(limits[i], &[]);
                let bytes = peak(&trial, &slab, &tool_shapes(&plan.profile));
                for (step, o) in trial.steps.iter().enumerate() {
                    eprintln!(
                        "ccase {k} {} {} {} {bytes} {} {} {} {} {} {} {}",
                        step + 1,
                        plan.profile.len(),
                        plan.worst,
                        o.pairs.count,
                        o.split_faces,
                        o.cut_vertices,
                        o.boolean.faces,
                        o.volume,
                        o.components,
                        o.genus
                    );
                }
            } else {
                times[k].push(trial.millis);
                eprintln!("ctime {k} {round} {:.6}", trial.millis);
            }
        }
    }
    for (i, t) in times.iter_mut().enumerate() {
        let (med, p95) = percentiles(t);
        eprintln!("cresult {i} {med:.3} {p95:.3}");
    }
}

// The same two through holes in one connected part and a batch of
// two smaller parts. Gap repair requires both independently set limits.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Case {
    Connected,
    Batch,
    Gap,
    Drift,
    Merge,
    Sliver,
    Skim,
}
struct Fixture {
    shapes: Vec<Shape>,
    jobs: Vec<(u32, u32)>,
    operation: Op,
    volume: f64,
    components: u32,
    genus: u32,
    capacity: u32,
    candidates: u32,
}
impl Case {
    fn inputs(self) -> Fixture {
        use Case::*;
        let block = |lo, hi| Shape::default().block(lo, hi, false);
        if matches!(self, Connected | Batch) {
            let p = ring(8);
            let volume = 2048. - removed(&p);
            return if self == Batch {
                let a = prism(&SQUARE, [12., 20.]);
                let b = profile(&p, 0.);
                Fixture {
                    shapes: vec![a.clone(), b.clone(), a, b],
                    jobs: vec![(0, 1), (2, 3)],
                    operation: Op::Difference,
                    volume,
                    components: 1,
                    genus: 1,
                    capacity: 128,
                    candidates: 192,
                }
            } else {
                let [mut a, b] = tool_shapes(&p);
                let start = a.xyz.len() as u32;
                a.xyz.extend(b.xyz);
                a.faces.extend(b.faces.iter().map(|t| t.map(|i| i + start)));
                Fixture {
                    shapes: vec![stock(false), a],
                    jobs: vec![(0, 1)],
                    operation: Op::Difference,
                    volume: 2. * volume,
                    components: 1,
                    genus: 2,
                    capacity: 256,
                    candidates: 384,
                }
            };
        }
        let (a, b, operation, volume, components) = match self {
            Gap | Drift | Merge => {
                let (drift, feature) = match self {
                    Gap => (0., 0.),
                    Drift => (0.5, 0.),
                    _ => (0.5, 1.),
                };
                let close = authorize([drift, feature, 0.5, 1.]) == 1;
                assert_eq!(self == Merge, close);
                (
                    block([8.; 3], [10.; 3]),
                    block([if close { 10. } else { 11. }, 8., 8.], [13., 10., 10.]),
                    Op::Union,
                    if close { 20. } else { 16. },
                    if close { 1 } else { 2 },
                )
            }
            Sliver => {
                let h = 1. / 32.;
                (
                    block([12.; 3], [20.; 3]),
                    {
                        let mut t = block([20. - h, 14., 14.], [22., 18., 18.]);
                        for q in &mut t.xyz {
                            q[0] += (q[2] - 16.) / 1024.;
                        }
                        t
                    },
                    Op::Difference,
                    512. - 16. * f64::from(h),
                    1,
                )
            }
            Skim => {
                let h = 1. / 32.;
                // Tip clips a small pyramid. Its shrinking square
                // cross sections have area 2 r^2.
                let mut tool = Shape {
                    xyz: vec![
                        [16., 16., 20. - h, 1.],
                        [17., 16., 21. - h, 1.],
                        [16., 17., 21. - h, 1.],
                        [15., 16., 21. - h, 1.],
                        [16., 15., 21. - h, 1.],
                        [16., 16., 22. - h, 1.],
                    ],
                    faces: vec![],
                };
                for i in 0..4 {
                    let (a, b) = (1 + i, 1 + (i + 1) % 4);
                    tool.faces.extend([[0, b, a], [5, a, b]]);
                }
                (
                    block([12.; 3], [20.; 3]),
                    tool,
                    Op::Difference,
                    512. - 2. * f64::from(h).powi(3) / 3.,
                    1,
                )
            }
            _ => unreachable!(),
        };
        Fixture {
            shapes: vec![a, b],
            jobs: vec![(0, 1)],
            operation,
            volume,
            components,
            genus: 0,
            capacity: 128,
            candidates: 192,
        }
    }
}
impl Fixture {
    fn validate(&self, case: Case, out: &[Output], audit: bool) {
        assert_eq!(out.len(), self.jobs.len());
        for (i, o) in out.iter().enumerate() {
            assert_eq!(
                o.boolean.status,
                S::Valid,
                "{:?} {:?} {:?} {:?}",
                o.pairs,
                o.split,
                o.labels,
                o.boolean
            );
            assert_eq!((o.components, o.genus), (self.components, self.genus));
            assert!(
                (o.volume - self.volume).abs() < 1e-6,
                "{} vs {}",
                o.volume,
                self.volume
            );
            if audit {
                valid(o);
                let (left, right) = self.jobs[i];
                let (a, b) = (&self.shapes[left as usize], &self.shapes[right as usize]);
                let (_, err) = transfer(o, a, &styles(a, 0), b, 1);
                assert!(err < 1e-5);
                let [x, y] = [a, b].map(vertices);
                let z = vertices(&o.shape);
                // The smallest cut removes less than a millionth
                // of the volume. Always straddle the feature itself.
                let witnesses = match case {
                    Case::Gap | Case::Drift | Case::Merge => {
                        vec![[9., 9., 9.], [10.5, 9., 9.], [12., 9., 9.]]
                    }
                    Case::Sliver => vec![[20. - 1. / 64., 16., 16.], [20. - 1. / 16., 16., 16.]],
                    Case::Skim => vec![[16., 16., 20. - 1. / 64.], [16., 16., 20. - 1. / 16.]],
                    Case::Connected => vec![
                        [16.; 3],
                        [20.25, 16., 16.],
                        [32., 16., 16.],
                        [36.25, 16., 16.],
                    ],
                    Case::Batch => vec![[16.; 3], [20.25, 16., 16.]],
                };
                let general = (1..=128).map(|k| {
                    [0.12763, 0.61803, 0.40173].map(|v| 7. + (v * f64::from(k)).fract() * 19.)
                });
                for p in general.chain(witnesses) {
                    let (la, lb) = (winding(&x, p) > 0.5, winding(&y, p) > 0.5);
                    let want = if self.operation == Op::Union {
                        la || lb
                    } else {
                        la && !lb
                    };
                    assert!((winding(&z, p) - f64::from(want)).abs() < 1e-6, "{p:?}");
                }
            }
        }
    }
}
const CASES: [Case; 7] = [
    Case::Connected,
    Case::Batch,
    Case::Gap,
    Case::Drift,
    Case::Merge,
    Case::Sliver,
    Case::Skim,
];
#[test]
#[ignore = "requires a GPU adapter"]
fn special_cases() {
    let lab = Lab::new();
    for case in CASES {
        let f = case.inputs();
        let src = lab.operands(&f.shapes, &f.jobs, f.candidates);
        let mut e = lab.d.create_command_encoder(&Default::default());
        let set = lab.classify(&src, true, &mut e);
        let (rows, _) = lab.publish(&set, f.operation, f.capacity, e, true);
        let bytes = input_bytes(&f.shapes)
            + operation(
                f.jobs.len() as u32,
                f.candidates,
                src.slots,
                f.capacity,
                true,
            );
        eprintln!("special {case:?} bytes {bytes}");
        f.validate(case, &rows, true);
        for o in rows {
            eprintln!(
                "case {case:?} c={} added={} split={} t={} v={} genus={}",
                o.pairs.count, o.cut_vertices, o.split_faces, o.boolean.faces, o.volume, o.genus
            );
        }
    }
}

#[test]
#[ignore = "benchmark, requires a GPU adapter and MOPMESH_BENCH=1"]
fn case_times() {
    if std::env::var_os("MOPMESH_BENCH").is_none() {
        return;
    }
    let lab = Lab::new();
    for case in CASES {
        let f = case.inputs();
        let frozen = lab.operands(&f.shapes, &f.jobs, f.candidates);
        let mut e = lab.d.create_command_encoder(&Default::default());
        let retained = lab.classify(&frozen, true, &mut e);
        let (warm, _) = lab.publish(&retained, f.operation, f.capacity, e, true);
        f.validate(case, &warm, true);
        let mut samples: [Vec<f64>; 5] = std::array::from_fn(|_| Vec::new());
        for round in 0..=REPEATS {
            for j in 0..5 {
                let mode = if round % 2 == 0 { j } else { 4 - j };
                let timer = Instant::now();
                let mut e = lab.d.create_command_encoder(&Default::default());
                let mut capacity = f.capacity;
                let fresh;
                let job;
                let pair;
                let set =
                    match mode {
                        0 => {
                            // Include planning of this candidate and upload.
                            job = case.inputs();
                            fresh = lab.operands(&job.shapes, &job.jobs, job.candidates);
                            pair = lab.classify(&fresh, true, &mut e);
                            &pair
                        }
                        1 => {
                            pair = lab.classify(&frozen, false, &mut e);
                            &pair
                        }
                        2 => &retained,
                        3 => {
                            job = case.inputs();
                            fresh = lab.operands(&job.shapes, &job.jobs, job.candidates);
                            pair = lab.classify(&fresh, true, &mut e);
                            let short = lab.select(&pair, f.operation, 1, e);
                            assert!(short.iter().all(
                                |o| o.boolean.status == S::Capacity && o.shape.faces.is_empty()
                            ));
                            capacity = short.iter().map(|o| o.boolean.faces).max().unwrap();
                            assert!(capacity <= f.capacity);
                            e = lab.d.create_command_encoder(&Default::default());
                            &pair
                        }
                        _ => {
                            fresh = lab.operands(&f.shapes, &f.jobs, f.candidates);
                            fresh.positions.mark_written(&mut e);
                            fresh.solid.encode_capture(&mut e);
                            fresh.solid.encode_validation(&mut e);
                            let reports = app::finish(&lab.d, &lab.q, e, &[fresh.solid.reports()]);
                            let time = timer.elapsed().as_secs_f64() * 1000.;
                            for row in reports.as_chunks::<8>().0 {
                                let r = mopmesh::workgroup::SolidReport::from_bytes(
                                    bytemuck::cast_slice(row),
                                )
                                .unwrap();
                                assert_eq!(r.status, mopmesh::workgroup::SolidStatus::Solid);
                            }
                            if round != 0 {
                                samples[mode].push(time);
                            }
                            continue;
                        }
                    };
                let (out, _) = lab.publish(set, f.operation, capacity, e, true);
                f.validate(case, &out, false);
                let time = timer.elapsed().as_secs_f64() * 1000.;
                if round != 0 {
                    samples[mode].push(time);
                }
            }
        }
        for (i, t) in samples.iter_mut().enumerate() {
            let (med, p95) = percentiles(t);
            eprintln!("fresult {case:?} {i} {med:.4} {p95:.4}");
        }
    }
}
