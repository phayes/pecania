//! Solid diagnostics and signed queries on prepared surfaces.
#[path = "../examples/support/workgroup.rs"]
#[allow(dead_code, unused_imports)]
mod app;
#[path = "support/sign_comparison.rs"]
mod sign_comparison;
use mopmesh::workgroup::{
    Batch, DistanceHit, DistanceJob, MeshInput, PointJob, PreparedReport, QueryHit, QueryStatus,
    Region, SolidReport, SolidStatus as S, gpu::Preparation,
};

const CONTOUR: [[f32; 2]; 6] = [[0., 0.], [3., 0.], [3., 1.], [1., 1.], [1., 3.], [0., 3.]];

fn elbow() -> Shape {
    let mut s = Shape::default();
    for z in [-1., 1.] {
        s.xyz.extend(CONTOUR.map(|[x, y]| [x, y, z, 1.]));
    }
    for [i, j, k] in [[0, 1, 3], [1, 2, 3], [0, 3, 5], [3, 4, 5]] {
        s.faces.extend([[i, k, j], [6 + i, 6 + j, 6 + k]]);
    }
    for i in 0..6 {
        let j = (i + 1) % 6;
        s.faces.extend([[i, j, j + 6], [i, j + 6, i + 6]]);
    }
    s
}

fn elbow_distance([x, y, z]: [f32; 3]) -> f32 {
    let mut distance = f32::MAX;
    for (i, &[a, b]) in CONTOUR.iter().enumerate() {
        let [c, d] = CONTOUR[(i + 1) % 6];
        let dx = x - x.clamp(a.min(c), a.max(c));
        let dy = y - y.clamp(b.min(d), b.max(d));
        distance = distance.min(dx.hypot(dy));
    }
    let inside = (0.0..=3.).contains(&x) && (0.0..=3.).contains(&y) && (x <= 1. || y <= 1.);
    let lateral = if inside { -distance } else { distance };
    let cap = z.abs() - 1.;
    lateral.max(0.).hypot(cap.max(0.)) + lateral.max(cap).min(0.)
}

fn cube_distance(p: [f32; 3], center: [f32; 3], size: f32) -> f32 {
    let [x, y, z] = [0, 1, 2].map(|i| (p[i] - center[i]).abs() - size);
    x.max(0.).hypot(y.max(0.)).hypot(z.max(0.)) + x.max(y).max(z).min(0.)
}

// Project onto the l1 ball. Depending on the number of coordinates
// above the threshold, the projection lies on a face, edge or vertex.
fn octa_distance(p: [f32; 3], r: f32) -> f32 {
    let mut q = p.map(f32::abs);
    q.sort_by(|a, b| b.total_cmp(a));
    let [x, y, z] = q;
    let plane = x + y + z - r;
    if plane <= 3. * z {
        return plane / 3f32.sqrt();
    }
    let edge = x + y - r;
    if edge <= 2. * y {
        return (edge / 2f32.sqrt()).hypot(z);
    }
    (x - r).hypot(y).hypot(z)
}

#[derive(Default, Clone)]
struct Shape {
    faces: Vec<[u32; 3]>,
    xyz: Vec<[f32; 4]>,
}

impl Shape {
    fn octa(mut self, r: f32, inward: bool) -> Self {
        let base = self.xyz.len() as u32;
        for i in 0..3 {
            for a in [r, -r] {
                let mut p = [0., 0., 0., 1.];
                p[i] = a;
                self.xyz.push(p);
            }
        }
        for bits in 0..8u32 {
            let mut f = [0, 1, 2].map(|k| base + 2 * k + ((bits >> k) & 1));
            if (bits.count_ones() % 2 != 0) != inward {
                f.swap(1, 2);
            }
            self.faces.push(f);
        }
        self
    }
    fn cube(mut self, center: [f32; 3], radius: f32, inward: bool) -> Self {
        let first = self.xyz.len() as u32;
        for i in 0..8 {
            let [x, y, z] =
                [0, 1, 2].map(|j| center[j] + if i & (1 << j) == 0 { -radius } else { radius });
            self.xyz.push([x, y, z, 1.]);
        }
        let faces = [
            [0, 2, 1],
            [1, 2, 3],
            [4, 5, 6],
            [5, 7, 6],
            [0, 4, 2],
            [2, 4, 6],
            [1, 3, 5],
            [5, 3, 7],
            [0, 1, 4],
            [1, 5, 4],
            [2, 6, 3],
            [3, 6, 7],
        ];
        self.faces.extend(
            faces
                .map(|[a, b, c]| if inward { [a, c, b] } else { [a, b, c] })
                .map(|f| f.map(|v| v + first)),
        );
        self
    }
    fn input(&self) -> MeshInput<'_> {
        MeshInput::new(self.xyz.len() as u32, &self.faces)
    }
}

fn fixture() -> Vec<Shape> {
    let outer = Shape::default().cube([0.; 3], 4., false);
    let cavity = outer.clone().cube([0.; 3], 2., true);
    let mut open = outer.clone();
    open.faces.pop();
    let mut bad = outer.clone();
    bad.xyz[0][2] = f32::NAN;
    let mut collapsed = outer.clone();
    collapsed.xyz[0] = collapsed.xyz[1];
    vec![
        outer.clone(),
        Shape::default().cube([0.; 3], 4., true),
        cavity.clone(),
        outer.clone().cube([0.; 3], 2., false),
        cavity.cube([0.; 3], 1., false),
        outer.clone().cube([8., 0., 0.], 1., false),
        outer.clone().cube([4., 1., 0.], 1., false),
        open,
        Shape::default(),
        bad,
        collapsed,
        Shape::default().cube([8388608., 0., 0.], 4., false),
    ]
}

fn read<T, const SIZE: usize>(words: &[u32], parse: fn(&[u8]) -> Option<T>) -> Vec<T> {
    let (rows, tail) = bytemuck::cast_slice(words).as_chunks::<SIZE>();
    assert!(tail.is_empty());
    rows.iter()
        .map(|row| {
            parse(row)
                .unwrap_or_else(|| panic!("bad row {:?}", bytemuck::cast_slice::<_, u32>(row)))
        })
        .collect()
}

#[test]
fn orientation_witnesses_are_bounded_and_consistent() {
    let max = u32::MAX;
    let parse = |r: [u32; 8]| SolidReport::from_bytes(bytemuck::cast_slice(&r));
    assert_eq!(
        parse([8, 1, 12, 1, 12, 0, 0, max]).unwrap().status,
        S::Reversed
    );
    assert!(parse([8, 1, 12, 1, 12, 0, 12, max]).is_none());
    assert!(parse([1, 1, 12, 1, 12, 0, 0, max]).is_none());
    assert!(parse([9, 1, 12, 1, 11, 2, 0, 1]).is_none());
    assert!(parse([9, 1, 12, 1, 3, 2, 0, 0]).is_none());
    assert!(parse([1, 1, 0, 0, 0, 0, max, max]).is_none());
}

#[test]
fn distance_rejects_wrong_sign_or_partial_rows() {
    let decode = |r: [u32; 8]| DistanceHit::from_bytes(bytemuck::cast_slice(&r));
    let mut row = [1, 1, (-1f32).to_bits(), 2, 1, 2, 3, 2];
    assert_eq!(decode(row).unwrap().distance, Some(-1.));
    row[4] = 2;
    assert!(decode(row).is_none());
    row[0] = 2;
    assert!(decode(row).is_none());
    row[2] = 1f32.to_bits();
    assert_eq!(decode(row).unwrap().region, Region::Outside);
    row[3] = u32::MAX;
    assert!(decode(row).is_none());
    row[0] = 4;
    assert!(decode(row).is_none());
    row[2] = 0;
    assert_eq!(decode(row).unwrap().distance, None);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn check_orientation_against_nesting_and_keep_surface_queries() {
    let (device, queue) = app::device();
    let shapes = fixture();
    let batch = Batch::build(&shapes.iter().map(Shape::input).collect::<Vec<_>>()).unwrap();
    let gpu = batch.upload(&device).unwrap();
    let xyz = shapes
        .iter()
        .flat_map(|s| s.xyz.iter().copied())
        .collect::<Vec<_>>();
    let values = app::storage(&device, "shells", &xyz);
    let pos = gpu.positions(&values).unwrap();
    let plan = Preparation::new(40).with_refit();
    let geometry = gpu.prepare_geometry(&pos, plan).unwrap();
    let check = geometry.validate_solid().unwrap();
    let limited = geometry.validate_solid_with_budget(0, 0).unwrap();
    let surface = check.surface();
    let work = app::storage(
        &device,
        "open query",
        &[PointJob::new(7, 1, [0., 0., -5.]).words()],
    );
    let nearest = surface.nearest(&work, 1).unwrap();
    let mut e = device.create_command_encoder(&Default::default());
    pos.mark_written(&mut e);
    geometry.encode_capture(&mut e);
    limited.encode_validation(&mut e);
    check.encode_validation(&mut e);
    nearest.encode(&mut e);
    let data = app::finish(
        &device,
        &queue,
        e,
        &[
            check.reports(),
            limited.reports(),
            surface.descriptors(),
            nearest.reports(),
        ],
    );
    let n = shapes.len();
    let (raw, other) = data.split_at(8 * n);
    let (limit, other) = other.split_at(8 * n);
    let (slots, query) = other.split_at(16 * n);
    let rows = read::<_, 32>(raw, SolidReport::from_bytes);
    let limited = read::<_, 32>(limit, SolidReport::from_bytes);
    let live = read::<_, 64>(slots, PreparedReport::from_bytes);
    assert_eq!(limited[0].status, S::Budget);
    let expected = [
        S::Solid,
        S::Reversed,
        S::Solid,
        S::Reversed,
        S::Solid,
        S::Solid,
        S::GeometryDefects,
        S::Open,
        S::Empty,
        S::CaptureFailed,
        S::GeometryDefects,
        S::Solid,
    ];
    for (m, &status) in expected.iter().enumerate() {
        assert_eq!(rows[m].status, status, "mesh {m}, {rows:?}");
        assert_eq!(rows[m].matches(live[m]), status == S::Solid);
    }
    assert_eq!((rows[1].reversed, rows[1].first_reversed), (12, Some(0)));
    assert_eq!((rows[3].reversed, rows[3].first_reversed), (12, Some(12)));
    assert_eq!(rows[4].components, 3);
    assert_eq!(rows[5].components, 2);
    assert_eq!(
        QueryHit::from_bytes(bytemuck::cast_slice(query))
            .unwrap()
            .status,
        QueryStatus::Hit
    );
    let mut e = device.create_command_encoder(&Default::default());
    surface.encode(&mut e);
    let data = app::finish(&device, &queue, e, &[surface.descriptors()]);
    let live = read::<_, 64>(&data, PreparedReport::from_bytes);
    assert!(!rows[0].matches(live[0]));
}

#[test]
#[ignore = "requires a GPU adapter"]
fn sign_boundary_and_distance_agree_with_analytic_solids() {
    use Region::*;
    let (device, queue) = app::device();
    let mut shapes = fixture();
    shapes.push(elbow());
    shapes.push(Shape::default().cube([0., 0., 4.], 4., false));
    shapes.push(Shape::default().cube([0.; 3], 2f32.powi(-27), false).cube(
        [0., 0., 12.],
        4.,
        false,
    ));
    shapes.push(Shape::default().octa(4., false));
    shapes.push(Shape::default().octa(4., true));
    shapes.push(Shape::default().octa(4., false).octa(2., true));
    // Separated in z. A fractional query is in range of the near
    // shell but not the distant face reached by the first axis.
    shapes.push(
        Shape::default()
            .cube([0.; 3], 1., false)
            .cube([0., 0., 2f32.powi(22)], 1., false),
    );
    let distant = Shape::default()
        .octa(4., false)
        .cube([0., 0., 2f32.powi(22)], 8., false);
    shapes.push(distant.clone());
    shapes.push(distant.cube([2f32.powi(22), 0., 0.], 8., false));
    // This span is too large in the projection itself.
    let mut lateral = Shape::default()
        .cube([0.; 3], 1., false)
        .cube([0.; 3], 1., false);
    for (i, p) in lateral.xyz.iter_mut().enumerate() {
        let (lo, hi) = if i < 8 {
            ([-32., -128., -192.], [192., 128., -96.])
        } else {
            ([-192., -128., 96.], [f32::EPSILON, 128., 192.])
        };
        for k in 0..3 {
            p[k] = if i & (1 << k) == 0 { lo[k] } else { hi[k] };
        }
    }
    shapes.push(lateral);
    let batch = Batch::build(&shapes.iter().map(Shape::input).collect::<Vec<_>>()).unwrap();
    let gpu = batch.upload(&device).unwrap();
    let xyz = shapes
        .iter()
        .flat_map(|s| s.xyz.iter().copied())
        .collect::<Vec<_>>();
    let pos = gpu
        .positions(&app::storage(&device, "shells", &xyz))
        .unwrap();
    let solid = gpu
        .prepare_geometry(&pos, Preparation::new(40))
        .unwrap()
        .validate_solid()
        .unwrap();
    let mut jobs = Vec::new();
    let mut oracle = Vec::new();
    for x in -5..=5 {
        for y in -5..=5 {
            for z in -5..=5 {
                let p = [x, y, z].map(|t| t as f32);
                let outer = cube_distance(p, [0.; 3], 4.);
                let cavity = outer.max(-cube_distance(p, [0.; 3], 2.));
                let island = cavity.min(cube_distance(p, [0.; 3], 1.));
                let pair = outer.min(cube_distance(p, [8., 0., 0.], 1.));
                let q = p.map(|v| v * 0.5 + 1.);
                for (m, v, d) in [
                    (0, p, outer),
                    (2, p, cavity),
                    (4, p, island),
                    (5, p, pair),
                    (12, q, elbow_distance(q)),
                    (15, p, octa_distance(p, 4.)),
                    (17, p, octa_distance(p, 4.).max(-octa_distance(p, 2.))),
                ] {
                    jobs.push(DistanceJob::new(m, 1, v));
                    oracle.push(d);
                }
            }
        }
    }
    for p in [
        [8., 0., 0.],
        [8., 1., 1.],
        [8.25, 0., 0.],
        [7., 1., -1.],
        [0.25, 0.5, 0.75],
    ] {
        jobs.push(DistanceJob::new(5, 1, p));
        oracle.push(cube_distance(p, [8., 0., 0.], 1.).min(cube_distance(p, [0.; 3], 4.)));
    }
    for x in [8388608., 8388612., 8388613.] {
        let p = [x, 0., 0.];
        jobs.push(DistanceJob::new(11, 1, p));
        oracle.push(cube_distance(p, [8388608., 0., 0.], 4.));
    }
    let tiny = 2f32.powi(-10);
    for (m, p) in [(19, [-5., tiny, tiny]), (19, [tiny; 3]), (20, [tiny; 3])] {
        jobs.push(DistanceJob::new(m, 1, p));
        oracle.push(octa_distance(p, 4.));
    }
    jobs.push(DistanceJob::new(18, 1, [tiny; 3]));
    oracle.push(tiny - 1.);
    // Rounded nearest points on the two top faces tie. Exact contact
    // identifies the face strictly above the diagonal.
    jobs.push(DistanceJob::new(0, 1, [2f32.powi(-26), 0., 4.]));
    oracle.push(0.);
    // The positive z ray reaches a face outside the supported grid
    // frame. Retry along x, entirely below the box.
    jobs.push(DistanceJob::new(13, 1, [0., 0., -2f32.powi(-30)]));
    oracle.push(2f32.powi(-30));
    let origin = DistanceJob::new(0, 1, [0.; 3]);
    let failures = [
        (DistanceJob { mesh: 1, ..origin }, NotSolid),
        (DistanceJob { mesh: 7, ..origin }, NotSolid),
        (DistanceJob { mesh: 10, ..origin }, NotSolid),
        (DistanceJob { mesh: 99, ..origin }, Resource),
        (
            DistanceJob {
                tolerance: f32::from_bits(1),
                ..origin
            },
            BadPoint,
        ),
        (
            DistanceJob {
                tolerance: f32::INFINITY,
                ..origin
            },
            BadPoint,
        ),
        (
            DistanceJob {
                point: [3.75, 0., 0.],
                tolerance: 0.25,
                ..origin
            },
            Boundary,
        ),
        (
            DistanceJob {
                point: [f32::NAN; 3],
                ..origin
            },
            BadPoint,
        ),
        (DistanceJob { epoch: 2, ..origin }, Stale),
        (
            DistanceJob {
                point: [2f32.powi(-30); 3],
                ..origin
            },
            Unresolved,
        ),
        (
            DistanceJob {
                tolerance: -1.,
                ..origin
            },
            BadPoint,
        ),
        (
            DistanceJob {
                tolerance: 0.25,
                point: [4.25, 0., 0.],
                ..origin
            },
            Boundary,
        ),
    ];
    jobs.extend(failures.map(|p| p.0));
    let input = app::storage(
        &device,
        "point samples",
        &jobs
            .iter()
            .copied()
            .map(DistanceJob::words)
            .collect::<Vec<_>>(),
    );
    let count = jobs.len() as u32;
    let all = solid.signed_distance(&input, count).unwrap();
    let limited = solid.signed_distance_with_budget(&input, 1, 0, 0).unwrap();
    let mut e = device.create_command_encoder(&Default::default());
    pos.mark_written(&mut e);
    solid.encode_capture(&mut e);
    solid.encode_validation(&mut e);
    limited.encode(&mut e);
    all.encode(&mut e);
    let data = app::finish(
        &device,
        &queue,
        e,
        &[limited.reports(), all.reports(), solid.reports()],
    );
    let (output, reports) = data.split_at((count as usize + 1) * 8);
    let shapes = read::<_, 32>(reports, SolidReport::from_bytes);
    assert_eq!(shapes[12].status, S::Solid, "{:?}", shapes[12]);
    assert_eq!(shapes[14].status, S::Solid);
    assert_eq!(shapes[14].components, 2);
    assert_eq!(shapes[21].status, S::Unresolved, "{:?}", shapes[21]);
    assert_eq!(shapes[21].ambiguous, 2);
    assert_eq!(shapes[21].first_ambiguous, Some(0));
    for i in [11, 13, 15, 17, 18, 19, 20] {
        assert_eq!(shapes[i].status, S::Solid, "mesh {i}");
    }
    assert_eq!(shapes[16].status, S::Reversed);
    assert_eq!(shapes[16].reversed, 8);
    let samples = read::<_, 32>(output, DistanceHit::from_bytes);
    assert_eq!(samples[0].region, Budget);
    let (measured, rejected) = samples[1..].split_at(oracle.len());
    for (offset, axis, crossings) in [(6, 0, 2), (5, 0, 1), (4, 1, 1)] {
        let hit = measured[oracle.len() - offset];
        assert_eq!((hit.axis, hit.crossings), (Some(axis), crossings));
    }
    assert_eq!(measured[oracle.len() - 3].axis, Some(0));
    assert_eq!(measured[oracle.len() - 2].face, Some(3));
    assert_eq!(measured.last().unwrap().axis, Some(0));
    for (i, (&row, want)) in measured.iter().zip(oracle).enumerate() {
        let region = if want < 0. {
            Inside
        } else if want > 0. {
            Outside
        } else {
            Boundary
        };
        assert_eq!(row.region, region, "{:?} {row:?} {want}", jobs[i]);
        assert!(
            (row.distance.unwrap() - want).abs() < 2e-5,
            "{:?} {row:?} {want}",
            jobs[i]
        );
    }
    for (&row, (job, status)) in rejected.iter().zip(failures) {
        assert_eq!(row.region, status, "{job:?} {row:?}");
        assert_eq!(row.distance, (status == Boundary).then_some(0.));
    }
}

#[cfg(feature = "workgroup-bench")]
#[test]
#[ignore = "strict Metal"]
fn validation_widths_preserve_reports_and_refuse_partial_checks() {
    use mopmesh::workgroup::{
        ContactReport, ContactStatus,
        gpu::{Runtime, benchmark},
    };
    assert!(mopmesh::geometry_pipeline_options(&[]).metal_strict_math);
    let (device, queue) = app::device();
    let large = (0..23).fold(Shape::default(), |s, i| {
        s.cube([4. * i as f32, 0., 0.], 1., false)
    });
    let mut shapes = vec![
        large.clone().cube([92., 0., 0.], 1., false),
        large.clone().cube([92., 0., 0.], 1., true),
        large.cube([89., 0., 0.], 1., false),
    ];
    shapes.extend(fixture());
    let run = |runtime: &Runtime, shapes: &[Shape]| {
        let batch = Batch::build(&shapes.iter().map(Shape::input).collect::<Vec<_>>()).unwrap();
        let xyz = shapes
            .iter()
            .flat_map(|s| &s.xyz)
            .copied()
            .collect::<Vec<_>>();
        let values = app::storage(&device, "validation fixtures", &xyz);
        let gpu = runtime.upload(&batch).unwrap();
        let pos = gpu.positions(&values).unwrap();
        let plan = Preparation::new(288);
        let check = gpu
            .prepare_geometry(&pos, plan)
            .unwrap()
            .validate_solid()
            .unwrap();
        let limited = gpu
            .prepare_geometry(&pos, plan)
            .unwrap()
            .validate_solid_with_budget(0, 0)
            .unwrap();
        // Each cube contributes [9,8,9,8,5,4,5,4,1,0,1,0] pairs by face.
        // Striding 24 cubes gives maxima of 14, 15 and 29 at 256, 128 and 64 lanes.
        let probes = [14, 15].map(|limit| {
            check
                .surface()
                .self_contacts_with_budget(limit, 262144)
                .unwrap()
        });
        let mut e = device.create_command_encoder(&Default::default());
        pos.mark_written(&mut e);
        limited.encode_capture(&mut e);
        limited.encode_validation(&mut e);
        check.encode_capture(&mut e);
        check.encode_validation(&mut e);
        for probe in &probes {
            probe.encode(&mut e);
        }
        let data = app::finish(
            &device,
            &queue,
            e,
            &[
                check.contacts(),
                check.reports(),
                limited.reports(),
                probes[0].reports(),
                probes[1].reports(),
            ],
        );
        let n = shapes.len();
        let (full, tight) = data.split_at(26 * n);
        let (contacts, solids) = full.split_at(10 * n);
        let contacts = read::<_, 40>(contacts, ContactReport::from_bytes);
        let rows = read::<_, 32>(solids, SolidReport::from_bytes);
        assert_eq!(rows[0].status, S::Solid);
        assert_eq!(rows[1].first_reversed, Some(276));
        assert_eq!(rows[2].status, S::GeometryDefects);
        assert!(contacts[2].first_contact.unwrap()[0] >= 264);
        assert_eq!(rows[n].status, S::Budget);
        let tight = read::<_, 40>(tight, ContactReport::from_bytes);
        let statuses = [tight[0], tight[n]].map(|row| {
            if row.status == ContactStatus::Budget {
                assert_eq!(row.tested, 0);
            } else {
                assert_eq!(row, contacts[0]);
            }
            row.status
        });
        (full.to_vec(), statuses)
    };
    use ContactStatus::{Budget, Checked};
    let baseline = benchmark::validation(&device, [64; 2]).unwrap();
    let mut fixed = Vec::new();
    for (width, statuses) in [(128, [Budget, Checked]), (256, [Checked; 2])] {
        let Ok(runtime) = benchmark::validation(&device, [width; 2]) else {
            break;
        };
        fixed.push((width, statuses, runtime));
    }
    let shared = Runtime::new(&device);
    // Switch between the two cached widths, then reuse the first.
    for (batch, preferred) in [(&shapes[..3], 256), (&shapes[..], 128), (&shapes[..3], 256)] {
        let (reference, actual) = run(&baseline, batch);
        assert_eq!(actual, [Budget; 2]);
        let mut expected = [Budget; 2];
        for (width, statuses, runtime) in &fixed {
            let (full, actual) = run(runtime, batch);
            assert_eq!(full, reference);
            assert_eq!(actual, *statuses);
            if *width <= preferred {
                expected = *statuses;
            }
        }
        assert_eq!(run(&shared, batch), (reference, expected));
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn validation_is_separate_and_bound_to_the_capture() {
    use mopmesh::workgroup::{PairJob, PairReport, PairStatus as P};
    let (device, queue) = app::device();
    let shapes = fixture();
    let n = shapes.len();
    let batch = Batch::build(&shapes.iter().map(Shape::input).collect::<Vec<_>>()).unwrap();
    let gpu = batch.upload(&device).unwrap();
    let xyz = shapes
        .iter()
        .flat_map(|s| s.xyz.iter().copied())
        .collect::<Vec<_>>();
    let values = app::storage(&device, "shells", &xyz);
    let pos = gpu.positions(&values).unwrap();
    let g = gpu.prepare_geometry(&pos, Preparation::new(40)).unwrap();
    let checked = g.validate_solid().unwrap();
    let limited = g.validate_solid_with_budget(0, 0).unwrap();
    let missing = g.validate_solid().unwrap();
    assert_eq!(checked.surface().descriptors(), g.surface().descriptors());
    let jobs = |epoch, offset| {
        app::storage(
            &device,
            "original epochs",
            &(0..n as u32)
                .map(|b| PairJob::new(0, b + offset, epoch, epoch).words())
                .collect::<Vec<_>>(),
        )
    };
    let jobs1 = jobs(1, 0);
    let pairs = |s: &mopmesh::workgroup::gpu::PreparedGeometry, jobs| {
        s.intersections(jobs, n as u32, 512).unwrap()
    };
    let raw = pairs(&g, &jobs1);
    let valid = pairs(&checked, &jobs1);
    let budget = pairs(&limited, &jobs1);
    let pending = pairs(&missing, &jobs1);
    let mut e = device.create_command_encoder(&Default::default());
    pos.mark_written(&mut e);
    g.encode_capture(&mut e);
    raw.encode(&mut e);
    checked.encode_validation(&mut e);
    limited.encode_validation(&mut e);
    valid.encode(&mut e);
    budget.encode(&mut e);
    pending.encode(&mut e);
    let packed = g.pack_with(&checked, &mut e).unwrap();
    let combined = packed
        .intersections(&jobs(1, n as u32), n as u32, 512)
        .unwrap();
    combined.encode(&mut e);
    let result = app::finish(
        &device,
        &queue,
        e,
        &[
            raw.reports(),
            valid.reports(),
            budget.reports(),
            pending.reports(),
            combined.reports(),
            g.pair_evidence(),
        ],
    );
    let (pairs, assumptions) = result.split_at(5 * n * 16);
    assert!(
        assumptions
            .as_chunks::<8>()
            .0
            .iter()
            .all(|row| SolidReport::from_bytes(bytemuck::cast_slice(row)).is_none())
    );
    let rows = read::<_, 64>(pairs, PairReport::from_bytes);
    for i in [0, 2, 4, 5, 8] {
        assert_eq!(rows[i].status, P::Intersections);
        assert_eq!(rows[i], rows[n + i]);
        assert_eq!(rows[4 * n + i].status, P::Intersections);
    }
    // These inputs have usable triangles but violate the unchecked
    // preconditions. Contact enumeration alone need not diagnose them.
    for i in [1, 3, 6, 7] {
        assert_eq!(rows[i].status, P::Intersections);
    }
    for i in [1, 3, 6, 7, 9, 10] {
        assert_eq!(rows[n + i].status, P::NotSolid);
        assert_eq!(rows[4 * n + i].status, P::NotSolid);
    }
    for i in [9, 10] {
        assert!(!matches!(rows[i].status, P::Intersections | P::Candidates));
    }
    assert!(rows[2 * n..4 * n].iter().all(|r| r.status == P::NotSolid));

    let jobs2 = jobs(2, 0);
    let stale = checked.intersections(&jobs2, 1, 512).unwrap();
    let mut e = device.create_command_encoder(&Default::default());
    g.encode_capture(&mut e);
    raw.encode(&mut e);
    stale.encode(&mut e);
    combined.encode(&mut e);
    // A new job cannot use earlier validation. Independent copies remain current.
    let words = app::finish(
        &device,
        &queue,
        e,
        &[raw.reports(), stale.reports(), combined.reports()],
    );
    let rows = read::<_, 64>(&words, PairReport::from_bytes);
    assert!(rows[..n].iter().all(|r| r.status == P::Stale));
    assert_eq!(rows[n].status, P::NotSolid);
    assert_eq!(rows[n + 1].status, P::Intersections);
    let mut e = device.create_command_encoder(&Default::default());
    checked.encode_validation(&mut e);
    stale.encode(&mut e);
    let words = app::finish(&device, &queue, e, &[stale.reports()]);
    assert_eq!(
        read::<_, 64>(&words, PairReport::from_bytes)[0].status,
        P::Intersections
    );
}
