//! Independent checks of bounded closest points on source triangles.
#[path = "support/closest.rs"]
mod closest;
use closest::{Point, Triangle};

type Face = [[f32; 3]; 3];

fn reference(f: Face) -> Option<Triangle> {
    Triangle::new(f.map(|v| v.map(f64::from)))
}

const XY: Face = [[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]];
const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [1, 2, 0],
    [2, 0, 1],
    [0, 2, 1],
    [1, 0, 2],
    [2, 1, 0],
];
const LINE: Face = [[1., 0., -1.], [2., 0., -2.], [3., 0., -3.]];

// Closest interior, three open edges and three corners.
const CASES: [(Point, Point, f64); 7] = [
    ([0.5, 1., 4.], [0.25, 0.25, 0.5], 16.),
    ([1., -3., -4.], [0.5, 0.5, 0.], 25.),
    ([2., 2., -1.], [0., 0.5, 0.5], 3.),
    ([-1., 0.5, 0.], [0.75, 0., 0.25], 1.),
    ([-1., -2., -2.], [1., 0., 0.], 9.),
    ([4., -2., 1.], [0., 1., 0.], 9.),
    ([-1., 4., 0.], [0., 0., 1.], 5.),
];

#[test]
fn all_seven_regions_follow_the_source_order() {
    assert!(reference(LINE).is_none());
    assert!(reference([XY[1]; 3]).is_none());
    for order in ORDERS {
        let face = reference(order.map(|k| XY[k])).unwrap();
        assert_eq!(face.area2, 4.);
        for (p, bary, squared) in CASES {
            let hit = face.closest(p);
            assert_eq!(hit.squared, squared);
            assert_eq!(hit.barycentric, order.map(|k| bary[k]));
            assert_eq!(face.at(hit.barycentric), [2. * bary[1], 2. * bary[2], 0.]);
        }
    }
}

#[cfg(feature = "workgroup-gpu")]
mod gpu {
    use super::support as app;
    use super::*;
    use app::{Kernel, storage, take};
    use mopmesh::{wgpu, workgroup::INVALID};
    const HIT: u32 = 1;
    const EMPTY: u32 = 2;
    const BAD: u32 = 3;
    const LIMIT: u32 = 4;
    const RESOURCE: u32 = 5;

    #[derive(Debug, Clone, Copy)]
    struct Job {
        p: [f32; 3],
        base: u32,
        count: u32,
        limit: u32,
        status: u32,
        scale: f64,
        near_tie: bool,
        far: bool,
    }

    impl Job {
        fn new(p: [f32; 3], base: u32, count: u32, scale: f64) -> Self {
            Self {
                p,
                base,
                count,
                limit: count,
                status: HIT,
                scale,
                near_tie: false,
                far: false,
            }
        }

        fn refuses(mut self, status: u32) -> Self {
            self.status = status;
            self
        }

        fn words(&self) -> [[u32; 4]; 2] {
            let [x, y, z] = self.p.map(f32::to_bits);
            [[self.base, self.count, self.limit, 0], [x, y, z, 0]]
        }
    }

    fn corner_queries(faces: &mut Vec<Face>, jobs: &mut Vec<Job>) {
        // Orthonormal frame scaled by three. Perturb points on and near
        // the normal through each corner of a tilted, obtuse triangle.
        let a = [0.125, -0.125, 0.125];
        let ab = [2., 2., -1.];
        let up = [-1., 2., 2.];
        let n = [2., -1., 2.];
        let b = [0, 1, 2].map(|i| a[i] + ab[i]);
        for aspect in [8., 512., 2048., 3600.] {
            let c = [0, 1, 2].map(|i| a[i] + 0.375 * ab[i] + up[i] / aspect);
            let face: Face = [a, b, c];
            for order in ORDERS {
                let id = faces.len() as u32;
                faces.push(order.map(|j| face[j]));
                for corner in face {
                    for step in [0., 1., 1000., 1_000_000.] {
                        let p = [0, 1, 2].map(|i| corner[i] + step * n[i]);
                        let job = Job {
                            far: step > 1.,
                            ..Job::new(p, id, 1, 3.)
                        };
                        jobs.push(job);
                        if job.far {
                            continue;
                        }
                        for axis in 0..3 {
                            let (mut hi, mut lo) = (p, p);
                            for _ in 0..3 {
                                hi[axis] = hi[axis].next_up();
                                lo[axis] = lo[axis].next_down();
                                jobs.push(Job { p: hi, ..job });
                                jobs.push(Job { p: lo, ..job });
                            }
                        }
                    }
                }
            }
        }
        // Rounding an interior weight just below zero must not make a
        // different side win when all three scores include a large common
        // perpendicular distance. Exercise the entire edge, in both windings.
        for (height, sample) in [
            (0.2, [0.0004528957, 0.00018115829, 1.]),
            (0.0004f32, [0.24997, 0.000199976, 1.]),
        ] {
            let face = [[0.; 3], [1., 0., 0.], [0.5, height, 0.]];
            for order in ORDERS {
                let id = faces.len() as u32;
                faces.push(order.map(|i| face[i]));
                jobs.push(Job::new(sample, id, 1, 1.));
                for z in [4., 16., 64.] {
                    for x in [0.25, 0.75] {
                        let y = 0.5 * height;
                        for offset in [y.next_down(), y, y.next_up()] {
                            jobs.push(Job::new([x, offset, z], id, 1, 1.));
                        }
                    }
                }
                for i in 1..100 {
                    let f = i as f32 / 100.;
                    let y = height * f;
                    for offset in [y.next_down(), y, y.next_up()] {
                        jobs.push(Job::new([0.5 * f, offset, 1.], id, 1, 1.));
                    }
                }
            }
        }
        // Four triangles joined on a slightly folded fan. When the
        // closest edge is shared, f32 and f64 may prefer different rows.
        let first = faces.len() as u32;
        let ring = [b, [0.1, 1.9, 2.1], [-1.8, -2.2, 1.1], [1., -2., -1.6]];
        for i in 0..4 {
            faces.push([a, ring[i], ring[(i + 1) % 4]]);
        }
        for v in ring {
            for fraction in [0., 0.2, 0.5, 0.8, 1.] {
                for delta in [-1e-7, 0., 1e-7] {
                    let p = [0, 1, 2].map(|i| a[i] + fraction * (v[i] - a[i]) + delta * n[i]);
                    jobs.push(Job {
                        near_tie: true,
                        ..Job::new(p, first, 4, 3.)
                    });
                }
            }
        }
    }

    fn fixtures() -> (Vec<Face>, Vec<Job>) {
        let shift = |z| XY.map(|[x, y, _]| [x, y, z]);
        let mut faces = vec![
            LINE,
            shift(1.),
            shift(-1.),
            shift(1.),
            LINE,
            LINE,
            [[0., 0., 0.], [1., 0., 0.], [0., 1. / 8192., 0.]],
            [[0.; 3]; 3],
            [[f32::NAN, 0., 0.], XY[1], XY[2]],
            [[1e-30, 0., 0.], [0., 1e-30, 0.], [0.; 3]],
        ];
        let above = [0.5, 0.5, 1.];
        let mut jobs = vec![
            Job::new([0.5, 0.5, 0.], 0, 4, 2.),
            Job::new([0.5, 0.5, 0.], 2, 2, 2.),
            Job::new([0.5, 0.5, -0.25], 1, 3, 2.),
            Job::new(above, 3, 3, 2.),
            Job::new(above, 0, 1, 2.).refuses(EMPTY),
            Job::new(above, INVALID, 0, 2.).refuses(EMPTY),
            Job::new(above, 7, 1, 2.).refuses(EMPTY),
            Job::new(above, INVALID, 2, 2.).refuses(RESOURCE),
            Job::new(above, 1, INVALID, 2.).refuses(RESOURCE),
            Job::new(above, 3, 4, 2.).refuses(BAD),
            Job::new(above, 8, 1, 2.).refuses(BAD),
            Job::new(above, 9, 1, 2.).refuses(BAD),
            Job::new([0., 0., f32::INFINITY], 1, 1, 2.).refuses(BAD),
            Job {
                limit: 2,
                ..Job::new(above, 1, 3, 2.).refuses(LIMIT)
            },
        ];
        faces.push([[0.1; 3], [0.2; 3], [0.3; 3]]);
        jobs.push(Job::new(above, faces.len() as u32 - 1, 1, 1.).refuses(EMPTY));
        // On a shared edge either triangle has the same closest point,
        // but its local ID and corner weights identify a distinct UV chart.
        let other = [XY[2], XY[1], [2., 2., 0.]];
        for pair in [[XY, other], [other, XY]] {
            let base = faces.len() as u32;
            faces.extend(pair);
            for p in [
                [1., 1., 1.],
                [0.25, 1.75, -2.],
                XY[1],
                XY[2],
                [1.25, 1., 1.],
                [0.75, 1., 1.],
            ] {
                jobs.push(Job::new(p, base, 2, 2.));
            }
        }
        // A projection about a side length from an oblique face with
        // relative altitude near 1/3600 magnifies normal errors.
        let thin = [
            [0.; 3],
            [0.779546, 1.0002066, 0.70951945],
            [0.39011362, 0.49992993, 0.3546299],
        ];
        let p = [0.37293226, 1.3494976, -0.8241249];
        // Above a corner, rounded vertex and edge tests can disagree.
        let corner = [
            [-0.3103103, 0.007855741, 0.9573324],
            [-0.9188078, 0.753228, -0.833185],
            [0.7363175, -0.34288198, -0.82418954],
        ];
        let query = [-0.85494524, -0.81583774, 0.79952925];
        let unresolved = [[-1., -1., 0.], [0.; 3], [0., 2f32.powi(-26), 0.]];
        for order in ORDERS {
            let base = faces.len() as u32;
            faces.push(order.map(|i| thin[i]));
            faces.push(order.map(|i| unresolved[i]));
            faces.push(shift(-1.));
            jobs.push(Job::new(p, base, 1, 2.));
            jobs.push(Job::new([0.; 3], base + 1, 2, 2.).refuses(BAD));
            faces.push(order.map(|i| corner[i]));
            jobs.push(Job::new(query, base + 3, 1, 2.));
        }
        corner_queries(&mut faces, &mut jobs);
        // Test all permutations across the full supported edge scale range.
        for exponent in [-31, -18, 0, 10, 29] {
            let scale = 2f32.powi(exponent);
            for order in ORDERS {
                let f = faces.len() as u32;
                faces.push(order.map(|i| XY[i].map(|x| x * scale)));
                for (p, _, _) in CASES {
                    let p = p.map(|x| x as f32 * scale);
                    let mut job = Job::new(p, f, 1, scale.into());
                    if p.iter().any(|x| x.abs() > 2f32.powi(30)) {
                        job.status = BAD;
                    }
                    jobs.push(job);
                }
                for p in XY {
                    jobs.push(Job::new(p.map(|x| x * scale), f, 1, scale.into()));
                }
            }
        }

        // A point one f32 step from a translated fan center is
        // strictly inside its left face, off the other three.
        let base = faces.len() as u32;
        let v = [1024.5 + 1. / 4096., 0.5, 0.];
        let q = [1024.5 + 1. / 8192., 0.5, 0.];
        let corners = [
            [1024., 0., 0.],
            [1025., 0., 0.],
            [1025., 1., 0.],
            [1024., 1., 0.],
        ];
        for j in 0..4 {
            faces.push([corners[j], corners[(j + 1) % 4], v]);
            jobs.push(Job::new(q, base + j as u32, 1, 1024.));
        }
        jobs.push(Job::new(q, base, 4, 1.));

        // General oblique faces. Choose well resolved area, but include
        // obtuse and very unequal angles. Compare individual triangles
        // and each complete 17-face neighborhood independently.
        let mut seed = 0x331c_21a5u32;
        let mut random = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 8388608. - 1.
        };
        for i in 0..128 {
            let base = faces.len() as u32;
            let scale = 2f32.powi((i % 41) - 20);
            while faces.len() < base as usize + 17 {
                let t = std::array::from_fn(|_| std::array::from_fn(|_| random() * scale));
                if reference(t).is_some_and(|f| f.area2 > 0.10 * f64::from(scale).powi(2)) {
                    faces.push(t);
                }
            }
            for _ in 0..8 {
                let p = std::array::from_fn(|_| random() * scale * 1.25);
                for j in 0..17 {
                    jobs.push(Job::new(p, base + j, 1, scale.into()));
                }
                jobs.push(Job::new(p, base, 17, scale.into()));
            }
        }
        jobs.push(Job::new(above, faces.len() as u32 - 1, 2, 2.).refuses(RESOURCE));
        (faces, jobs)
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn bounded_scan_matches_double_precision_and_refuses_incomplete_ranges() {
        let (faces, jobs) = fixtures();
        let (device, queue) = app::device();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bounded closest points"),
            source: wgpu::ShaderSource::Wgsl(
                app::shader_from(
                    concat!(env!("CARGO_MANIFEST_DIR"), "/tests/shaders"),
                    "flat_projection",
                )
                .into(),
            ),
        });
        let corners = storage(
            &device,
            "corners",
            &faces
                .iter()
                .map(|f| f.map(|[x, y, z]| [x, y, z, 0.]))
                .collect::<Vec<_>>(),
        );
        let prepared = storage(&device, "source triangles", &vec![[0u32; 16]; faces.len()]);
        let input = storage(
            &device,
            "jobs",
            &jobs.iter().map(Job::words).collect::<Vec<_>>(),
        );
        let output = storage(&device, "results", &vec![[0u32; 12]; jobs.len()]);
        let mut encoder = device.create_command_encoder(&Default::default());
        Kernel::new(&device, &module, "prepare", None)
            .bind(&[(0, &corners), (1, &prepared)])
            .encode(&mut encoder, (faces.len() as u32).div_ceil(64));
        Kernel::new(&device, &module, "query", None)
            .bind(&[(2, &prepared), (3, &input), (4, &output)])
            .encode(&mut encoder, (jobs.len() as u32).div_ceil(64));
        let raw = app::finish(&device, &queue, encoder, &[&output]);
        let mut words = raw.as_slice();
        let mut peak = [0f64; 3];
        let mut thin_peak = [0f64; 3];
        let mut hits = 0;
        for (i, (job, row)) in jobs
            .iter()
            .zip(take::<[u32; 12]>(&mut words, jobs.len()))
            .enumerate()
        {
            assert_eq!(row[8], job.status, "query {i} {job:?}");
            let decoded =
                mopmesh::workgroup::ProjectedVertex::from_bytes(bytemuck::cast_slice(&row));
            assert_eq!(decoded.is_some(), job.status == HIT, "decode query {i}");
            if job.status != HIT {
                assert_eq!(row[7], INVALID);
                assert_eq!(row[..7], [0; 7]);
                continue;
            }
            hits += 1;
            let p = job.p.map(f64::from);
            let source = &faces[job.base as usize..(job.base + job.count) as usize];
            let (id, best) = source
                .iter()
                .enumerate()
                .filter_map(|(id, &t)| {
                    let f = reference(t)?;
                    Some((id, f.closest(p)))
                })
                .min_by(|a, b| a.1.squared.total_cmp(&b.1.squared))
                .unwrap();
            if !job.near_tie {
                assert_eq!(row[7], id as u32, "query {i} {job:?}");
            }
            let face = reference(source[row[7] as usize]).unwrap();
            let hit = face.closest(p);
            assert!((hit.squared.sqrt() - best.squared.sqrt()).abs() < 1e-6 * job.scale);
            let point = [0, 1, 2].map(|j| f64::from(f32::from_bits(row[j])));
            let dist = f64::from(f32::from_bits(row[3]));
            let bary = [4, 5, 6].map(|j| f64::from(f32::from_bits(row[j])));
            assert!(bary.iter().all(|&v| (0.0..=1.0).contains(&v)));
            assert!((bary.iter().sum::<f64>() - 1.).abs() < 3e-7);
            let max_delta =
                |x: Point, y: Point| (0..3).map(|j| (x[j] - y[j]).abs()).fold(0f64, f64::max);
            assert!(point.iter().all(|x| x.is_finite()));
            assert!(max_delta(point, face.at(bary)) < 1e-6 * job.scale);
            if job.far {
                // At extreme distances the weights can lose all precision.
                // Still require a hit on this face and a valid f32 score.
                assert!((dist / hit.squared - 1.).abs() < 1e-6);
                continue;
            }
            let errors = [
                max_delta(point, face.at(hit.barycentric)) / job.scale,
                (dist - hit.squared).abs() / job.scale.powi(2),
                max_delta(bary, hit.barycentric),
            ];
            let thin = face.area2 < 0.002 * job.scale.powi(2);
            let maxima = if thin { &mut thin_peak } else { &mut peak };
            for k in 0..3 {
                let tolerance = if thin && k == 2 { 0.001 } else { 4e-6 };
                assert!(errors[k] < tolerance, "query {i} {job:?} errors {errors:?}");
                maxima[k] = maxima[k].max(errors[k]);
            }
        }
        eprintln!(
            "{} queries, {hits} hits, max scaled errors {peak:?}, thin {thin_peak:?}",
            jobs.len()
        );
    }
}

#[cfg(feature = "workgroup-gpu")]
#[path = "../examples/support/workgroup.rs"]
#[allow(dead_code)]
mod support;
