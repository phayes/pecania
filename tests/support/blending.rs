use super::{
    FieldJob, Lab, MC, Point, S, SampleGrid, Surface, app, minus, norm, values, volume, wgpu,
};
use mopmesh::workgroup::{
    BlendJob, BlendReport, BlendStatus as B, BooleanOp as Op, FieldSource as Source,
    gpu::PreparedSolid,
};

struct Combined {
    blend: BlendReport,
    samples: Vec<f32>,
    mesh: Surface,
}

fn run(
    lab: &Lab,
    mut e: wgpu::CommandEncoder,
    jobs: &[BlendJob],
    samples: Option<&[f32]>,
    solid: Option<&PreparedSolid>,
    capacity: u32,
) -> Vec<Combined> {
    let grid = samples.map(|v| app::storage(&lab.device, "external grid", v));
    let pass = lab.runtime.compose(jobs, grid.as_ref(), solid).unwrap();
    let fields = pass.encode(&mut e);
    let out = fields.extract(MC, capacity).unwrap().encode(&mut e);
    let specs = fields
        .grids()
        .iter()
        .copied()
        .map(|g| FieldJob::new(g, MC))
        .collect::<Vec<_>>();
    let (meshes, data) = lab.read(e, &out, &specs, &[fields.reports(), fields.samples()]);
    let (reports, data) = data.split_at(8 * jobs.len());
    let stride = jobs
        .iter()
        .filter_map(|j| j.domain.samples())
        .max()
        .unwrap_or(1) as usize;
    assert_eq!(data.len(), stride * jobs.len());
    meshes
        .into_iter()
        .enumerate()
        .map(|(i, mesh)| {
            let raw = &reports[8 * i..][..8];
            let blend = BlendReport::from_bytes(bytemuck::cast_slice(raw))
                .unwrap_or_else(|| panic!("{raw:?}"));
            assert_eq!(blend.generation, jobs[i].domain.generation);
            let row = &data[stride * i..][..stride];
            let samples = row[..blend.samples as usize]
                .iter()
                .copied()
                .map(f32::from_bits)
                .collect();
            if blend.status != B::Ready {
                assert_ne!(mesh.report.status, S::Valid);
                assert!(mesh.faces.is_empty());
            }
            Combined {
                blend,
                samples,
                mesh,
            }
        })
        .collect()
}

fn sphere(x: f32, radius: f32) -> Source {
    Source::Sphere {
        center: [4. + x, 4., 4.],
        radius,
    }
}
fn sphere_pair(domain: SampleGrid, width: f32) -> BlendJob {
    BlendJob::new(domain, sphere(-1.1, 1.), sphere(1.1, 1.), Op::Union).smooth(width)
}

fn smooth(a: f64, b: f64, k: f64) -> f64 {
    if k == 0. {
        return a.min(b);
    }
    let h = (0.5 + 0.5 * (b - a) / k).clamp(0., 1.);
    b * (1. - h) + a * h - k * h * (1. - h)
}
fn reference(p: Point, k: f64) -> f64 {
    smooth(
        norm(minus(p, [2.9, 4., 4.])) - 1.,
        norm(minus(p, [5.1, 4., 4.])) - 1.,
        k,
    )
}
fn compare(g: SampleGrid, actual: &[f32], f: impl Fn(Point) -> f64) -> f64 {
    let mut expected = Vec::new();
    let _ = values(g, |p| {
        expected.push(f(p.map(f64::from)));
        0.
    });
    assert_eq!(actual.len(), expected.len());
    let mut error = 0f64;
    for (&a, b) in actual.iter().zip(expected) {
        assert!(a.is_finite() && b.is_finite());
        error = error.max((f64::from(a) - b).abs());
    }
    assert!(error < 1e-5, "{error}");
    error
}

fn spheres_grid(h: f32, shift: bool) -> SampleGrid {
    let ext = [
        (2.6 / h).ceil() as u32,
        (1.6 / h).ceil() as u32,
        (1.6 / h).ceil() as u32,
    ];
    let origin = ext.map(|n| 4. - (n as f32 - if shift { 0.5 } else { 0. }) * h);
    SampleGrid::dense(ext.map(|n| 2 * n + 1), origin, h)
}
#[test]
#[ignore = "requires a GPU adapter"]
fn sphere_bridge() {
    let lab = Lab::new();
    for h in [0.2, 0.125, 0.1] {
        for shift in [false, true] {
            let g = spheres_grid(h, shift);
            let jobs = [0., 0.2, 0.4, 0.5, 1.9].map(|k| sphere_pair(g, k));
            let out = run(
                &lab,
                lab.device.create_command_encoder(&Default::default()),
                &jobs,
                None,
                None,
                (160. / (h * h)).ceil() as u32,
            );
            for (j, s) in jobs.iter().zip(&out) {
                let r = s.mesh.report;
                eprintln!(
                    "bridge {h} {shift} {} {:?} {:?} c={} f={} v={:.6}",
                    j.width,
                    s.blend.status,
                    r.status,
                    r.components,
                    r.faces,
                    volume(&s.mesh)
                );
                if j.width == 0.4 {
                    assert_eq!(s.blend.status, B::Contact);
                    continue;
                }
                assert_eq!(s.blend.status, B::Ready, "{:?}", s.blend);
                assert_eq!(s.blend.queries, 0);
                compare(g, &s.samples, |p| reference(p, f64::from(j.width)));
                assert_eq!(r.status, S::Valid, "{r:?}");
                assert_eq!(s.mesh.genus, 0);
                measure_bridge(&s.mesh, f64::from(j.width), f64::from(h));
                assert_eq!(r.components, if j.width < 0.4 { 2 } else { 1 });
            }
        }
    }
}

fn operations(a: f64, b: f64, op: Op, w: f64) -> f64 {
    let difference = |x: f64, y: f64| -smooth(-x, y, w);
    match op {
        Op::Union => smooth(a, b, w),
        Op::Intersection => -smooth(-a, -b, w),
        Op::Difference => difference(a, b),
        Op::ReverseDifference => difference(b, a),
        Op::Xor => smooth(difference(a, b), difference(b, a), w),
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn sample_grid_and_sphere() {
    let lab = Lab::new();
    let g = SampleGrid::dense([21, 17, 17], [1.5, 2., 2.], 0.25);
    let external = SampleGrid {
        offset: 13,
        row: 23,
        layer: 400,
        isovalue: 1.,
        generation: 42,
        ..g
    };
    let input = values(external, |p| super::distance(p, [3.5, 4., 4.]));
    let mut jobs = vec![];
    for w in [0., 0.5] {
        for op in [
            Op::Union,
            Op::Intersection,
            Op::Difference,
            Op::ReverseDifference,
            Op::Xor,
        ] {
            jobs.push(BlendJob::new(g, Source::Samples(external), sphere(0.5, 1.), op).smooth(w));
        }
    }
    let out = run(
        &lab,
        lab.device.create_command_encoder(&Default::default()),
        &jobs,
        Some(&input),
        None,
        4096,
    );
    let unit = 4. * std::f64::consts::PI / 3.;
    let lens = 5. * std::f64::consts::PI / 12.;
    for (j, s) in jobs.iter().zip(&out) {
        assert_eq!(s.blend.status, B::Ready, "{:?}", s.blend);
        let field = |p| {
            operations(
                norm(minus(p, [3.5, 4., 4.])) - 1.,
                norm(minus(p, [4.5, 4., 4.])) - 1.,
                j.operation,
                f64::from(j.width),
            )
        };
        compare(g, &s.samples, field);
        let r = s.mesh.report;
        eprintln!(
            "mixed {:?} w={} {:?} c={} genus={} v={:.5}",
            j.operation,
            j.width,
            r.status,
            r.components,
            s.mesh.genus,
            volume(&s.mesh)
        );
        if j.operation == Op::Xor && r.status != S::Valid {
            assert!(matches!(r.status, S::Singular | S::Uncertain));
            continue;
        }
        assert_eq!(r.status, S::Valid, "{r:?}");
        assert_eq!(r.components, if j.operation == Op::Xor { 2 } else { 1 });
        assert_eq!(s.mesh.genus, 0);
        if j.width == 0. {
            let want = match j.operation {
                Op::Union => 2. * unit - lens,
                Op::Intersection => lens,
                Op::Xor => 2. * (unit - lens),
                _ => unit - lens,
            };
            assert!((volume(&s.mesh) - want).abs() < 0.12 * want);
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn composed_boundaries_and_errors() {
    let lab = Lab::new();
    let g = SampleGrid::dense([21, 15, 15], [1.5, 2.25, 2.25], 0.25);
    let a = sphere(0., 1.);
    let b = sphere(0., 0.5);
    let mut cases = vec![];
    for op in [
        Op::Union,
        Op::Intersection,
        Op::Difference,
        Op::ReverseDifference,
        Op::Xor,
    ] {
        let same = BlendJob::new(g, a, a, op);
        let nested = BlendJob::new(g, a, b, op);
        let (components, volume) = match op {
            Op::Union => (1, 1.),
            Op::Intersection => (1, 0.125),
            Op::ReverseDifference => (0, 0.),
            _ => (2, 0.875),
        };
        let id = u32::from(matches!(op, Op::Union | Op::Intersection));
        cases.extend([
            (same, B::Ready, id, id as f64),
            (nested, B::Ready, components, volume),
        ]);
    }
    let same = BlendJob::new(g, a, a, Op::Union);
    let wall = BlendJob::new(g, sphere(-1., 1.), sphere(1., 1.), Op::Union);
    cases.push((wall, B::Contact, 0, 0.));
    for (a, b, op) in [
        (sphere(-0.5, 1.), sphere(0.5, 1.), Op::Xor),
        (sphere(0., 1.5), sphere(0.5, 0.75), Op::Difference),
        (sphere(0.5, 0.75), sphere(0., 1.5), Op::ReverseDifference),
        (sphere(-0.875, 1.), sphere(0.875, 1.), Op::Intersection),
    ] {
        cases.push((BlendJob::new(g, a, b, op).smooth(0.5), B::Contact, 0, 0.));
    }
    cases.push((
        BlendJob::new(g, sphere(-0.5, 1.), sphere(0.5, 1.), Op::Xor),
        B::Contact,
        0,
        0.,
    ));
    for bad in [
        -1.,
        f32::NAN,
        f32::INFINITY,
        f32::MIN_POSITIVE,
        2f32.powi(-30).next_down(),
    ] {
        cases.push((same.smooth(bad), B::BadWidth, 0, 0.));
    }
    cases.push((same.smooth(2f32.powi(-30)), B::Ready, 1, 1.));
    let external = Source::Samples(SampleGrid { step: 0.5, ..g });
    cases.push((
        BlendJob::new(g, external, a, Op::Union),
        B::BadSource,
        0,
        0.,
    ));
    cases.push((
        BlendJob::new(g, Source::Samples(g), a, Op::Union),
        B::NoValue,
        0,
        0.,
    ));
    cases.push((
        BlendJob::new(g, a, sphere(2.25, 1.), Op::Union),
        B::Clipped,
        0,
        0.,
    ));
    let mut data = vec![1.; g.samples().unwrap() as usize];
    data[1234] = f32::NAN;
    let jobs = cases.iter().map(|c| c.0).collect::<Vec<_>>();
    let out = run(
        &lab,
        lab.device.create_command_encoder(&Default::default()),
        &jobs,
        Some(&data),
        None,
        2304,
    );
    for ((_, want, c, factor), s) in cases.iter().zip(&out) {
        assert_eq!(s.blend.status, *want, "{:?}", s.blend);
        if *want == B::Ready {
            assert_eq!(s.mesh.report.status, S::Valid, "{:?}", s.mesh.report);
            assert_eq!(s.mesh.report.components, *c);
            let target = factor * std::f64::consts::PI * 4. / 3.;
            assert!((volume(&s.mesh) - target).abs() <= 0.2 * target);
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn query_mesh_in_place_and_refuse_stale_or_unresolved() {
    use mopmesh::workgroup::{Batch, MeshInput, Region, SampleFailure, gpu::Preparation};
    let lab = Lab::new();
    let xyz = (0..8)
        .map(|i| {
            let [x, y, z] = [0, 1, 2]
                .map(|k| [3.25, 4., 4.][k] + if i & (1 << k) == 0 { -0.625f32 } else { 0.625 });
            [x, y, z, 1.]
        })
        .collect::<Vec<_>>();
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
    let batch = Batch::build(&[MeshInput::new(8, &faces)]).unwrap();
    let gpu = lab.runtime.upload(&batch).unwrap();
    let pos = gpu
        .positions(&app::storage(&lab.device, "box", &xyz))
        .unwrap();
    let solid = gpu
        .prepare_geometry(&pos, Preparation::new(12))
        .unwrap()
        .validate_solid()
        .unwrap();
    let g = SampleGrid::dense([21, 13, 13], [1.5, 2.5, 2.5], 0.25);
    let cube = Source::Solid { mesh: 0, epoch: 1 };
    let ball = sphere(0.75, 0.75);
    let base = BlendJob::new(g, cube, ball, Op::Union).smooth(0.6);
    let stale = BlendJob {
        b: Source::Solid { mesh: 0, epoch: 2 },
        a: ball,
        ..base
    };
    let budget = BlendJob {
        visits: 0,
        tests: 0,
        ..base
    };
    let mut e = lab.device.create_command_encoder(&Default::default());
    pos.mark_written(&mut e);
    solid.encode_capture(&mut e);
    solid.encode_validation(&mut e);
    let out = run(&lab, e, &[base, stale, budget], None, Some(&solid), 3072);
    for (r, want) in out
        .iter()
        .zip([None, Some(Region::Stale), Some(Region::Budget)])
    {
        let b = r.blend;
        assert_eq!(b.queries, g.samples().unwrap());
        assert_eq!(b.failure, want.map(SampleFailure::Distance), "{b:?}");
        assert_eq!(b.second_operand, want == Some(Region::Stale));
        if want.is_some() {
            assert_eq!(b.status, B::NoValue);
            continue;
        }
        assert_eq!(b.status, B::Ready);
        let field = |p: Point| {
            let d = minus(p, [3.25, 4., 4.]).map(|x| x.abs() - 0.625);
            let a = norm(d.map(|x| x.max(0.)))
                + d.into_iter().fold(f64::NEG_INFINITY, f64::max).min(0.);
            smooth(a, norm(minus(p, [4.75, 4., 4.])) - 0.75, 0.6)
        };
        let error = compare(g, &r.samples, field);
        assert_eq!(r.mesh.report.status, S::Valid, "{:?}", r.mesh.report);
        assert_eq!((r.mesh.report.components, r.mesh.genus), (1, 0));
        let residual = r
            .mesh
            .vertices
            .iter()
            .map(|&p| field(p).abs())
            .fold(0f64, f64::max);
        assert!(residual < 0.25);
        let mut first_root = 0f64;
        for &p in &r.mesh.vertices {
            // A bracket in any coordinate direction exhibits a surface
            // point. Take the nearest of these witnesses.
            let mut nearest = f64::INFINITY;
            for k in 0..3 {
                for sign in [-1., 1.] {
                    let sample = |t: f64| {
                        let mut pt = p;
                        pt[k] += sign * t;
                        field(pt)
                    };
                    let positive = sample(0.) >= 0.;
                    if (sample(0.25) >= 0.) == positive {
                        continue;
                    }
                    let (mut lo, mut hi) = (0., 0.25);
                    for _ in 0..32 {
                        let m = (lo + hi) * 0.5;
                        if (sample(m) >= 0.) == positive {
                            lo = m;
                        } else {
                            hi = m;
                        }
                    }
                    nearest = nearest.min(hi);
                }
            }
            first_root = first_root.max(nearest);
        }
        let mut witnesses = vec![];
        for center in [[3.25, 4., 4.], [4.75, 4., 4.]] {
            for dir in super::sphere_ref([0.; 3], 1.).into_iter().step_by(4) {
                let point = |t| [0, 1, 2].map(|k| center[k] + t * dir[k]);
                let (mut lo, mut hi) = (0., 3.);
                assert!(field(point(lo)) < 0. && field(point(hi)) > 0.);
                for _ in 0..40 {
                    let mid = (lo + hi) * 0.5;
                    if field(point(mid)) < 0. {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                witnesses.push(point(hi));
            }
        }
        let reverse = super::mesh_error(&r.mesh, field, &witnesses)[1];
        eprintln!("mesh surface {first_root} {reverse}");
        assert!(first_root < 0.25 && reverse < 0.25);
        eprintln!(
            "mesh q={} error={error:.8} residual={residual:.7} faces={} volume={:.6}",
            b.queries,
            r.mesh.report.faces,
            volume(&r.mesh)
        );
    }
    // A smaller step places nodes exactly on each box face.
    let finer = SampleGrid::dense([17; 3], [2.25, 3., 3.], 0.125);
    let pairs = [
        BlendJob::new(finer, cube, cube, Op::Union),
        BlendJob::new(finer, cube, Source::Samples(finer), Op::Union),
    ];
    let exterior = vec![1.; finer.samples().unwrap() as usize];
    let combined = run(
        &lab,
        lab.device.create_command_encoder(&Default::default()),
        &pairs,
        Some(&exterior),
        Some(&solid),
        3072,
    );
    assert_eq!(combined[0].samples, combined[1].samples);
    for (i, result) in combined.iter().enumerate() {
        assert_eq!(result.blend.status, B::Ready);
        assert_eq!(
            result.blend.queries,
            (2 - i as u32) * finer.samples().unwrap()
        );
        assert_eq!(result.blend.zeros, 11 * 11 * 11 - 9 * 9 * 9);
        assert_eq!(
            result.mesh.report.status,
            S::Valid,
            "{:?}",
            result.mesh.report
        );
        assert_eq!(result.mesh.report.components, 1);
    }
    let missing = run(
        &lab,
        lab.device.create_command_encoder(&Default::default()),
        &pairs,
        None,
        None,
        128,
    );
    assert_eq!(missing[0].blend.status, B::NoValue);
    assert_eq!(missing[1].blend.status, B::BadSource);
    // First query is inside a translated box and has no exact ray
    // projection in the available integer range, in any of three axes.
    let local = xyz
        .iter()
        .map(|p| [p[0] - 3.25, p[1] - 4., p[2] - 4., 1.])
        .collect::<Vec<_>>();
    let local_pos = gpu
        .positions(&app::storage(&lab.device, "unresolved box", &local))
        .unwrap();
    let local_solid = gpu
        .prepare_geometry(&local_pos, Preparation::new(12))
        .unwrap()
        .validate_solid()
        .unwrap();
    let mut e = lab.device.create_command_encoder(&Default::default());
    local_pos.mark_written(&mut e);
    local_solid.encode_capture(&mut e);
    local_solid.encode_validation(&mut e);
    let spec = BlendJob {
        domain: SampleGrid::dense([3; 3], [2f32.powi(-32); 3], 1.),
        ..base
    };
    let result = run(&lab, e, &[spec], None, Some(&local_solid), 128);
    assert_eq!(result[0].blend.first, Some(0));
    assert_eq!(
        result[0].blend.failure,
        Some(SampleFailure::Distance(Region::Unresolved)),
        "{:?}",
        result[0].blend
    );
}

// Independent boundary of the rotationally symmetric reference.
// At fixed x both sphere distances increase with distance from the axis.
fn radius(x: f64, k: f64) -> f64 {
    let f = |r| reference([4. + x, 4. + r, 4.], k);
    if f(0.) >= 0. {
        return 0.;
    }
    let (mut lo, mut hi) = (0., 2.);
    for _ in 0..42 {
        let r = (lo + hi) / 2.;
        if f(r) < 0. {
            lo = r;
        } else {
            hi = r;
        }
    }
    (hi + lo) * 0.5
}

fn measure_bridge(s: &Surface, k: f64, h: f64) {
    let mut left = 0.;
    if reference([4.; 3], k) > 0. {
        let mut right = 1.1;
        for _ in 0..50 {
            let mid = (left + right) * 0.5;
            if reference([4. + mid, 4., 4.], k) < 0. {
                right = mid;
            } else {
                left = mid;
            }
        }
    }
    let delta = (2.1 - left) / 1024.;
    let target = (0..1024)
        .map(|i| radius(left + (i as f64 + 0.5) * delta, k).powi(2))
        .sum::<f64>()
        * 2.
        * delta
        * std::f64::consts::PI;
    let mut contour = vec![];
    let mut samples = vec![];
    for i in 0..=384 {
        let angle = std::f64::consts::PI * i as f64 / 384.;
        let x = left + (2.1 - left) * (1. - angle.cos()) / 2.;
        let rad = radius(x, k);
        contour.push([x, rad]);
        if i % 4 == 0 {
            let t = i as f64 * 2.39996323;
            for sign in [-1., 1.] {
                samples.push([4. + sign * x, 4. + rad * t.cos(), 4. + rad * t.sin()]);
            }
        }
    }
    let [residual, reverse] = super::mesh_error(s, |p| reference(p, k), &samples);
    // Distance to the nearest sampled circle is an upper bound at
    // each tested vertex, independent of the blended field magnitude.
    let mut forward = 0f64;
    for &[x, y, z] in s
        .vertices
        .iter()
        .step_by(s.vertices.len().div_ceil(2048).max(1))
    {
        let x = (x - 4.).abs();
        let r = (y - 4.).hypot(z - 4.);
        let d = contour
            .iter()
            .map(|&[a, b]| (x - a).powi(2) + (r - b).powi(2))
            .fold(f64::INFINITY, f64::min);
        forward = forward.max(d.sqrt());
    }
    eprintln!(
        "truth v={target:.6} e={forward:.6} {reverse:.6} residual={residual:.6} neck={:.6}",
        2. * radius(0., k)
    );
    assert!(forward < 2. * h && reverse < 2. * h);
    assert!((volume(s) - target).abs() < target * 0.06);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn undersampling_can_hide_a_gap_or_a_neck() {
    let lab = Lab::new();
    let gap = spheres_grid(0.25, true);
    let mut neck = spheres_grid(0.4, false);
    neck.origin[1] += 0.2;
    neck.origin[2] += 0.2;
    let jobs = [sphere_pair(gap, 0.), sphere_pair(neck, 0.5)];
    let result = run(
        &lab,
        lab.device.create_command_encoder(&Default::default()),
        &jobs,
        None,
        None,
        4096,
    );
    for (s, count) in result.iter().zip([1, 2]) {
        assert_eq!(s.blend.status, B::Ready);
        assert_eq!(s.mesh.report.status, S::Valid, "{:?}", s.mesh.report);
        assert_eq!(s.mesh.report.components, count);
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn invalidate_even_a_short_last_slot() {
    use workgroup::config::WorkgroupConfig;
    let lab = Lab::new();
    let d = &lab.device;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_compose.wgsl")).into(),
        ),
    });
    let kernel = app::Kernel::new(
        d,
        &module,
        "prepared_compose",
        Some(WorkgroupConfig::linear(64).with_scratch_words(64)),
    );
    let small = SampleGrid::dense([3; 3], [2.; 3], 2.);
    let job = BlendJob::new(small, sphere(0., 0.5), sphere(0., 0.5), Op::Union);
    for (n, rows, len) in [(2, 2, 91), (2, 1, 128), (1, 2, 128)] {
        let words = (0..n).map(|i| job.words(i, 64)).collect::<Vec<_>>();
        let input = app::storage(d, "raw composition jobs", words.as_flattened());
        let dummy = || app::storage(d, "unused", &[0u32; 16]);
        let mut stale = vec![1f32; len];
        stale[64 + 13] = -1.;
        let output = app::storage(d, "stale samples", &stale);
        let reports = app::storage(d, "reports", &vec![[0u32; 8]; rows]);
        let mut e = d.create_command_encoder(&Default::default());
        kernel
            .bind(&[
                (0, &input),
                (1, &dummy()),
                (2, &dummy()),
                (3, &dummy()),
                (4, &dummy()),
                (5, &dummy()),
                (6, &output),
                (7, &reports),
            ])
            .encode(&mut e, 2);
        let specs = [0, 1].map(|i| FieldJob::new(job.output_grid(i, 64), MC));
        let out = lab
            .runtime
            .extract(&output, &specs, 128)
            .unwrap()
            .encode(&mut e);
        let (meshes, raw) = lab.read(e, &out, &specs, &[&output, &reports]);
        assert_eq!(meshes[0].report.status, S::Valid);
        assert_eq!(meshes[1].report.status, S::BadSample);
        assert_eq!(f32::from_bits(raw[64]), 2147483648.0);
        assert_eq!(raw[77], (-1f32).to_bits());
        if rows == 2 {
            assert_eq!(raw[len + 8], B::Resource as u32);
        }
    }
}
