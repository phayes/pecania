use super::{
    FieldJob, Lab, MC, S, SampleGrid, Surface, app, distance, minus, norm, values, volume,
};
use mopmesh::workgroup::{
    BlendJob, BlendReport, BlendStatus as B, BooleanOp, ClosingJob, ClosingReport,
    ClosingStatus as C, FieldSource,
};

// Independent direct Minkowski addition followed by a translated
// ball containment test. No distance transform or threshold helper.
fn reference(g: SampleGrid, radius: f32, src: &[f32]) -> Vec<f32> {
    let [nx, ny, nz] = g.size.map(|i| i as i32);
    let index = |x: i32, y: i32, z: i32| (x + nx * (y + ny * z)) as usize;
    let mut ball = vec![];
    for z in -16..=16 {
        for y in -16..=16 {
            for x in -16..=16 {
                if f64::from(x * x + y * y + z * z) * f64::from(g.step).powi(2)
                    <= f64::from(radius).powi(2)
                {
                    ball.push([x, y, z]);
                }
            }
        }
    }
    let inside = |x: i32, y: i32, z: i32| {
        (0..nx).contains(&x) && (0..ny).contains(&y) && (0..nz).contains(&z)
    };
    let mut wide = vec![false; g.samples().unwrap() as usize];
    let mut original = vec![];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let v = src[(g.offset + x as u32 + y as u32 * g.row + z as u32 * g.layer) as usize];
                original.push(v);
                if v < g.isovalue {
                    for &[i, j, k] in &ball {
                        assert!(inside(x + i, y + j, z + k));
                        wide[index(x + i, y + j, z + k)] = true;
                    }
                }
            }
        }
    }
    if ball.len() == 1 {
        return original;
    }
    let mut expected = vec![0.5 * g.step; wide.len()];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                if wide[index(x, y, z)]
                    && ball.iter().all(|&[i, j, k]| {
                        inside(x + i, y + j, z + k) && wide[index(x + i, y + j, z + k)]
                    })
                {
                    expected[index(x, y, z)] = -0.5 * g.step;
                }
            }
        }
    }
    expected
}

fn stats(label: &str, width: f32, s: &Surface, data: &[f32], hard: &[f32]) {
    let d = s
        .vertices
        .iter()
        .filter(|v| v[0] == 4. && v[2] == 4.)
        .map(|v| 2. * (v[1] - 4.).abs())
        .fold(0., f64::max);
    let outside = s
        .vertices
        .iter()
        .filter(|v| (v[0] - 4.).abs() >= 1.1)
        .map(|v| {
            let center = if v[0] < 4. { 2.9 } else { 5.1 };
            (norm(minus(*v, [center, 4., 4.])) - 1.).abs()
        })
        .fold(0., f64::max);
    let fill = data
        .iter()
        .zip(hard)
        .filter(|(v, h)| **v < 0. && **h >= 0.)
        .count();
    eprintln!(
        "{label} {width} {:?} c={} d={d:.6} outer={outside:.6} added={fill} V={:.6}",
        s.report.status,
        s.report.components,
        volume(s)
    );
}

#[test]
#[ignore = "requires a GPU adapter"]
fn drape_spheres() {
    let lab = Lab::new();
    let g = SampleGrid::dense([55, 37, 37], [0.625, 1.75, 1.75], 0.125);
    let ball = |x| FieldSource::Sphere {
        center: [x, 4., 4.],
        radius: 1.,
    };
    let pair = BlendJob::new(g, ball(2.9), ball(5.1), BooleanOp::Union);
    let step = g.samples().unwrap() as usize;
    let widths = [0., 0.5, 1., 1.9];
    let mut e = lab.device.create_command_encoder(&Default::default());
    let combined = lab
        .runtime
        .compose(&widths.map(|w| pair.smooth(w)), None, None)
        .unwrap()
        .encode(&mut e);
    let out = combined.extract(MC, 10000).unwrap().encode(&mut e);
    let jobs = |grids: &[SampleGrid]| {
        grids
            .iter()
            .map(|&g| FieldJob::new(g, MC))
            .collect::<Vec<_>>()
    };
    let (surfaces, data) = lab.read(
        e,
        &out,
        &jobs(combined.grids()),
        &[combined.reports(), combined.samples()],
    );
    let (reports, data) = data.split_at(8 * widths.len());
    let data: &[f32] = bytemuck::cast_slice(data);
    let hard = &data[..step];
    for (i, s) in surfaces.iter().enumerate() {
        assert_eq!(
            BlendReport::from_bytes(bytemuck::cast_slice(&reports[8 * i..][..8]))
                .unwrap()
                .status,
            B::Ready
        );
        stats("blend", widths[i], s, &data[i * step..][..step], hard);
        assert_eq!(s.report.status, S::Valid);
    }
    let identity = &surfaces[0];
    let radii = [0., 0.125, 0.25, 0.5, 0.75, 1.];
    let specs = radii.map(|r| ClosingJob::new(combined.grids()[0], r));
    let mut e = lab.device.create_command_encoder(&Default::default());
    let fields = lab
        .runtime
        .close_grid(combined.samples(), &specs)
        .unwrap()
        .encode(&mut e);
    let out = fields.extract(MC, 10000).unwrap().encode(&mut e);
    let (surfaces, data) = lab.read(
        e,
        &out,
        &jobs(fields.grids()),
        &[fields.reports(), fields.samples()],
    );
    let (reports, data) = data.split_at(4 * radii.len());
    for (i, s) in surfaces.iter().enumerate() {
        let r = ClosingReport::from_bytes(bytemuck::cast_slice(&reports[4 * i..][..4])).unwrap();
        assert_eq!(r.status, C::Ready, "{r:?}");
        let actual: &[f32] = bytemuck::cast_slice(&data[i * step..][..step]);
        let expected = reference(g, radii[i], hard);
        assert_eq!(
            actual
                .iter()
                .zip(&expected)
                .position(|(a, b)| a.to_bits() != b.to_bits()),
            None,
            "radius {}",
            radii[i]
        );
        stats("close", radii[i], s, actual, hard);
        assert_eq!(s.report.status, S::Valid);
        assert_eq!(
            (s.report.components, s.genus),
            (if i == 0 { 2 } else { 1 }, 0)
        );
    }
    assert_eq!(surfaces[0].vertices, identity.vertices);
    assert_eq!(surfaces[0].faces, identity.faces);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn strided_and_failed_neighbors() {
    let lab = Lab::new();
    let mut g = SampleGrid::dense([23; 3], [2.625; 3], 0.125);
    g.row = 25;
    g.layer = 625;
    g.offset = 13;
    g.isovalue = 1.5;
    let data = values(g, |p| distance(p, [4.; 3]) + 0.75);
    let input = app::storage(&lab.device, "input", &data);
    let mut bad = g;
    bad.offset = u32::MAX;
    let jobs = [
        ClosingJob::new(g, 0.),
        ClosingJob::new(g, 0.625),
        ClosingJob::new(g, -1.),
        ClosingJob::new(bad, 0.),
        ClosingJob::new(g, 1.),
        ClosingJob::new(g, 0.0625),
    ];
    let mut e = lab.device.create_command_encoder(&Default::default());
    let fields = lab
        .runtime
        .close_grid(&input, &jobs)
        .unwrap()
        .encode(&mut e);
    let out = fields.extract(MC, 3072).unwrap().encode(&mut e);
    let specs = fields
        .grids()
        .iter()
        .map(|&g| FieldJob::new(g, MC))
        .collect::<Vec<_>>();
    let (meshes, raw) = lab.read(e, &out, &specs, &[fields.reports(), fields.samples()]);
    let (reports, raw) = raw.split_at(4 * jobs.len());
    let n = g.samples().unwrap() as usize;
    for (i, status) in [
        C::Ready,
        C::Ready,
        C::BadRadius,
        C::InvalidGrid,
        C::Clipped,
        C::Ready,
    ]
    .into_iter()
    .enumerate()
    {
        let report =
            ClosingReport::from_bytes(bytemuck::cast_slice(&reports[4 * i..][..4])).unwrap();
        assert_eq!(report.status, status);
        let s = &meshes[i];
        assert_eq!(
            s.report.status == S::Valid,
            status == C::Ready,
            "{i} {:?}",
            s.report
        );
        if status == C::Ready {
            let expected = reference(g, jobs[i].radius, &data);
            assert_eq!(
                raw[i * n..][..n],
                *bytemuck::cast_slice::<f32, u32>(&expected)
            );
            let err = s
                .vertices
                .iter()
                .map(|&p| (norm(minus(p, [4.; 3])) - 0.75).abs())
                .fold(0., f64::max);
            eprintln!("sphere {} max={err:.7}", jobs[i].radius);
            assert!(err <= f64::from(g.step) * 0.51);
            assert_eq!((s.report.components, s.genus), (1, 0));
        } else {
            assert_eq!(raw[i * n], 2147483648f32.to_bits());
            assert!(s.vertices.is_empty());
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn filled_groove() {
    let lab = Lab::new();
    let g = SampleGrid::dense([31; 3], [2.125; 3], 0.125);
    // A channel open at both ends in a continuous block. Field units
    // are exact distances to the defining planes, combined by max/min.
    let side = |sign: f32| {
        values(g, |[x, y, z]| {
            let (x, y, z) = (x - 4., y - 4., z - 4.);
            (x.abs() - 1.0625)
                .max(y.abs() - 0.8125)
                .max(z.abs() - 0.8125)
                .max((0.1875 - sign * x).min(z + 0.0625))
        })
    };
    let samples = [side(-1.), side(1.)].concat();
    let input = app::storage(&lab.device, "two shoulders", &samples);
    let n = g.samples().unwrap() as usize;
    let a = FieldSource::Samples(g);
    let b = FieldSource::Samples(SampleGrid {
        offset: n as u32,
        ..g
    });
    let widths = [0., 0.5, 1.];
    let radii = [0., 0.25, 0.5];
    let mut e = lab.device.create_command_encoder(&Default::default());
    let combined = lab
        .runtime
        .compose(
            &widths.map(|k| BlendJob::new(g, a, b, BooleanOp::Union).smooth(k)),
            Some(&input),
            None,
        )
        .unwrap()
        .encode(&mut e);
    let closed = lab
        .runtime
        .close_grid(combined.samples(), &radii.map(|r| ClosingJob::new(g, r)))
        .unwrap()
        .encode(&mut e);
    let raw = app::finish(
        &lab.device,
        &lab.queue,
        e,
        &[
            combined.reports(),
            closed.reports(),
            combined.samples(),
            closed.samples(),
        ],
    );
    let (br, raw) = raw.split_at(8 * 3);
    let (cr, raw) = raw.split_at(4 * 3);
    let d: &[f32] = bytemuck::cast_slice(raw);
    let (blend, close) = d.split_at(3 * n);
    let count = |v: &[f32]| {
        let mut sum = 0;
        for z in 15..=21 {
            for y in 9..=21 {
                for x in 14..=16 {
                    sum += usize::from(v[x + 31 * (y + 31 * z)] < 0.);
                }
            }
        }
        sum
    };
    for i in 0..3 {
        assert_eq!(
            BlendReport::from_bytes(bytemuck::cast_slice(&br[8 * i..][..8]))
                .unwrap()
                .status,
            B::Ready
        );
        assert_eq!(
            ClosingReport::from_bytes(bytemuck::cast_slice(&cr[4 * i..][..4]))
                .unwrap()
                .status,
            C::Ready
        );
        let row = &close[i * n..][..n];
        assert_eq!(row, reference(g, radii[i], &blend[..n]));
        eprintln!(
            "groove k={} fills {} r={} fills {} / 273",
            widths[i],
            count(&blend[i * n..][..n]),
            radii[i],
            count(row)
        );
    }
    assert_eq!(count(&blend[..n]), 0);
    assert!(count(&close[n..2 * n]) > 0);
    assert!(count(&blend[2 * n..]) > count(&blend[n..2 * n]));
}

#[test]
#[ignore = "requires a GPU adapter"]
fn short_closing_storage() {
    use mopmesh::wgpu;
    use workgroup::config::WorkgroupConfig;
    let lab = Lab::new();
    let d = &lab.device;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_close.wgsl")).into(),
        ),
    });
    let g = SampleGrid::dense([5; 3], [2.; 3], 1.);
    let job = ClosingJob::new(g, 1.);
    let input = app::storage(d, "ball", &values(g, |p| distance(p, [4.; 3]) - 0.5));
    for (n, rows, len, temp_len, scratch) in [
        (2, 2, 253, 256, 64),
        (2, 2, 256, 253, 64),
        (1, 2, 256, 256, 64),
        (2, 1, 256, 256, 64),
        (2, 2, 256, 256, 32),
    ] {
        let kernel = app::Kernel::new(
            d,
            &module,
            "prepared_close",
            Some(WorkgroupConfig::linear(64).with_scratch_words(scratch)),
        );
        let desc = app::storage(d, "closing jobs", &vec![job.words(128); n]);
        let temp = app::storage(d, "short workspace", &vec![0f32; temp_len]);
        let mut stale = vec![1f32; len];
        stale[128 + 62] = -1.;
        let output = app::storage(d, "stale samples", &stale);
        let reports = app::storage(d, "reports", &vec![[0u32; 4]; rows]);
        let mut e = d.create_command_encoder(&Default::default());
        kernel
            .bind(&[
                (0, &desc),
                (1, &input),
                (2, &output),
                (3, &temp),
                (4, &reports),
            ])
            .encode(&mut e, 2);
        let raw = app::finish(d, &lab.queue, e, &[&output, &reports]);
        assert_eq!(raw[128], 2147483648f32.to_bits());
        if scratch == 64 {
            assert_eq!(raw[len], C::Ready as u32);
            assert_eq!(raw[62], (-0.5f32).to_bits());
            assert_eq!(raw[128 + 62], (-1f32).to_bits());
        } else {
            assert_eq!(raw[len], C::Resource as u32);
            assert_eq!(raw[0], 2147483648f32.to_bits());
        }
        if rows == 2 {
            assert_eq!(raw[len + 4], C::Resource as u32);
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn largest_ball_and_mixed_slots() {
    let lab = Lab::new();
    let g = SampleGrid {
        padding: 3,
        ..SampleGrid::dense([35; 3], [2.; 3], 0.1)
    };
    let smaller = SampleGrid {
        padding: 2,
        ..SampleGrid::dense([15; 3], [2.; 3], 0.1)
    };
    let mut src = vec![1f32; g.samples().unwrap() as usize];
    src[17 * (35 * 35 + 35 + 1)] = -1.;
    let mut small = smaller;
    small.offset = src.len() as u32;
    let mut row = vec![1f32; small.samples().unwrap() as usize];
    row[7 * (15 * 15 + 15 + 1)] = -1.;
    src.extend(row);
    let input = app::storage(&lab.device, "singletons", &src);
    let specs = [
        ClosingJob::new(g, 1.6),
        ClosingJob::new(small, 0.5),
        ClosingJob::new(small, -1.),
    ];
    let mut e = lab.device.create_command_encoder(&Default::default());
    let one = lab
        .runtime
        .close_grid(&input, &specs)
        .unwrap()
        .encode(&mut e);
    let two = lab
        .runtime
        .close_grid(one.samples(), &[ClosingJob::new(one.grids()[2], 0.)])
        .unwrap()
        .encode(&mut e);
    let raw = app::finish(
        &lab.device,
        &lab.queue,
        e,
        &[one.reports(), two.reports(), one.samples()],
    );
    for (i, status) in [C::Ready, C::Ready, C::BadRadius, C::BadSample]
        .into_iter()
        .enumerate()
    {
        let r = ClosingReport::from_bytes(bytemuck::cast_slice(&raw[4 * i..][..4])).unwrap();
        assert_eq!(r.status, status);
        if i == 3 {
            assert_eq!(r.first, Some(0));
        }
        if i < 2 {
            let grid = one.grids()[i];
            let expected = reference(specs[i].grid, specs[i].radius, &src);
            assert_eq!(grid.padding, specs[i].grid.padding);
            assert_eq!(
                raw[16 + grid.offset as usize..][..expected.len()],
                *bytemuck::cast_slice::<f32, u32>(&expected)
            );
        }
    }
}
