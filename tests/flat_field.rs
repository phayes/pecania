//! End-to-end field extraction on the stored samples.
#[path = "../examples/support/workgroup.rs"]
#[allow(dead_code, unused_imports)]
mod app;
use mopmesh::{
    wgpu,
    workgroup::{
        Batch,
        Extractor::{MarchingCubes as MC, SurfaceNets as SN},
        FieldJob, FieldReport, FieldStatus as S, SampleGrid,
        gpu::Runtime,
    },
};

#[path = "support/blending.rs"]
mod blending;
#[path = "support/closing.rs"]
mod closing;

struct Lab {
    device: wgpu::Device,
    queue: wgpu::Queue,
    runtime: Runtime,
}
struct Surface {
    report: FieldReport,
    vertices: Vec<[f64; 3]>,
    faces: Vec<[u32; 3]>,
    genus: u32,
}
impl Lab {
    fn new() -> Self {
        let (device, queue) = app::device();
        let runtime = Runtime::new(&device);
        assert!(mopmesh::geometry_pipeline_options(&[]).metal_strict_math);
        Self {
            device,
            queue,
            runtime,
        }
    }
    fn run(&self, values: &[f32], jobs: &[FieldJob], capacity: u32) -> Vec<Surface> {
        let input = app::storage(&self.device, "samples", values);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let out = self
            .runtime
            .extract(&input, jobs, capacity)
            .unwrap()
            .encode(&mut encoder);
        self.read(encoder, &out, jobs, &[]).0
    }
    fn read(
        &self,
        encoder: wgpu::CommandEncoder,
        out: &mopmesh::workgroup::gpu::FieldOutput,
        jobs: &[FieldJob],
        extra: &[&wgpu::Buffer],
    ) -> (Vec<Surface>, Vec<u32>) {
        let mut buffers = extra.to_vec();
        buffers.extend([
            out.reports(),
            out.positions().values(),
            out.batch().mesh(),
            out.triangles(),
        ]);
        let raw = app::finish(&self.device, &self.queue, encoder, &buffers);
        let cut = extra.iter().map(|b| b.size() as usize / 4).sum();
        let (extra, data) = raw.split_at(cut);
        let (reports, tail) = data.split_at(jobs.len() * 16);
        let (points, tail) = tail.split_at(out.positions().values().size() as usize / 4);
        let (mesh, indices) = tail.split_at(out.batch().mesh().size() as usize / 4);
        let batch = Batch::from_words(mesh.to_vec()).unwrap();
        let surfaces = jobs
            .iter()
            .enumerate()
            .map(|(i, job)| {
                let raw = &reports[16 * i..][..16];
                let report = FieldReport::from_bytes(bytemuck::cast_slice(raw))
                    .unwrap_or_else(|| panic!("report {i}: {raw:?}"));
                assert_eq!(
                    (report.generation, report.method),
                    (job.grid.generation, job.method)
                );
                let layout = batch.layout().meshes()[i];
                let view = batch.mesh(i).unwrap();
                let topo = view.surface_topology().unwrap();
                assert_eq!(topo.boundary_loops(), 0);
                if report.status == S::Valid {
                    assert_eq!(
                        (layout.vertex_count, layout.face_count, topo.components()),
                        (report.vertices, report.faces, report.components)
                    );
                } else {
                    assert_eq!((layout.vertex_count, layout.face_count), (0, 0));
                }
                let vertices = (0..layout.vertex_count)
                    .map(|v| {
                        std::array::from_fn(|k| {
                            f32::from_bits(points[4 * (layout.vertex_base + v) as usize + k]) as f64
                        })
                    })
                    .collect();
                let faces = (0..layout.face_count)
                    .map(|f| {
                        let t = view.face_vertices(f).unwrap();
                        assert_eq!(t, indices[3 * (layout.face_base + f) as usize..][..3]);
                        t
                    })
                    .collect();
                Surface {
                    report,
                    vertices,
                    faces,
                    genus: topo.total_genus(),
                }
            })
            .collect();
        (surfaces, extra.to_vec())
    }
}

fn values(g: SampleGrid, mut f: impl FnMut([f32; 3]) -> f32) -> Vec<f32> {
    let mut values = vec![f32::NAN; g.required_values().unwrap() as usize];
    for z in 0..g.size[2] {
        for y in 0..g.size[1] {
            for x in 0..g.size[0] {
                let p = std::array::from_fn(|i| g.origin[i] + g.step * [x, y, z][i] as f32);
                values[(g.offset + x + y * g.row + z * g.layer) as usize] = f(p);
            }
        }
    }
    values
}
fn distance(p: [f32; 3], c: [f32; 3]) -> f32 {
    let [x, y, z] = [0, 1, 2].map(|i| p[i] - c[i]);
    x.hypot(y).hypot(z)
}

#[test]
#[ignore = "requires a GPU adapter"]
fn both_extractors_share_samples() {
    let lab = Lab::new();
    let mut g = SampleGrid::dense([15; 3], [2.25; 3], 0.25);
    g.offset = 3;
    g.row = 17;
    g.layer = 260;
    let samples = values(g, |p| distance(p, [4.; 3]) - 1.);
    let pair = [SN, MC].map(|m| FieldJob::new(g, m));
    for out in lab.run(&samples, &pair, 2048) {
        eprintln!("{:?}", out.report);
        assert_eq!(out.report.status, S::Valid);
        assert_eq!((out.report.components, out.genus), (1, 0));
        assert_eq!(out.report.ties, 6);
        assert!(out.vertices.len() > 100);
        assert_eq!(out.faces.len(), 2 * out.vertices.len() - 4);
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn distinguish_disks_from_a_tunnel() {
    let lab = Lab::new();
    let g = SampleGrid::dense([4; 3], [1.; 3], 1.);
    let mut data = vec![];
    let mut jobs = vec![];
    for n in [1., 2., 3., 4., 7.] {
        let mut a = g;
        a.offset = data.len() as u32;
        jobs.extend([SN, MC].map(|m| FieldJob::new(a, m)));
        data.extend(values(g, |p| {
            if p == [2.; 3] || p == [3.; 3] { -n } else { 1. }
        }));
    }
    let out = lab.run(&data, &jobs, 96);
    for (i, s) in out.iter().enumerate() {
        eprintln!("{i} {:?}", s.report);
    }
    for (i, s) in out.iter().enumerate() {
        let wanted = if i / 2 == 2 {
            S::Singular
        } else if i % 2 == 0 {
            S::Multiple
        } else {
            S::Valid
        };
        assert_eq!(s.report.status, wanted);
        if wanted == S::Valid {
            assert_eq!(s.report.tunnels, u32::from(i > 5));
            assert_eq!(s.report.components, if i < 4 { 2 } else { 1 });
            assert_eq!(s.genus, 0);
        }
    }
}

#[path = "support/closest.rs"]
#[allow(dead_code)]
mod closest;
use closest::{Point, Triangle, cross, dot, minus};

fn mesh_error(s: &Surface, f: impl Fn(Point) -> f64, reference: &[Point]) -> [f64; 2] {
    let mut forward = 0f64;
    let mut parts = vec![];
    for &face in &s.faces {
        let coords = face.map(|id| s.vertices[id as usize]);
        let t = Triangle::new(coords).unwrap();
        for p in coords {
            forward = forward.max(f(p).abs());
        }
        for q in [[0.5, 0.5, 0.], [0., 0.5, 0.5], [0.5, 0., 0.5], [1. / 3.; 3]] {
            forward = forward.max(f(t.at(q)).abs());
        }
        let lo = [0, 1, 2].map(|k| coords.map(|p| p[k]).into_iter().reduce(f64::min).unwrap());
        let hi = [0, 1, 2].map(|k| coords.map(|p| p[k]).into_iter().reduce(f64::max).unwrap());
        parts.push((t, lo, hi));
    }
    let mut reverse = 0f64;
    for &p in reference {
        let mut best = f64::INFINITY;
        for &(t, lo, hi) in &parts {
            let d = minus(p, [0, 1, 2].map(|k| p[k].clamp(lo[k], hi[k])));
            if dot(d, d) < best {
                best = best.min(t.closest(p).squared);
            }
        }
        reverse = reverse.max(best.sqrt());
    }
    [forward, reverse]
}
fn sphere_ref(c: Point, r: f64) -> Vec<Point> {
    (0..512)
        .map(|i| {
            let z = (i as f64 + 0.5) / 256. - 1.;
            let t = i as f64 * std::f64::consts::PI * (3. - 5f64.sqrt());
            let xy = (1. - z * z).sqrt();
            [0, 1, 2].map(|k| c[k] + r * [xy * t.cos(), xy * t.sin(), z][k])
        })
        .collect()
}
fn norm(p: Point) -> f64 {
    dot(p, p).sqrt()
}

fn volume(s: &Surface) -> f64 {
    s.faces
        .iter()
        .map(|&t| {
            let [a, b, c] = t.map(|v| s.vertices[v as usize]);
            dot(a, cross(b, c)) / 6.
        })
        .sum()
}

#[test]
#[ignore = "requires a GPU adapter"]
fn refinement_and_alignment() {
    let lab = Lab::new();
    let reference = sphere_ref([4.; 3], 1.);
    for shifted in [false, true] {
        let mut prior = [[2.; 2]; 2];
        for scale in [3, 5, 8] {
            let step = 1. / scale as f32;
            let dim = 4 * scale + 1;
            let g = SampleGrid::dense(
                [dim; 3],
                [if shifted { 2. + 0.5 * step } else { 2. }; 3],
                step,
            );
            let samples = values(g, |p| distance(p, [4.; 3]) - 1.);
            let pair = [SN, MC].map(|m| FieldJob::new(g, m));
            for (k, out) in lab
                .run(&samples, &pair, 80 * scale * scale)
                .iter()
                .enumerate()
            {
                let r = out.report;
                assert_eq!(r.status, S::Valid, "{r:?}");
                assert_eq!((r.components, out.genus), (1, 0));
                let err = mesh_error(out, |p| norm(minus(p, [4.; 3])) - 1., &reference);
                eprintln!(
                    "sphere {scale} {shifted} {:?} nodes={} v={} f={} ties={} volume={:.6} error={err:.7?}",
                    r.method,
                    r.samples,
                    r.vertices,
                    r.faces,
                    r.ties,
                    volume(out)
                );
                for j in 0..2 {
                    assert!(err[j] < prior[k][j] && err[j] < 2. * f64::from(step));
                }
                prior[k] = err;
            }
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn topology_clipping_and_retries() {
    let lab = Lab::new();
    let g = SampleGrid::dense([17; 3], [2.; 3], 0.25);
    let mut data = vec![];
    let mut jobs = vec![];
    let mut targets = vec![];
    for (i, (f, status, components, genus)) in [
        (
            values(g, |[x, y, z]| {
                ((x - 4.).hypot(y - 4.) - 1.).hypot(z - 4.) - 0.375
            }),
            S::Valid,
            1,
            1,
        ),
        (
            values(g, |p| {
                distance(p, [3.25, 4., 4.]).min(distance(p, [4.75, 4., 4.])) - 0.5
            }),
            S::Valid,
            2,
            0,
        ),
        (
            values(g, |p| distance(p, [2., 4., 4.]) - 0.5),
            S::Clipped,
            0,
            0,
        ),
        (values(g, |_| 1.), S::Valid, 0, 0),
        (values(g, |_| f32::INFINITY), S::BadSample, 0, 0),
        (values(g, |_| f32::from_bits(1)), S::BadSample, 0, 0),
        (values(g, |_| f32::NAN), S::BadSample, 0, 0),
        // A radius below half a cell is missed between nodes.
        (values(g, |p| distance(p, [4.125; 3]) - 0.1), S::Valid, 0, 0),
    ]
    .into_iter()
    .enumerate()
    {
        let mut job = g;
        job.generation = 1 + i as u32;
        job.offset = data.len() as u32;
        data.extend(f);
        for method in [SN, MC] {
            jobs.push(FieldJob::new(job, method));
            targets.push((status, components, genus));
        }
    }
    for bad in [
        SampleGrid { row: 0, ..g },
        SampleGrid { layer: 18, ..g },
        SampleGrid { generation: 0, ..g },
        SampleGrid {
            offset: u32::MAX,
            ..g
        },
        SampleGrid { step: 1e-20, ..g },
        SampleGrid {
            size: [65536; 3],
            ..g
        },
        SampleGrid {
            isovalue: f32::NAN,
            ..g
        },
    ] {
        jobs.push(FieldJob::new(bad, MC));
        targets.push((S::InvalidGrid, 0, 0));
    }
    let small = lab.run(&data, &jobs, 100);
    let cap = small
        .iter()
        .filter_map(|m| m.report.required_capacity())
        .max()
        .unwrap();
    assert!(cap > 100);
    assert!(
        small[..4]
            .iter()
            .all(|s| s.report.status == S::Capacity && s.faces.is_empty())
    );
    let out = lab.run(&data, &jobs, cap);
    for (i, (m, want)) in out.iter().zip(&targets).enumerate() {
        assert_eq!(
            (m.report.status, m.report.components, m.genus),
            *want,
            "#{i} {:?}",
            m.report
        );
        if i < 4 {
            assert_eq!(m.report.faces, small[i].report.faces);
            eprintln!(
                "topology {i} v={} f={} volume={:.6}",
                m.vertices.len(),
                m.faces.len(),
                volume(m)
            );
        } else {
            assert_eq!(m.report.status, small[i].report.status);
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn shared_checkerboard_face() {
    let lab = Lab::new();
    let g = SampleGrid::dense([4; 3], [0.; 3], 1.);
    let mut data = vec![];
    let mut jobs = vec![];
    for n in [0.5, 1., 2.] {
        for axis in 0..3 {
            let job = SampleGrid {
                offset: data.len() as u32,
                ..g
            };
            jobs.extend([SN, MC].map(|m| FieldJob::new(job, m)));
            data.extend(values(g, |mut p| {
                p.swap(axis, 2);
                if p == [1., 1., 1.] || p == [2., 2., 1.] {
                    -n
                } else {
                    1.
                }
            }));
        }
    }
    for (i, out) in lab.run(&data, &jobs, 128).iter().enumerate() {
        let desired = if i / 6 == 1 {
            S::Singular
        } else if i % 2 == 0 {
            S::Multiple
        } else {
            S::Valid
        };
        assert_eq!(out.report.status, desired, "{i} {:?}", out.report);
        if desired == S::Valid {
            assert_eq!(out.report.components, if i / 6 == 0 { 2 } else { 1 });
            assert_eq!(out.genus, 0);
        }
    }
}

// Count requested, concurrent GPU buffer bytes, including sample input
// and one report readback. Excludes driver padding, pipelines and caches.
fn peak_bytes(layout: &mopmesh::workgroup::BatchLayout, n: u32, capacity: u32) -> u64 {
    use mopmesh::workgroup::{
        BuildReport, ContactReport, DESC_WORDS, HEADER_WORDS, InspectionReport, SolidReport,
        VertexReport, gpu::Preparation,
    };
    assert_eq!(layout.meshes().len(), 1);
    let s = layout.sizes();
    let p = Preparation::new(capacity)
        .with_features()
        .with_index()
        .storage(layout);
    let packed = 4
        * (u64::from(s.mesh_words)
            + u64::from(s.claim_words)
            + u64::from(s.edit_words)
            + (HEADER_WORDS + DESC_WORDS) as u64);
    let input = 4 * u64::from(n) + FieldJob::BYTES as u64;
    let extract = 8 * u64::from(n) + 28 * u64::from(capacity) + 8 + FieldReport::BYTES as u64;
    let build = (BuildReport::BYTES + VertexReport::BYTES) as u64 + 8;
    let inspect = 24 * u64::from(capacity) + InspectionReport::BYTES as u64;
    let prepare = p.triangles
        + p.captures
        + p.descriptors
        + p.features
        + p.items
        + p.branches
        + p.nodes
        + p.reservations
        + 4 * u64::from(p.levels)
        + 4;
    let check = (ContactReport::BYTES + SolidReport::BYTES) as u64 + 16;
    packed + input + extract + build + inspect + prepare + check + 2 * FieldReport::BYTES as u64
}

#[test]
#[ignore = "benchmark, requires timestamp queries and MOPMESH_BENCH=1"]
fn field_timings() {
    use std::time::Instant;
    use workgroup::config::WorkgroupConfig;
    if std::env::var_os("MOPMESH_BENCH").is_none() {
        return;
    }
    let adapter =
        pollster::block_on(wgpu::Instance::default().request_adapter(&Default::default())).unwrap();
    let (d, q) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::TIMESTAMP_QUERY,
        ..Default::default()
    }))
    .unwrap();
    eprintln!("{:?}", adapter.get_info().name);
    let runtime = Runtime::new(&d);
    let queries = d.create_query_set(&wgpu::QuerySetDescriptor {
        label: None,
        ty: wgpu::QueryType::Timestamp,
        count: 2,
    });
    let resolved = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::QUERY_RESOLVE,
        mapped_at_creation: false,
    });
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("field extraction"),
        source: wgpu::ShaderSource::Wgsl(
            include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_extract.wgsl")).into(),
        ),
    });
    let kernel = app::Kernel::new(
        &d,
        &module,
        "prepared_extract",
        Some(WorkgroupConfig::linear(64).with_scratch_words(64)),
    );
    for shifted in [false, true] {
        for scale in [3, 5, 8] {
            let step = 1. / scale as f32;
            let g = SampleGrid::dense(
                [4 * scale + 1; 3],
                [if shifted { 2. + 0.5 * step } else { 2. }; 3],
                step,
            );
            let samples = values(g, |p| distance(p, [4.; 3]) - 1.);
            let input = app::storage(&d, "samples", &samples);
            for method in [SN, MC] {
                let job = FieldJob::new(g, method);
                let n = g.samples().unwrap();
                let mut e = d.create_command_encoder(&Default::default());
                let size = runtime.extract(&input, &[job], 1).unwrap().encode(&mut e);
                let report = app::finish(&d, &q, e, &[size.reports()]);
                let requested = FieldReport::from_bytes(bytemuck::cast_slice(&report)).unwrap();
                assert_eq!(requested.status, S::Capacity);
                let cap = requested.required_capacity().unwrap();
                let empty =
                    |words: u32| app::storage(&d, "field output", &vec![0u32; words as usize]);
                let interim = empty(16);
                let bindings = kernel.bind(&[
                    (0, &app::storage(&d, "grid", &job.words(cap, n))),
                    (1, &input),
                    (2, &empty(2 * n)),
                    (3, &empty(4 * cap)),
                    (4, &empty(3 * cap)),
                    (5, &empty(2)),
                    (6, &interim),
                ]);
                let mut gpu = vec![];
                let mut wall = vec![];
                let mut bytes = 0;
                for rep in 0..23 {
                    let mut e = d.create_command_encoder(&Default::default());
                    bindings.encode_timed(
                        &mut e,
                        1,
                        Some(wgpu::ComputePassTimestampWrites {
                            query_set: &queries,
                            beginning_of_pass_write_index: Some(0),
                            end_of_pass_write_index: Some(1),
                        }),
                    );
                    e.resolve_query_set(&queries, 0..2, &resolved, 0);
                    let stamps = app::finish(&d, &q, e, &[&resolved, &interim]);
                    let raw = FieldReport::from_bytes(bytemuck::cast_slice(&stamps[4..])).unwrap();
                    assert_eq!(
                        (raw.status, raw.vertices, raw.faces),
                        (S::Indexed, requested.vertices, cap)
                    );
                    let tick =
                        |i: usize| u64::from(stamps[i * 2]) | (u64::from(stamps[i * 2 + 1]) << 32);
                    assert!(tick(1) > tick(0));
                    let start = Instant::now();
                    let mut e = d.create_command_encoder(&Default::default());
                    let out = runtime.extract(&input, &[job], cap).unwrap().encode(&mut e);
                    let raw = app::finish(&d, &q, e, &[out.reports()]);
                    let elapsed = start.elapsed().as_secs_f64() * 1000.;
                    let result = FieldReport::from_bytes(bytemuck::cast_slice(&raw)).unwrap();
                    assert_eq!(result.status, S::Valid, "{result:?}");
                    assert_eq!(result.faces, cap);
                    bytes = peak_bytes(out.batch().layout(), n, cap);
                    if rep >= 2 {
                        gpu.push(
                            (tick(1) - tick(0)) as f64 * f64::from(q.get_timestamp_period()) / 1e6,
                        );
                        wall.push(elapsed);
                    }
                }
                gpu.sort_by(f64::total_cmp);
                wall.sort_by(f64::total_cmp);
                eprintln!(
                    "cost,{scale},{shifted},{method:?},{n},{cap},{bytes},{:.4},{:.4},{:.4},{:.4}",
                    gpu[10], gpu[19], wall[10], wall[19]
                );
            }
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn optional_remeshing() {
    use mopmesh::workgroup::{
        RemeshingReport, SolidReport, SolidStatus,
        gpu::{Preparation, Remeshing},
    };
    let lab = Lab::new();
    let g = SampleGrid::dense([15; 3], [2.375; 3], 0.25);
    let samples = values(g, |p| distance(p, [4.; 3]) - 1.);
    let input = app::storage(&lab.device, "sphere", &samples);
    for method in [SN, MC] {
        let mut e = lab.device.create_command_encoder(&Default::default());
        let out = lab
            .runtime
            .extract(&input, &[FieldJob::new(g, method)], 2048)
            .unwrap()
            .encode(&mut e);
        let raw = app::finish(&lab.device, &lab.queue, e, &[out.reports()]);
        let source = FieldReport::from_bytes(bytemuck::cast_slice(&raw)).unwrap();
        assert_eq!(source.status, S::Valid);
        let gpu = out.batch();
        let mut ms = vec![];
        for i in 0..6 {
            let start = std::time::Instant::now();
            let mut e = lab.device.create_command_encoder(&Default::default());
            let original = gpu.capture_surface(out.positions(), 2048).unwrap();
            let plan = Remeshing::uniform(&original, 0.25, 1);
            let pass = gpu.remesh(out.positions(), plan).unwrap();
            let checked = pass
                .output()
                .prepare_geometry(pass.positions(), Preparation::new(2048))
                .unwrap()
                .validate_solid()
                .unwrap();
            original.encode(&mut e);
            pass.encode(&mut e);
            checked.encode_capture(&mut e);
            checked.encode_validation(&mut e);
            let raw = app::finish(
                &lab.device,
                &lab.queue,
                e,
                &[pass.reports(), checked.reports()],
            );
            let elapsed = start.elapsed().as_secs_f64() * 1000.;
            let (a, b) = raw.split_at(RemeshingReport::WORDS);
            let result = RemeshingReport::from_words(a).unwrap();
            let check = SolidReport::from_bytes(bytemuck::cast_slice(b)).unwrap();
            if i == 0 {
                eprintln!(
                    "remesh {method:?} {:?} rounds={} {} -> {} faces, {} splits {} collapses {} flips, solid={:?}",
                    result.stop,
                    result.rounds,
                    source.faces,
                    result.counts.faces,
                    result.splits,
                    result.collapses,
                    result.flips,
                    check.status
                );
            } else {
                ms.push(elapsed);
            }
            assert!(result.usable());
            assert_eq!(check.status, SolidStatus::Solid);
        }
        ms.sort_by(f64::total_cmp);
        eprintln!("remesh validated {method:?} median={:.3}", ms[2]);
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn exact_decisions_in_a_consumer_shader() {
    let lab = Lab::new();
    let source = app::shader_from(
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/shaders"),
        "flat_field",
    );
    let module = lab
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
    let mut cells = vec![];
    // Every binary corner configuration, at two signs and unequal
    // magnitudes. Compare GPU loop counts to an unoriented CPU graph.
    for mask in 0..256 {
        let cell = std::array::from_fn::<_, 8, _>(|i| {
            if mask & (1 << i) == 0 {
                1. + i as f32 * 0.25
            } else {
                -1.25 - i as f32 * 0.125
            }
        });
        cells.push(cell);
        cells.push(cell.map(|x| -x));
    }
    for mask in 0..256 {
        cells.push(std::array::from_fn(|i| {
            if mask & (1 << i) == 0 { 1. } else { -1. }
        }));
    }
    let mut seed = 13579u32;
    // Mixed ties and zeros. Draw endpoint pairs and sort along a
    // rotating axis, making at least one parallel edge constant.
    for k in 0..512 {
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) % 5) as f32 - 2.
        };
        let mut v = [0.; 8];
        let axis = 1 << (k % 3);
        for i in (0..8).filter(|i| i & axis == 0) {
            let a = next();
            let b = if i == 0 { a } else { next() };
            v[i] = a.min(b);
            v[i | axis] = a.max(b);
        }
        cells.push(v);
    }
    let decisions = cells.len();
    let mut seed = 13579u32;
    for _ in 0..2048 {
        let mut x = std::array::from_fn(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            f32::from_bits(0x00800000 + seed % 0x4e000000)
        });
        // Positive fields still exercise all product exponent differences.
        x[7] = 0.;
        cells.push(x);
    }
    for scale in [-126, -100, -20, 0, 20, 29] {
        let x = 2f32.powi(scale);
        for c in [x, x.next_up(), x.next_up().next_up()] {
            cells.push([x, c, x.next_up(), x.next_up(), 0., 0., 0., 0.]);
        }
    }
    let input = app::storage(&lab.device, "input cells", &cells);
    let output = app::storage(&lab.device, "cell checks", &vec![[0u32; 4]; cells.len()]);
    let mut e = lab.device.create_command_encoder(&Default::default());
    app::Kernel::new(&lab.device, &module, "topology", None)
        .bind(&[(0, &input), (1, &output)])
        .encode(&mut e, (cells.len() as u32).div_ceil(64));
    let words = app::finish(&lab.device, &lab.queue, e, &[&output]);
    let mut verified = 0;
    let mut binary = 0;
    for (index, (&v, row)) in cells.iter().zip(words.as_chunks::<4>().0).enumerate() {
        let v = v.map(f64::from);
        let a = (v[0] * v[1]).abs();
        let b = (v[2] * v[3]).abs();
        assert_eq!(
            row[3],
            if a < b {
                0
            } else if a == b {
                1
            } else {
                2
            },
            "product {index}"
        );
        if index >= decisions {
            continue;
        }
        let mut arcs = vec![];
        let mut singular = false;
        for ids in [
            [0, 1, 3, 2],
            [4, 5, 7, 6],
            [0, 2, 6, 4],
            [1, 3, 7, 5],
            [0, 4, 5, 1],
            [2, 6, 7, 3],
        ] {
            let mut hits = vec![];
            for i in 0..4 {
                let (a, b) = (ids[i], ids[(i + 1) % 4]);
                if (v[a] < 0.) != (v[b] < 0.) {
                    hits.push((a.min(b), a.max(b)));
                }
            }
            if hits.len() == 4 {
                let [a, b, c, d] = ids.map(|i| v[i]);
                if a * c == b * d {
                    singular = true;
                }
                if a * c < b * d {
                    hits.rotate_left(1);
                }
            }
            arcs.extend(hits.as_chunks::<2>().0.iter().copied());
        }
        if singular {
            assert_eq!(row[0], S::Singular as u32);
            continue;
        }
        assert_eq!(row[1].count_ones() as usize, arcs.len());
        let mut rings = 0;
        while let Some([first, mut at]) = arcs.pop() {
            rings += 1;
            while at != first {
                let next = arcs.iter().position(|a| a.contains(&at)).unwrap();
                let [a, b] = arcs.swap_remove(next);
                at = if a == at { b } else { a };
            }
        }
        assert_eq!(row[2], rings, "{index}");
        if (512..768).contains(&index) {
            // Every nonsingular binary mask is monotone along some
            // axis or has exactly two opposite minority corners.
            assert_eq!(row[0], 0, "binary mask {}", index - 512);
            binary += 1;
        }
        // Independently find a separating plane by enumerating every
        // open interval between consecutive edge roots and each root.
        // Equal rational roots round alike here. For a boundary
        // tie compare using the root itself, not re-evaluation.
        let certified = (0..3).any(|k| {
            let axis = 1 << k;
            let mut roots = vec![0., 1.];
            let lines = (0..8)
                .filter(|i| i & axis == 0)
                .map(|i| {
                    let (a, b) = (v[i], v[i | axis]);
                    if (a < 0.) != (b < 0.) {
                        roots.push(a / (a - b));
                    }
                    (a, b)
                })
                .collect::<Vec<_>>();
            roots.sort_by(f64::total_cmp);
            if lines.iter().all(|&(a, b)| a >= b) || lines.iter().all(|&(a, b)| a <= b) {
                return true;
            }
            roots
                .iter()
                .copied()
                .chain(roots.windows(2).map(|ab| (ab[0] + ab[1]) * 0.5))
                .any(|t| {
                    let negative = lines
                        .iter()
                        .filter(|&&(a, b)| {
                            if (a < 0.) == (b < 0.) {
                                a < 0.
                            } else if a < 0. {
                                t < a / (a - b)
                            } else {
                                t > a / (a - b)
                            }
                        })
                        .count();
                    negative == 0 || negative == 4
                })
        });
        let pole = (0..8).any(|i| {
            (0..8).all(|j| {
                (v[j] < 0.)
                    == if j == i || j == 7 - i {
                        v[i] < 0.
                    } else {
                        v[i] >= 0.
                    }
            })
        });
        let certified = certified || ((512..768).contains(&index) && pole);
        assert_eq!(
            row[0],
            if certified { 0 } else { S::Uncertain as u32 },
            "cell {index}"
        );
        verified += u32::from(index < 512 && row[0] == 0);
    }
    eprintln!("{verified} cell topology certificates of 512 trials");
    assert_eq!(verified, 336);
    assert_eq!(binary, 136);
}

#[test]
fn reject_impossible_field_reports() {
    let row = [12u32, 1, 2, 8, 125, 8, 0, 0, 4, 4, u32::MAX, 1, 1, 1, 1, 0];
    let decode = |r: &[u32; 16]| FieldReport::from_bytes(bytemuck::cast_slice(r));
    assert!(decode(&row).is_some());
    for (i, x) in [
        (0, 63),
        (1, 0),
        (2, 3),
        (3, 2),
        (5, 0),
        (8, 3),
        (9, 5),
        (10, 0),
        (11, 0),
        (12, 0),
        (13, 0),
        (14, 0),
        (15, 126),
    ] {
        let mut bad = row;
        bad[i] = x;
        assert!(decode(&bad).is_none(), "{i}");
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn uncertain_interior_and_nonzero_isovalue() {
    let lab = Lab::new();
    let g = SampleGrid {
        isovalue: 10.,
        padding: 2,
        ..SampleGrid::dense([6; 3], [0.; 3], 1.)
    };
    let samples = values(g, |p| {
        if p == [2.; 3] {
            8.
        } else if p == [3.; 3] {
            7.5
        } else {
            11.
        }
    });
    let jobs = [
        FieldJob::new(g, SN),
        FieldJob::new(g, MC),
        FieldJob::new(
            SampleGrid {
                isovalue: 7.75,
                ..g
            },
            MC,
        ),
    ];
    let result = lab.run(&samples, &jobs, 128);
    for s in &result[..2] {
        assert_eq!(s.report.status, S::Uncertain);
        assert_eq!(s.report.first, Some(86));
    }
    assert_eq!(result[2].report.status, S::Valid);
    assert_eq!(result[2].report.faces, 8);
    let mut missing = samples.clone();
    missing[43] = 10.;
    let failure = lab.run(&missing, &jobs[..1], 128);
    assert_eq!(failure[0].report.status, S::Clipped);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn short_field_bindings_do_not_write_neighbors() {
    use workgroup::config::WorkgroupConfig;
    let lab = Lab::new();
    let d = &lab.device;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_extract.wgsl")).into(),
        ),
    });
    let grid = SampleGrid::dense([3; 3], [2.; 3], 1.);
    let data = values(grid, |p| if p == [3.; 3] { -1. } else { 1. });
    let inputs = app::storage(d, "values", &data);
    let jobs = app::storage(d, "jobs", &[FieldJob::new(grid, MC).words(16, 27); 2]);
    const MARK: u32 = 0x7fffffff;
    for (words, rows, reports) in [(64, 1, 2), (64, 2, 1), (1, 2, 2)] {
        let kernel = app::Kernel::new(
            d,
            &module,
            "prepared_extract",
            Some(WorkgroupConfig::linear(64).with_scratch_words(words)),
        );
        let init = |n| app::storage(d, "sentinel", &vec![MARK; n]);
        let output = init(16 * reports);
        let counts = init(2 * rows);
        let points = init(128);
        let faces = init(96);
        let scratch = init(108);
        let mut e = d.create_command_encoder(&Default::default());
        kernel
            .bind(&[
                (0, &jobs),
                (1, &inputs),
                (2, &scratch),
                (3, &points),
                (4, &faces),
                (5, &counts),
                (6, &output),
            ])
            .encode(&mut e, 2);
        let raw = app::finish(d, &lab.queue, e, &[&output, &counts, &points, &faces]);
        let (r, other) = raw.split_at(16 * reports);
        let (sizes, geo) = other.split_at(2 * rows);
        let (positions, indices) = geo.split_at(128);
        for (i, row) in r.as_chunks::<16>().0.iter().enumerate() {
            let result = FieldReport::from_bytes(bytemuck::cast_slice(row)).unwrap();
            assert_eq!(
                result.status,
                if words == 64 && i == 0 {
                    S::Indexed
                } else {
                    S::Resource
                }
            );
            assert_eq!(result.first, None);
        }
        if words == 64 {
            assert_eq!(sizes[..2], [6, 8]);
        } else {
            assert!(sizes.iter().all(|&n| n == 0));
        }
        if rows == 2 {
            assert_eq!(sizes[2..], [0, 0]);
        }
        assert!(
            positions[64..]
                .iter()
                .chain(&indices[48..])
                .all(|&v| v == MARK)
        );
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn all_body_diagonals_and_cavity_tunnels() {
    let lab = Lab::new();
    let g = SampleGrid {
        row: 7,
        layer: 31,
        ..SampleGrid::dense([4; 3], [0.; 3], 1.)
    };
    let mut data = vec![];
    let mut jobs = vec![];
    let mut expected = vec![];
    for diagonal in 0..4 {
        for n in [2., 4.] {
            for sign in [1., -1.] {
                let desc = SampleGrid {
                    offset: data.len() as u32,
                    ..g
                };
                data.extend(values(g, |v| {
                    if v.iter().any(|&t| t == 0. || t == 3.) {
                        return 1.;
                    }
                    let index = v
                        .iter()
                        .enumerate()
                        .map(|(i, &t)| ((t == 2.) as usize) << i)
                        .sum::<usize>();
                    sign * if index == diagonal || index == 7 - diagonal {
                        -n
                    } else {
                        1.
                    }
                }));
                jobs.push(FieldJob::new(desc, MC));
                expected.push((
                    if sign > 0. && n < 3. { 2 } else { 1 },
                    u32::from(sign < 0. && n > 3.),
                    u32::from(n > 3.),
                ));
            }
        }
    }
    for (s, exp) in lab.run(&data, &jobs, 256).iter().zip(expected) {
        assert_eq!(s.report.status, S::Valid, "{:?}", s.report);
        assert_eq!((s.report.components, s.genus, s.report.tunnels), exp);
    }
    // Two supported normal numbers whose difference is subnormal.
    let tiny = SampleGrid {
        isovalue: f32::MIN_POSITIVE,
        ..g
    };
    let inputs = values(tiny, |p| {
        if p == [1.; 3] {
            f32::MIN_POSITIVE.next_up()
        } else {
            1.
        }
    });
    assert_eq!(
        lab.run(&inputs, &[FieldJob::new(tiny, MC)], 8)[0]
            .report
            .status,
        S::BadSample
    );
}

#[test]
#[ignore = "requires a GPU adapter"]
fn lower_step_limit_at_origin() {
    let lab = Lab::new();
    let lower = 2f32.powi(-30);
    let jobs = [lower.next_down(), lower, lower.next_up()]
        .map(|step| FieldJob::new(SampleGrid::dense([3; 3], [0.; 3], step), MC));
    let result = lab.run(&[1.; 27], &jobs, 8);
    assert_eq!(result[0].report.status, S::InvalidGrid);
    assert!(result[1..].iter().all(|s| s.report.status == S::Valid));
}

#[test]
#[ignore = "size probe, requires a GPU adapter and MOPMESH_BENCH=1"]
fn workgroup_build_limits() {
    use mopmesh::workgroup::{BuildReport, Counts, MeshInput, gpu::TriangleBuilder};
    use std::time::Instant;
    if std::env::var_os("MOPMESH_BENCH").is_none() {
        return;
    }
    let lab = Lab::new();
    let (d, q) = (&lab.device, &lab.queue);
    let builder = TriangleBuilder::new(d, 64).unwrap();
    // Periodic, consistently oriented connectivity. No geometry or
    // field generation in this control for the cost of the builder.
    for n in [32u32, 64, 128, 256] {
        let m = n / 2;
        let mut faces = Vec::new();
        let v = |x: u32, y: u32| x % n + n * (y % m);
        for y in 0..m {
            for x in 0..n {
                let (a, b, c, d) = (v(x, y), v(x + 1, y), v(x, y + 1), v(x + 1, y + 1));
                faces.extend([[a, b, c], [c, b, d]]);
            }
        }
        let counts = Counts {
            vertices: n * m,
            edges: 3 * n * m,
            faces: 2 * n * m,
        };
        let empty = Batch::build(&[MeshInput::new(0, &[]).with_spare(counts)]).unwrap();
        let sizes = app::storage(d, "torus counts", &[counts.vertices, counts.faces]);
        let triangles = app::storage(d, "torus indices", &faces);
        let mut times = vec![];
        for run in 0..=21 {
            let gpu = lab.runtime.upload(&empty).unwrap();
            let build = builder.for_batch(&gpu, &sizes, &triangles).unwrap();
            let mut e = d.create_command_encoder(&Default::default());
            let start = Instant::now();
            build.encode(&mut e);
            let words = app::finish(d, q, e, &[build.reports()]);
            let ms = start.elapsed().as_secs_f64() * 1000.;
            assert!(
                matches!(BuildReport::from_words(&words),Some(BuildReport::Built{counts:c,..})if c==counts)
            );
            if run > 0 {
                times.push(ms);
            } else {
                let e = d.create_command_encoder(&Default::default());
                let batch = Batch::from_words(app::finish(d, q, e, &[gpu.mesh()])).unwrap();
                let view = batch.mesh(0).unwrap();
                let t = view.surface_topology().unwrap();
                assert_eq!(
                    (t.components(), t.total_genus(), t.boundary_loops()),
                    (1, 1, 0)
                );
                for (i, &f) in faces.iter().enumerate() {
                    assert_eq!(view.face_vertices(i as u32).unwrap(), f);
                }
            }
        }
        times.sort_by(f64::total_cmp);
        eprintln!("builder {} {:.4} {:.4}", counts.faces, times[10], times[19]);
    }
    // Hold grid memory constant and increase the surface within it.
    let g = SampleGrid::dense([64; 3], [1.; 3], 0.125);
    let n = g.samples().unwrap();
    assert_eq!(n, SampleGrid::MAX_SAMPLES);
    let mut largest = 0;
    for method in [SN, MC] {
        for radius in [8., 16., 24., 30.] {
            let samples = values(g, |p| distance(p, [4.9375; 3]) - radius * g.step);
            let job = FieldJob::new(g, method);
            let input = app::storage(d, "full grid", &samples);
            let mut e = d.create_command_encoder(&Default::default());
            let size = lab
                .runtime
                .extract(&input, &[job], 1)
                .unwrap()
                .encode(&mut e);
            let raw = app::finish(d, q, e, &[size.reports()]);
            let requested = FieldReport::from_bytes(bytemuck::cast_slice(&raw)).unwrap();
            assert_eq!(requested.status, S::Capacity, "{requested:?}");
            let cap = requested.required_capacity().unwrap();
            if cap > FieldJob::MAX_FACES {
                eprintln!("grid {method:?} {radius} requested {cap} beyond face limit");
                continue;
            }
            for retry in [false, true] {
                let mut e = d.create_command_encoder(&Default::default());
                let start = Instant::now();
                let pass = if retry {
                    lab.runtime
                        .extract_with_budget(&input, &[job], cap, 32768, 1048576)
                } else {
                    lab.runtime.extract(&input, &[job], cap)
                };
                let out = pass.unwrap().encode(&mut e);
                let raw = app::finish(d, q, e, &[out.reports()]);
                let ms = start.elapsed().as_secs_f64() * 1000.;
                let r = FieldReport::from_bytes(bytemuck::cast_slice(&raw)).unwrap();
                let size = peak_bytes(out.batch().layout(), n, cap);
                eprintln!(
                    "grid {method:?} {radius} faces={} peak={size} full_ms={ms:.3} status={:?} build={} solid={}",
                    r.faces, r.status, r.build, r.solid
                );
                let e = d.create_command_encoder(&Default::default());
                let batch = Batch::from_words(app::finish(d, q, e, &[out.batch().mesh()])).unwrap();
                let layout = batch.layout().meshes()[0];
                if r.status == S::Valid {
                    assert_eq!(layout.face_count, cap);
                    let view = batch.mesh(0).unwrap();
                    let t = view.surface_topology().unwrap();
                    assert_eq!(
                        (t.components(), t.total_genus(), t.boundary_loops()),
                        (1, 0, 0)
                    );
                    largest = largest.max(r.faces);
                    break;
                } else {
                    assert_eq!((layout.face_count, layout.vertex_count), (0, 0));
                    assert!(r.validation_budget_exhausted(), "{r:?}");
                    assert_eq!(r.build, 1);
                    assert!(!retry);
                }
            }
        }
    }
    assert!(largest >= 10_000);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn retry_exhausted_field_validation() {
    let lab = Lab::new();
    let g = SampleGrid::dense([9; 3], [2.; 3], 0.5);
    let values = values(g, |p| distance(p, [4.; 3]) - 1.25);
    let buffer = app::storage(&lab.device, "immutable samples", &values);
    let jobs = [FieldJob::new(g, MC)];
    let mut e = lab.device.create_command_encoder(&Default::default());
    let first = lab
        .runtime
        .extract_with_budget(&buffer, &jobs, 768, 0, 0)
        .unwrap()
        .encode(&mut e);
    let second = lab
        .runtime
        .extract_with_budget(&buffer, &jobs, 768, 8192, 262144)
        .unwrap()
        .encode(&mut e);
    let (meshes, raw) = lab.read(
        e,
        &second,
        &jobs,
        &[first.reports(), first.batch().mesh(), &buffer],
    );
    let failed = FieldReport::from_bytes(bytemuck::cast_slice(&raw[..16])).unwrap();
    assert!(failed.validation_budget_exhausted());
    assert_eq!(failed.build, 1);
    let (old, input) = raw[16..].split_at(first.batch().mesh().size() as usize / 4);
    let batch = Batch::from_words(old.to_vec()).unwrap();
    assert_eq!(batch.layout().meshes()[0].face_count, 0);
    assert_eq!(input, bytemuck::cast_slice::<f32, u32>(&values));
    assert_eq!(meshes[0].report.status, S::Valid);
}

#[cfg(feature = "workgroup-bench")]
#[test]
#[ignore = "strict Metal, set MOPMESH_WIDTHS to timed repetitions"]
fn validation_widths() {
    use mopmesh::workgroup::gpu::benchmark;
    let Ok(repeats) = std::env::var("MOPMESH_WIDTHS") else {
        return;
    };
    let repeats = repeats.parse::<usize>().unwrap();
    let reverse = std::env::var_os("MOPMESH_REVERSE").is_some();
    let mut lab = Lab::new();
    let mut modes = vec![(0, lab.runtime.clone())];
    for width in [64, 128, 256] {
        modes.push((
            width,
            benchmark::validation(&lab.device, [width; 2]).unwrap(),
        ));
    }
    // Include loose reservations and vary the number of concurrent meshes.
    for (size, radius, count) in [
        (3, 0.75, 64),
        (5, 1.25, 6),
        (5, 1.25, 7),
        (5, 1.25, 64),
        (9, 2.25, 1),
        (9, 2.25, 6),
        (9, 2.25, 7),
        (9, 2.25, 64),
        (17, 5.25, 1),
        (17, 5.25, 6),
        (17, 5.25, 7),
        (17, 5.25, 64),
    ] {
        let g = SampleGrid::dense([size; 3], [2.; 3], 1.);
        let samples = values(g, |p| distance(p, [2. + (size / 2) as f32; 3]) - radius);
        let jobs = vec![FieldJob::new(g, MC); count];
        let capacity = if size > 9 { 2048 } else { 512 };
        let mut reference = None;
        modes.sort_by_key(|(width, _)| *width);
        for round in 0..=repeats {
            for (width, runtime) in &modes {
                lab.runtime = runtime.clone();
                let start = std::time::Instant::now();
                let results = lab.run(&samples, &jobs, capacity);
                let ms = start.elapsed().as_secs_f64() * 1000.;
                let (report, vertices, faces) = reference.get_or_insert_with(|| {
                    let s = &results[0];
                    (s.report, s.vertices.clone(), s.faces.clone())
                });
                for s in &results {
                    assert_eq!(s.report.status, S::Valid);
                    assert_eq!(s.report, *report);
                    assert_eq!(s.vertices, *vertices);
                    assert_eq!(s.faces, *faces);
                }
                eprintln!(
                    "FIELD_WIDTH,{size},{count},{round},{width},{},{ms:.5}",
                    faces.len()
                );
            }
            if round != 0 {
                modes.rotate_left(1);
            } else if reverse {
                modes.reverse();
            }
        }
    }
}
