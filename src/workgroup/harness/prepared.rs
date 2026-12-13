//! End-to-end preparation and controlled one-mesh layout/order comparisons.
//! See docs/prepared_benchmark.md for fixtures, limitations and results.
use super::{WorkgroupConstants, tests::link_test_shader, timing::PassTimer};
use crate::{
    compute,
    test_support::read_buffer,
    workgroup::{
        Batch, MeshInput, PointJob, PreparedReport, QueryHit, QueryStatus,
        gpu::{Preparation, PreparedStorage},
    },
};
use std::collections::HashMap;
use wgpu::{Buffer, BufferUsages as Usage, util::DeviceExt};
use workgroup::config::WorkgroupConfig;

const LANES: u32 = 64;
const REPEATS: usize = 11;
const WARMUP: usize = 3;

struct Bench {
    device: wgpu::Device,
    queue: wgpu::Queue,
    timer: PassTimer,
    kernels: HashMap<&'static str, wgpu::ComputePipeline>,
}
struct Step {
    name: &'static str,
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    groups: u32,
}
impl Step {
    fn run(&self, e: &mut wgpu::CommandEncoder) {
        compute::dispatch(e, self.name, &self.pipeline, &self.group, self.groups);
    }
}
impl Bench {
    fn new() -> Self {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
        let info = adapter.get_info();
        println!(
            "{} {:?} GPU span in microseconds. First submission and warm median of {REPEATS}",
            info.name, info.backend
        );
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::TIMESTAMP_QUERY,
            ..Default::default()
        }))
        .unwrap();
        let timer = PassTimer::new(&device, &queue);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("prepared benchmark"),
            source: wgpu::ShaderSource::Wgsl(link_test_shader("flat_prepared_bench").into()),
        });
        let constants =
            WorkgroupConstants::new(WorkgroupConfig::linear(LANES).with_scratch_words(LANES));
        let kernels = [
            "capture_rows",
            "capture_ids",
            "sort_faces",
            "sort_queries",
            "make_items",
            "make_plan",
            "fit",
            "leaf_queries",
            "closest",
            "column",
        ]
        .into_iter()
        .map(|name| {
            let values = constants.as_wgpu();
            let options = crate::geometry_pipeline_options(&values);
            assert!(options.metal_strict_math);
            (
                name,
                compute::compute_pipeline_with(&device, name, &shader, name, None, options),
            )
        })
        .collect();
        Self {
            device,
            queue,
            timer,
            kernels,
        }
    }
    fn upload<T: bytemuck::Pod>(&self, v: &[T]) -> Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("fixture"),
                contents: bytemuck::cast_slice(v),
                usage: Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
            })
    }
    fn alloc(&self, bytes: u32) -> Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("prepared benchmark scratch"),
            size: bytes.into(),
            mapped_at_creation: false,
            usage: Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
        })
    }
    fn read(&self, b: &Buffer) -> Vec<u32> {
        read_buffer(&self.device, &self.queue, b)
    }
    fn step(&self, name: &'static str, groups: u32, buffers: &[(u32, &Buffer)]) -> Step {
        let pipeline = self.kernels[name].clone();
        let group = compute::bind_buffers_at(
            &self.device,
            name,
            &pipeline.get_bind_group_layout(0),
            buffers,
        );
        Step {
            name,
            pipeline,
            group,
            groups,
        }
    }
    fn time(&self, label: &str, f: impl Fn(&mut wgpu::CommandEncoder)) -> f64 {
        let mut samples = Vec::new();
        let mut sums = Vec::new();
        let mut passes = 0;
        for _ in 0..WARMUP + REPEATS {
            let t = self.timer.sample(&self.device, &self.queue, &f);
            samples.push(t.span.as_secs_f64() * 1e6);
            sums.push(t.gpu.as_secs_f64() * 1e6);
            passes = t.passes;
        }
        let cold = samples[0];
        sums[WARMUP..].sort_by(f64::total_cmp);
        let sum = sums[WARMUP + REPEATS / 2];
        let warm = &mut samples[WARMUP..];
        warm.sort_by(f64::total_cmp);
        let us = warm[REPEATS / 2];
        assert!(us > 0., "missing timing {label}");
        println!(
            "{label},passes={passes},first={cold:.3},median={us:.3},pass_sum={sum:.3},min={:.3},max={:.3}",
            warm[0],
            warm[REPEATS - 1]
        );
        us
    }
}

struct Fixture {
    side: u32,
    xyz: Vec<[f32; 4]>,
    faces: Vec<[u32; 3]>,
    queries: Vec<[f32; 4]>,
    inverse: Vec<u32>,
    columns: Vec<[u32; 3]>,
}
impl Fixture {
    fn new(side: u32, shuffled: bool) -> Self {
        let n = 2 * side * side;
        assert!(n.is_power_of_two() && (2..=4096).contains(&n));
        let mut xyz = Vec::new();
        let mut cells = Vec::new();
        for j in 0..=side {
            for i in 0..=side {
                let z = ((i * 5 + j * 3) % 17) as f32 / 32.;
                xyz.push([i as f32, j as f32, z, 1.]);
                if i < side && j < side {
                    let a = i + j * (side + 1);
                    let b = a + side + 1;
                    cells.extend([[a, a + 1, b], [b, a + 1, b + 1]]);
                }
            }
        }
        let mut faces = Vec::new();
        let mut local = vec![0u32; n as usize];
        for i in 0..n {
            let cell = if shuffled { (i * 1301 + 67) % n } else { i };
            faces.push(cells[cell as usize]);
            local[cell as usize] = i;
        }
        let mut queries = Vec::new();
        let mut inverse = vec![0; n as usize];
        let mut columns = Vec::new();
        for i in 0..n {
            let cell = (i * 853 + 139) % n;
            let id = local[cell as usize];
            let other = local[(cell ^ 1) as usize];
            inverse[id as usize] = i;
            columns.push([id.min(other), id.max(other), id]);
            let [a, b, c] = cells[cell as usize].map(|v| xyz[v as usize]);
            let mut p: [f32; 4] = std::array::from_fn(|k| 0.5 * a[k] + 0.25 * (b[k] + c[k]));
            // Cell interior and off the shared edge for both halves.
            if cell % 2 == 1 {
                p = std::array::from_fn(|k| 0.25 * (a[k] + b[k]) + 0.5 * c[k]);
            }
            p[2] += 0.5;
            queries.push(p);
        }
        Self {
            side,
            xyz,
            faces,
            queries,
            inverse,
            columns,
        }
    }
}

fn total(s: PreparedStorage) -> u64 {
    s.triangles
        + s.captures
        + s.descriptors
        + s.features
        + s.items
        + s.branches
        + s.nodes
        + s.reservations
}

// Validate the public API independently before using its results as
// the oracle for the experimental storage and traversal kernels.
struct Trial {
    batch: crate::workgroup::gpu::GpuBatch,
    original: Buffer,
    reference: Vec<[u32; 2]>,
    moved: Vec<[f32; 4]>,
    new_hits: Vec<[u32; 2]>,
}
fn production(b: &Bench, f: &Fixture) -> Trial {
    let n = f.faces.len() as u32;
    let batch = Batch::build(&[MeshInput::new(f.xyz.len() as u32, &f.faces)])
        .unwrap()
        .upload(&b.device)
        .unwrap();
    let original = b.upload(&f.xyz);
    let p = batch.positions(&original).unwrap();
    let mut e = b.device.create_command_encoder(&Default::default());
    p.mark_written(&mut e);
    b.queue.submit([e.finish()]).unwrap();
    let plan = Preparation::new(n);
    let mut scan_cost = 0.;
    let mut reference = Vec::new();
    let mut moved = f.queries.clone();
    let mut new_hits = Vec::new();
    for (name, options) in [
        ("scan", plan),
        ("features", plan.with_features()),
        ("both", plan.with_index().with_features()),
        ("refit", plan.with_refit()),
        ("index", plan.with_index()),
    ] {
        println!(
            "storage,{name},bytes={}",
            total(options.storage(batch.layout()))
        );
        let prepared = batch.prepare_surface(&p, options).unwrap();
        let capture = b.time(&format!("prepare/{name}"), |e| prepared.encode(e));
        if name == "scan" {
            scan_cost = capture;
        }
        let report =
            PreparedReport::from_bytes(bytemuck::cast_slice(&b.read(prepared.descriptors())))
                .unwrap();
        assert_eq!(report.status, QueryStatus::Hit);
        assert_eq!(report.refitted, name == "refit");
        if name != "index" {
            continue;
        }
        let jobs = b.upload(
            &f.queries
                .iter()
                .map(|p| PointJob::new(0, report.epoch, [p[0], p[1], p[2]]).words())
                .collect::<Vec<_>>(),
        );
        let decode = |buffer: &Buffer| {
            b.read(buffer)
                .as_chunks::<12>()
                .0
                .iter()
                .map(|row| {
                    let h = QueryHit::from_bytes(bytemuck::cast_slice(row)).unwrap();
                    assert_eq!(h.status, QueryStatus::Hit);
                    [h.face, h.distance_squared.to_bits()]
                })
                .collect::<Vec<_>>()
        };
        // Dispatch latency and occupancy depend on the actual batch size.
        for count in [1, 8, 32, 64, 128, 256, 512, 1024, 2048, 4096] {
            if count > n {
                break;
            }
            let scan = prepared.nearest_scan(&jobs, count).unwrap();
            let tree = prepared.nearest(&jobs, count).unwrap();
            let full = b.time(&format!("sweep/{count}/scan"), |e| scan.encode(e));
            let accelerated = b.time(&format!("sweep/{count}/index"), |e| tree.encode(e));
            reference = decode(scan.reports());
            assert_eq!(reference.len(), count as usize);
            assert_eq!(reference, decode(tree.reports()));
            if full > accelerated {
                let batches = ((capture - scan_cost) / (full - accelerated))
                    .ceil()
                    .max(1.);
                println!("reuse/{count},batches={batches:.0}");
            }
        }
        for (q, old) in moved.iter_mut().zip(&reference) {
            q[0] += 0.25;
            q[3] = old[0] as f32;
        }
        let new_jobs = b.upload(
            &moved
                .iter()
                .map(|p| PointJob::new(0, report.epoch, [p[0], p[1], p[2]]).words())
                .collect::<Vec<_>>(),
        );
        let check = prepared.nearest_scan(&new_jobs, n).unwrap();
        let mut e = b.device.create_command_encoder(&Default::default());
        check.encode(&mut e);
        b.queue.submit([e.finish()]).unwrap();
        new_hits = decode(check.reports());
        let changed = new_hits
            .iter()
            .zip(&reference)
            .filter(|(a, b)| a[0] != b[0])
            .count();
        if n >= 512 {
            assert!(changed > 0 && changed < reference.len());
        }
        println!("moved,changed={changed}");
    }
    Trial {
        batch,
        original,
        reference,
        moved,
        new_hits,
    }
}

fn permutation(b: &Bench, order: &Buffer, sorted: bool) {
    let mut keys = b.read(order);
    if sorted {
        assert!(keys.is_sorted());
    }
    for key in &mut keys {
        *key &= 4095;
    }
    keys.sort_unstable();
    assert!(keys.iter().copied().eq(0..keys.len() as u32));
}

fn experiment(b: &Bench, f: &Fixture) {
    let n = f.faces.len() as u32;
    let Trial {
        batch,
        original,
        reference,
        moved,
        new_hits,
    } = production(b, f);
    let motion = b.upload(&moved);
    let expanded = b.alloc(64 * n);
    let vertices = b.alloc(16 * f.xyz.len() as u32);
    let indexed = b.alloc(16 * n);
    let queries = b.upload(&f.queries);
    let capture_rows = b.step(
        "capture_rows",
        1,
        &[(0, batch.mesh()), (1, &original), (4, &expanded)],
    );
    let capture_ids = b.step(
        "capture_ids",
        1,
        &[
            (0, batch.mesh()),
            (1, &original),
            (2, &vertices),
            (3, &indexed),
        ],
    );
    b.time("layout/expanded", |e| capture_rows.run(e));
    b.time("layout/indexed", |e| capture_ids.run(e));
    assert!(
        b.read(&indexed)
            .as_chunks::<4>()
            .0
            .iter()
            .all(|v| v[3] == 1)
    );
    assert!(
        b.read(&expanded)
            .as_chunks::<16>()
            .0
            .iter()
            .all(|v| v[7] == 1)
    );
    println!(
        "snapshot,expanded={},indexed={}",
        expanded.size(),
        vertices.size() + indexed.size()
    );
    let identity = b.upload(&(0..n).collect::<Vec<_>>());
    let inverse = b.upload(&f.inverse);
    let keys = b.alloc(n * 4);
    let sorted_faces = b.alloc(n * 4);
    let sorted_queries = b.alloc(n * 4);
    let leaf_queries = b.alloc(n * 4);
    let side = b.upload(&[f.side]);
    let sort_faces = b.step(
        "sort_faces",
        1,
        &[(4, &expanded), (6, &keys), (7, &side), (8, &sorted_faces)],
    );
    let sort_queries = b.step(
        "sort_queries",
        1,
        &[(5, &queries), (6, &keys), (7, &side), (8, &sorted_queries)],
    );
    b.time("order/morton", |e| sort_queries.run(e));
    permutation(b, &sorted_queries, true);
    let items = b.alloc(32 * n);
    let branches = b.alloc(16 * (n - 1));
    let nodes = b.alloc(64 * (n - 1));
    let output = b.alloc(16 * n);
    let plan = b.step("make_plan", 1, &[(10, &items), (11, &branches)]);
    let fit = (0..64u32)
        .map(|level| {
            b.step(
                "fit",
                1,
                &[
                    (7, &b.upload(&[level])),
                    (10, &items),
                    (12, &branches),
                    (13, &nodes),
                ],
            )
        })
        .collect::<Vec<_>>();
    let map = b.step(
        "leaf_queries",
        1,
        &[(8, &leaf_queries), (10, &items), (15, &inverse)],
    );
    let mut column_reference = None;
    for (tree, faces, radix) in [
        ("face", &identity, false),
        ("sorted", &sorted_faces, false),
        ("lbvh", &sorted_faces, true),
    ] {
        let make = b.step(
            "make_items",
            1,
            &[
                (4, &expanded),
                (7, &b.upload(&[u32::from(radix)])),
                (8, faces),
                (9, &items),
            ],
        );
        let levels = if radix { 64 } else { n.ilog2() as usize };
        b.time(&format!("build/{tree}"), |e| {
            if tree != "face" {
                sort_faces.run(e);
            }
            make.run(e);
            plan.run(e);
            for step in &fit[..levels] {
                step.run(e);
            }
        });
        permutation(b, faces, tree != "face");
        b.time(&format!("order/{tree}/leaf"), |e| map.run(e));
        permutation(b, &leaf_queries, false);
        for (variant, flag) in [("plain", 0u32), ("hint", 2u32)] {
            let step = b.step(
                "closest",
                n.div_ceil(LANES),
                &[
                    (2, &vertices),
                    (3, &indexed),
                    (4, &expanded),
                    (5, &motion),
                    (7, &b.upload(&[flag])),
                    (8, &identity),
                    (13, &nodes),
                    (14, &output),
                ],
            );
            b.queue.write_buffer(
                &output,
                0,
                bytemuck::cast_slice(&vec![u32::MAX; 4 * n as usize]),
            );
            b.time(&format!("motion/{tree}/{variant}"), |e| step.run(e));
            let mut tests = 0u64;
            let mut visits = 0u64;
            for (i, row) in b.read(&output).as_chunks::<4>().0.iter().enumerate() {
                assert_eq!(row[..2], new_hits[i], "{tree} {variant} moving point {i}");
                visits += u64::from(row[2]);
                tests += u64::from(row[3]);
            }
            println!("motion_counts/{tree}/{variant},visits={visits},tests={tests}");
        }
        for (ordering, order) in [
            ("input", &identity),
            ("morton", &sorted_queries),
            ("leaf", &leaf_queries),
        ] {
            for (layout, flag) in [("expanded", 0u32), ("indexed", 1u32)] {
                let param = b.upload(&[flag]);
                let buffers = [
                    (2, &vertices),
                    (3, &indexed),
                    (4, &expanded),
                    (5, &queries),
                    (7, &param),
                    (8, order),
                    (13, &nodes),
                    (14, &output),
                ];
                for name in ["closest", "column"] {
                    let query = b.step(name, n.div_ceil(LANES), &buffers);
                    let label = format!("{name}/{tree}/{ordering}/{layout}");
                    b.queue.write_buffer(
                        &output,
                        0,
                        bytemuck::cast_slice(&vec![u32::MAX; 4 * n as usize]),
                    );
                    b.time(&label, |e| query.run(e));
                    let words = b.read(&output);
                    let rows = words.as_chunks::<4>().0;
                    if name == "closest" {
                        let mut tests = 0u64;
                        let mut visits = 0u64;
                        for (i, &row) in rows.iter().enumerate() {
                            assert_eq!(row[..2], reference[i], "{label} job {i}");
                            visits += u64::from(row[2]);
                            tests += u64::from(row[3]);
                        }
                        if ordering == "input" && flag == 0 {
                            println!("counters/{tree},visits={visits},tests={tests}");
                        }
                    } else {
                        for (i, &row) in rows.iter().enumerate() {
                            assert_eq!(row[..3], f.columns[i], "{label} job {i}");
                            let z = f.queries[i][2] - 0.5;
                            assert!((f32::from_bits(row[3]) - (4. - z)).abs() < 1e-5);
                        }
                        if let Some(expected) = &column_reference {
                            assert_eq!(&words, expected, "{label}");
                        } else {
                            column_reference = Some(words);
                        }
                    }
                }
                // Both orders, with their preparation and scatter included.
                if layout == "expanded" && ordering != "input" {
                    let query = b.step("closest", n.div_ceil(LANES), &buffers);
                    b.time(&format!("fresh/{tree}/{ordering}"), |e| {
                        if ordering == "leaf" {
                            map.run(e);
                        } else {
                            sort_queries.run(e);
                        }
                        query.run(e);
                    });
                    for (i, row) in b.read(&output).as_chunks::<4>().0.iter().enumerate() {
                        assert_eq!(row[..2], reference[i]);
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "benchmark, requires timestamps and MOPMESH_BENCH=1"]
fn prepared_benchmark() {
    if std::env::var("MOPMESH_BENCH").as_deref() != Ok("1") {
        eprintln!("Skipping prepared benchmark. Set MOPMESH_BENCH=1 to run it.");
        return;
    }
    let bench = Bench::new();
    for side in [2, 4, 8] {
        println!("fixture,side={side},shuffled=false");
        production(&bench, &Fixture::new(side, false));
    }
    for (side, shuffle) in [(16, false), (32, false), (32, true)] {
        println!("fixture,side={side},shuffled={shuffle}");
        experiment(&bench, &Fixture::new(side, shuffle));
    }
}
