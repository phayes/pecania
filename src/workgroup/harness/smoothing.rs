//! Isolate uneven work across meshes and within a vertex fan. Time
//! the public prepared passes on the same snapshots used by the checks.
use super::query_tests::{cross, normalize_or_zero};
use super::timing::PassTimer;
use crate::test_support::{read_buffer, wait};
use crate::workgroup::{
    Batch, MeshInput, VertexReport,
    gpu::{DEFAULT_LANES, NormalsPass, PositionPass, Smoothing},
};
use std::f64::consts::TAU;
use wgpu::util::DeviceExt;

mod comparison;
mod normal_jobs;

type Point = [f64; 3];
type Row = [f32; 4];

#[derive(Clone, Copy)]
enum Shape {
    Torus(usize),
    Disc(usize),
    ShuffledDisc(usize),
    TiltedDisc(usize),
    OpenFan(usize),
}

// Dense allocations, no spare rows. On the torus every vertex has six
// neighbors. On a disc only the center has more than five neighbors.
impl Shape {
    fn append(self, copy: usize, positions: &mut Vec<Row>) -> Vec<[u32; 3]> {
        let mut faces = Vec::new();
        let w = (copy + 1) as f32;
        match self {
            Self::Torus(n) => {
                let id = |i: usize, j: usize| ((j % n) * n + i % n) as u32;
                for j in 0..n {
                    let (s, t) = (TAU * j as f64 / n as f64).sin_cos();
                    for i in 0..n {
                        let (y, x) = (TAU * i as f64 / n as f64).sin_cos();
                        let r = 2.5 + 0.75 * t;
                        positions.push([(x * r) as f32, (y * r) as f32, (0.75 * s) as f32, w]);
                        let [a, b, c, d] = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
                        faces.extend([[a, b, c], [a, c, d]]);
                    }
                }
            }
            Self::OpenFan(n) => {
                positions.push([0., 0., 0.25, w]);
                for i in 0..=n {
                    let (y, x) = (0.5 * TAU * i as f64 / n as f64).sin_cos();
                    positions.push([x as f32, y as f32, 0., w]);
                    if i > 0 {
                        faces.push([0, i as u32, i as u32 + 1]);
                    }
                }
            }
            Self::TiltedDisc(n) => {
                let first = positions.len();
                let mut tris = Self::Disc(n).append(copy, positions);
                for [x, y, z, _] in &mut positions[first..] {
                    *z += *x * 0.5 - *y * 0.25;
                }
                // Keep the center away from both lane zero and job zero.
                positions.swap(first, first + n);
                for v in tris.iter_mut().flatten() {
                    if *v == 0 {
                        *v = n as u32;
                    } else if *v == n as u32 {
                        *v = 0;
                    }
                }
                return tris;
            }
            Self::ShuffledDisc(n) => {
                let mut faces = Self::Disc(n).append(copy, positions);
                let mut seed = 0x1290bd3e_u32;
                for end in (1..faces.len()).rev() {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    faces.swap(end, seed as usize % (end + 1));
                }
                return faces;
            }
            Self::Disc(n) => {
                positions.push([0., 0., 0.25, w]);
                for ring in [1., 2.] {
                    for i in 0..n {
                        let (s, c) = (TAU * i as f64 / n as f64).sin_cos();
                        positions.push([(ring * c) as f32, (ring * s) as f32, 0., w]);
                    }
                }
                for i in 0..n {
                    let [a, b] = [(i + 1) as u32, ((i + 1) % n + 1) as u32];
                    let (c, d) = (b + n as u32, a + n as u32);
                    faces.extend([[0, a, b], [a, d, c], [a, c, b]]);
                }
            }
        }
        faces
    }
}

fn cases() -> Vec<(&'static str, Vec<Shape>, bool)> {
    use Shape::{Disc, Torus};
    let mut rest = vec![Torus(6); 60];
    rest.extend([Torus(10); 3]);
    let mut skew = rest.clone();
    skew.push(Torus(118));
    vec![
        ("even", vec![Torus(16); 64], false),
        ("skew", skew, false),
        ("largest", vec![Torus(118)], false),
        ("rest", rest, false),
        ("one", vec![Torus(128)], false),
        ("pole256", vec![Disc(256); 16], false),
        ("pinned256", vec![Disc(256); 16], true),
        ("pole4096", vec![Disc(4096)], false),
        ("pinned4096", vec![Disc(4096)], true),
    ]
}

fn minus(a: Point, b: Point) -> Point {
    std::array::from_fn(|i| a[i] - b[i])
}

fn distance(a: Point, b: Point) -> f64 {
    minus(a, b).iter().map(|v| v * v).sum::<f64>().sqrt()
}

fn xyz(p: Row) -> Point {
    [p[0], p[1], p[2]].map(f64::from)
}

struct Case {
    batch: Batch,
    initial: Vec<Row>,
    locks: Vec<u32>,
    first: Vec<Point>,
    second: Vec<Point>,
    normals: Vec<Point>,
    largest: usize,
    max_degree: usize,
    free: usize,
    smooth_visits: usize,
    normal_visits: usize,
}

impl Case {
    fn new(shapes: &[Shape], pin: bool) -> Self {
        let mut initial = Vec::new();
        let mut counts = Vec::new();
        let mut locks = Vec::new();
        let mut triangles = Vec::new();
        for (copy, shape) in shapes.iter().enumerate() {
            let base = initial.len();
            triangles.push(shape.append(copy, &mut initial));
            counts.push(initial.len() - base);
            locks.resize(initial.len(), 0u32);
            if pin {
                assert!(matches!(shape, Shape::Disc(_)));
                locks[base] = 1;
            }
        }
        let inputs = counts
            .iter()
            .zip(&triangles)
            .map(|(&n, f)| MeshInput::new(n as u32, f))
            .collect::<Vec<_>>();
        let batch = Batch::build(&inputs).unwrap();
        let mut base = 0usize;
        for (mesh, n) in batch.layout().meshes().iter().zip(counts) {
            assert_eq!(mesh.vertex_base as usize, base);
            base += n;
        }
        assert_eq!(base, initial.len());
        let largest = triangles.iter().map(Vec::len).max().unwrap();

        // Reconstruct neighbors independently of the GPU topology.
        // For a valid fan, an interior vertex has one face per neighbor.
        let mut neighbors = vec![Vec::new(); initial.len()];
        let mut incident = vec![0; initial.len()];
        let mut faces = Vec::new();
        for (mesh, triangles) in batch.layout().meshes().iter().zip(triangles) {
            for face in triangles {
                let tri = face.map(|v| (mesh.vertex_base + v) as usize);
                faces.push(tri);
                for i in 0..3 {
                    let v = tri[i];
                    neighbors[v].extend([tri[(i + 1) % 3], tri[(i + 2) % 3]]);
                    incident[v] += 1;
                }
            }
        }
        for list in &mut neighbors {
            list.sort_unstable();
            list.dedup();
        }
        let max_degree = neighbors.iter().map(Vec::len).max().unwrap();
        let normal_visits = neighbors.iter().map(Vec::len).sum();
        let movable =
            |v: usize| locks[v] == 0 && incident[v] != 0 && incident[v] == neighbors[v].len();
        let free = (0..initial.len()).filter(|&v| movable(v)).count();
        let smooth_visits = (0..initial.len())
            .filter(|&v| movable(v))
            .map(|v| neighbors[v].len())
            .sum();
        let step = |source: &[Point]| {
            neighbors
                .iter()
                .enumerate()
                .map(|(v, ns)| {
                    if !movable(v) {
                        return source[v];
                    }
                    std::array::from_fn(|i| {
                        let sum = ns.iter().map(|&u| source[u][i]).sum::<f64>();
                        (source[v][i] + sum / ns.len() as f64) * 0.5
                    })
                })
                .collect::<Vec<Point>>()
        };
        let first = step(&initial.iter().copied().map(xyz).collect::<Vec<_>>());
        let second = step(&first);
        let mut normals = vec![[0.; 3]; initial.len()];
        for tri in faces {
            let [a, b, c] = tri.map(|i| second[i]);
            let area = cross(minus(b, a), minus(c, a));
            for v in tri {
                for (sum, value) in normals[v].iter_mut().zip(area) {
                    *sum += value;
                }
            }
        }
        normals.iter_mut().for_each(|n| *n = normalize_or_zero(*n));
        Self {
            batch,
            initial,
            locks,
            first,
            second,
            normals,
            largest,
            max_degree,
            free,
            smooth_visits,
            normal_visits,
        }
    }
}

#[test]
fn workload_pairs_isolate_imbalance() {
    for (name, shapes, pin) in cases() {
        let case = Case::new(&shapes, pin);
        let rows = case.batch.layout().sizes().rows;
        match name {
            "even" | "skew" | "one" => {
                assert_eq!((rows.vertices, rows.faces), (16384, 32768));
                assert_eq!(case.max_degree, 6);
                assert_eq!(case.free, 16384);
                assert_eq!(case.smooth_visits, 98304);
                assert_eq!(case.normal_visits, 98304);
                assert_eq!(shapes.len(), if name == "one" { 1 } else { 64 });
            }
            "largest" | "rest" => {
                assert_eq!(rows.faces, if name == "largest" { 27848 } else { 4920 })
            }
            _ => {
                assert_eq!(rows.faces, 12288);
                assert_eq!(case.smooth_visits, if pin { 20480 } else { 24576 });
                assert_eq!(case.normal_visits, 40960);
                assert_eq!(case.max_degree, if shapes.len() == 1 { 4096 } else { 256 });
            }
        }
    }
}

struct Prepared {
    gpu: crate::workgroup::gpu::GpuBatch,
    result: crate::workgroup::gpu::Positions,
    first: PositionPass,
    second: PositionPass,
    normals: NormalsPass,
    expected: [u32; 2],
}

#[derive(Default, Debug)]
struct Errors {
    step1: f64,
    step2: f64,
    drift: f64,
    positions: f64,
    normals: f64,
}

const MODES: [&str; 3] = ["step", "normals", "two_and_normals"];
impl Prepared {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, case: &Case) -> Self {
        let gpu = case.batch.upload(device).unwrap();
        let positions = |rows: &[Row]| {
            gpu.positions(
                &device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("benchmark positions"),
                    contents: bytemuck::cast_slice(rows),
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                }),
            )
            .unwrap()
        };
        let locks = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("benchmark motion locks"),
            contents: bytemuck::cast_slice(&case.locks),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let original = positions(&case.initial);
        let blank = vec![[f32::NAN; 4]; case.initial.len()];
        let temp = positions(&blank);
        let result = positions(&blank);
        let rule = Smoothing::laplacian(0.5).lock(&locks);
        let mut prepared = Self {
            first: gpu.smooth(&original, &temp, rule).unwrap(),
            second: gpu.smooth(&temp, &result, rule).unwrap(),
            normals: gpu.vertex_normals(&result).unwrap(),
            expected: [0, 0],
            gpu,
            result,
        };
        // Establish valid inputs for the isolated normal query. Each
        // measured replay starts from the same immutable geometry.
        let mut encoder = device.create_command_encoder(&Default::default());
        original.mark_written(&mut encoder);
        prepared.encode(&mut encoder, 2);
        queue.submit([encoder.finish()]).unwrap();
        wait(device);
        prepared.check(device, queue, case);
        prepared
    }

    // Make skipped writes visible even when the input geometry and a
    // derived report stamp are identical to the previous submission.
    // Only poison outputs that this mode will completely overwrite.
    fn poison(&self, device: &wgpu::Device, queue: &wgpu::Queue, mode: usize, rows: &[u8]) {
        if mode != 1 {
            queue.write_buffer(self.first.values(), 0, rows);
        }
        if mode == 2 {
            queue.write_buffer(self.second.values(), 0, rows);
        }
        if mode != 0 {
            queue.write_buffer(self.normals.values(), 0, rows);
        }
        queue.submit([]).unwrap();
        wait(device);
    }

    fn encode(&mut self, encoder: &mut wgpu::CommandEncoder, mode: usize) {
        if mode != 1 {
            self.first.encode(encoder);
            self.expected[0] += 1;
        }
        if mode == 2 {
            self.second.encode(encoder);
            self.expected[1] += 1;
        }
        if mode != 0 {
            self.normals.encode(encoder);
        }
    }

    fn check(&self, device: &wgpu::Device, queue: &wgpu::Queue, case: &Case) -> Errors {
        let read = |b: &wgpu::Buffer| read_buffer(device, queue, b);
        let slots = |b| {
            read(b)
                .as_chunks::<{ VertexReport::WORDS }>()
                .0
                .iter()
                .map(|s| VertexReport::from_words(s).unwrap())
                .collect::<Vec<_>>()
        };
        let temp = slots(self.first.reports());
        let result = slots(self.second.reports());
        let normals = slots(self.normals.reports());
        for (m, d) in case.batch.layout().meshes().iter().enumerate() {
            for (slot, generation) in [temp[m], result[m]].into_iter().zip(self.expected) {
                assert!(
                    matches!(slot,VertexReport::Positions(s) if s.generation==generation
                    && s.vertices==d.vertex_count && s.revision==0),
                    "{slot:?}"
                );
            }
            assert!(result[m].normals_match(normals[m]));
        }
        let rows = |b| bytemuck::cast_slice::<u32, Row>(&read(b)).to_vec();
        let a = rows(self.first.values());
        let b = rows(self.second.values());
        let n = rows(self.normals.values());
        let mut e = Errors::default();
        for (v, &orig) in case.initial.iter().enumerate() {
            assert_eq!([a[v][3], b[v][3], n[v][3]], [orig[3], orig[3], 0.]);
            let (p, q, r) = (xyz(a[v]), xyz(b[v]), xyz(n[v]));
            assert!(p.into_iter().chain(q).chain(r).all(f64::is_finite));
            e.step1 = e.step1.max(distance(xyz(orig), p));
            e.step2 = e.step2.max(distance(p, q));
            e.drift = e.drift.max(distance(xyz(orig), q));
            e.positions = e
                .positions
                .max(distance(p, case.first[v]))
                .max(distance(q, case.second[v]));
            e.normals = e.normals.max(distance(r, case.normals[v]));
            if case.locks[v] != 0 {
                assert_eq!((a[v], b[v]), (orig, orig));
            }
        }
        assert!(e.positions < 2e-5 && e.normals < 5e-4, "{e:?}");
        e
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn prepared_smoothing_matches_independent_faces_and_adjacency() {
    let (device, queue) = crate::test_support::device(wgpu::Limits::default());
    for (shapes, pin) in [
        (vec![Shape::Torus(16), Shape::Disc(256)], false),
        (vec![Shape::Disc(4096)], false),
        (vec![Shape::Disc(4096)], true),
    ] {
        let case = Case::new(&shapes, pin);
        let mut prepared = Prepared::new(&device, &queue, &case);
        for mode in 0..3 {
            let mut encoder = device.create_command_encoder(&Default::default());
            prepared.encode(&mut encoder, mode);
            queue.submit([encoder.finish()]).unwrap();
            prepared.check(&device, &queue, &case);
        }
    }
}

#[test]
#[ignore = "benchmark; requires timestamp queries and MOPMESH_BENCH=1"]
fn flat_smoothing_benchmark() {
    if std::env::var("MOPMESH_BENCH").as_deref() != Ok("1") {
        return;
    }
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::TIMESTAMP_QUERY,
        ..Default::default()
    }))
    .unwrap();
    let timer = PassTimer::new(&device, &queue);
    println!(
        "{} {:?} smoothing with {DEFAULT_LANES} lanes",
        info.name, info.backend
    );
    println!(
        "case,meshes,vertices,faces,largest_faces,max_degree,pinned,free,step_visits,normal_visits,mode,round,span_us,passes_us,max_step1,max_step2,max_drift,max_position_error,max_normal_error"
    );
    let mut runs = cases()
        .into_iter()
        .map(|(name, shapes, pin)| {
            let case = Case::new(&shapes, pin);
            let prepared = Prepared::new(&device, &queue, &case);
            (name, case, prepared)
        })
        .collect::<Vec<_>>();

    // Three warmups and nine recorded samples. Run each operation
    // exactly once per submission to keep pass boundaries comparable.
    let mut order: Vec<_> = (0..runs.len()).collect();
    let mut seed = 0x3b9aca07_u32;
    let poison = vec![[f32::NAN; 4]; runs.iter().map(|(_, c, _)| c.initial.len()).max().unwrap()];
    for round in 0..12 {
        // Reproducible Fisher-Yates shuffle to vary neighboring cases.
        for end in (1..order.len()).rev() {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            order.swap(end, seed as usize % (end + 1));
        }
        for &index in &order {
            let (label, case, prepared) = &mut runs[index];
            for i in 0..3 {
                let mode = (i + round + index) % 3;
                prepared.poison(
                    &device,
                    &queue,
                    mode,
                    bytemuck::cast_slice(&poison[..case.initial.len()]),
                );
                let sample = timer.sample(&device, &queue, |encoder| {
                    prepared.encode(encoder, mode);
                });
                assert_eq!(sample.passes, if mode == 2 { 3 } else { 1 });
                let span = sample.span.as_secs_f64() * 1e6;
                let sum = sample.gpu.as_secs_f64() * 1e6;
                let e = prepared.check(&device, &queue, case);
                if round < 3 {
                    continue;
                }
                assert!(span > 0. && sum > 0.);
                let meshes = case.batch.layout().meshes().len();
                let rows = case.batch.layout().sizes().rows;
                let pinned = case.locks.iter().sum::<u32>();
                println!(
                    "{label},{meshes},{},{},{},{},{pinned},{},{},{},{},{},{span:.4},{sum:.4},{:.8},{:.8},{:.8},{:.8e},{:.8e}",
                    rows.vertices,
                    rows.faces,
                    case.largest,
                    case.max_degree,
                    case.free,
                    case.smooth_visits,
                    case.normal_visits,
                    MODES[mode],
                    round - 2,
                    e.step1,
                    e.step2,
                    e.drift,
                    e.positions,
                    e.normals
                );
            }
        }
    }
}
