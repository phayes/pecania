//! Compare complete position solves at equal step counts. The f64
//! reference scatters triangles, using no packed mesh queries.
use super::{
    Batch, DEFAULT_LANES, MeshInput, PassTimer, Point, Row, Shape, Smoothing, VertexReport, cross,
    distance, minus, normalize_or_zero, read_buffer, wait, xyz,
};
use crate::workgroup::{
    AnalysisReport, RelaxationReport, RelaxationStop, VertexFeatures as Marks,
    gpu::{Analysis, AnalysisPass, GpuBatch, NormalsPass, Positions, Relaxation, RelaxationPass},
};
use wgpu::util::DeviceExt;

const SIDE: usize = 32;
const BATCH: usize = 16;
const STEPS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Surface {
    Torus,
    Free,
    Ripple,
    Fold,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Method {
    Laplacian,
    Taubin,
    Tangential,
}

const SURFACES: [Surface; 4] = [
    Surface::Torus,
    Surface::Free,
    Surface::Ripple,
    Surface::Fold,
];
const METHODS: [Method; 3] = [Method::Laplacian, Method::Taubin, Method::Tangential];

struct Fixture {
    surface: Surface,
    rows: Vec<Row>,
    tris: Vec<[u32; 3]>,
    pins: Vec<u32>,
    neighbors: Vec<Vec<usize>>,
}

fn dot(a: Point, b: Point) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

fn area_vector([a, b, c]: [u32; 3], p: &[Point]) -> Point {
    let [a, b, c] = [a, b, c].map(|v| p[v as usize]);
    cross(minus(b, a), minus(c, a))
}

impl Fixture {
    fn new(surface: Surface) -> Self {
        let mut rows = Vec::new();
        let mut pins = Vec::new();
        let mut tris = Vec::new();
        let width = if surface == Surface::Fold {
            // Two planes meeting at ninety degrees. Distort only
            // in-plane sampling. Alternate the offset in both axes.
            let n = SIDE + 1;
            for j in 0..n {
                for i in 0..n {
                    let mut flags = 0;
                    if i == 0 || j == 0 || i == SIDE || j == SIDE {
                        flags |= Marks::BOUNDARY;
                    }
                    if i == SIDE / 2 {
                        flags |= Marks::CREASE;
                    }
                    let sign = |v: usize| if v.is_multiple_of(2) { 1. } else { -1. };
                    let mut x = i as f32 - SIDE as f32 / 2.;
                    let mut y = j as f32 - SIDE as f32 / 2.;
                    if flags == 0 {
                        x += sign(i) * 0.25;
                        y += sign(j) * 0.1875;
                    }
                    rows.push([x / 16., y / 16., x.abs() / 16., 1.]);
                    pins.push(flags);
                    if i < SIDE && j < SIDE {
                        let a = (j * n + i) as u32;
                        let b = a + n as u32;
                        tris.extend([[a, a + 1, b + 1], [a, b + 1, b]]);
                    }
                }
            }
            n
        } else {
            tris = Shape::Torus(SIDE).append(0, &mut rows);
            for (v, p) in rows.iter_mut().enumerate() {
                let i = v % SIDE;
                let j = v / SIDE;
                if surface == Surface::Ripple {
                    let r = p[0].hypot(p[1]);
                    let h = if (i + j).is_multiple_of(2) {
                        0.025
                    } else {
                        -0.025
                    };
                    let scale = h / 0.75;
                    for a in &mut p[..2] {
                        *a += scale * (*a - 2.5 * (*a / r));
                    }
                    p[2] += scale * p[2];
                }
                // Avoid vanishing nonzero components at cardinal angles
                // when Nibe measures the input triangles.
                for a in &mut p[..3] {
                    *a = (*a * 262144.).round() / 262144.;
                }
            }
            pins.resize(rows.len(), 0);
            SIDE
        };
        // A distinct caller lock, in addition to boundary and crease locks.
        let anchor = width * (SIDE / 4) + SIDE / 4;
        assert_eq!(pins[anchor], 0);
        if surface != Surface::Free {
            pins[anchor] = Marks::CALLER_LOCK;
        }
        let mut neighbors = vec![Vec::new(); rows.len()];
        for f in &tris {
            for &v in f {
                for &u in f {
                    if u != v {
                        neighbors[v as usize].push(u as usize);
                    }
                }
            }
        }
        for ns in &mut neighbors {
            ns.sort_unstable();
            ns.dedup();
        }
        Self {
            surface,
            rows,
            tris,
            pins,
            neighbors,
        }
    }

    fn normals(&self, p: &[Point]) -> Vec<Point> {
        let mut sums = vec![[0.; 3]; p.len()];
        for &t in &self.tris {
            let a = area_vector(t, p);
            for v in t {
                for (x, delta) in sums[v as usize].iter_mut().zip(a) {
                    *x += delta;
                }
            }
        }
        sums.into_iter().map(normalize_or_zero).collect()
    }

    fn snapshots(&self, method: Method) -> Vec<Vec<Point>> {
        let mut steps: Vec<Vec<Point>> = vec![self.rows.iter().copied().map(xyz).collect()];
        for s in 0..STEPS {
            let p = steps.last().unwrap();
            let n = self.normals(p);
            let factor = if method == Method::Taubin && s % 2 == 1 {
                -0.53
            } else {
                0.5
            };
            let mut next = p.clone();
            for (v, adj) in self.neighbors.iter().enumerate() {
                if self.pins[v] != 0 {
                    continue;
                }
                let center = std::array::from_fn(|k| {
                    adj.iter().map(|&u| p[u][k]).sum::<f64>() / adj.len() as f64
                });
                let d = minus(center, p[v]);
                let normal = if method == Method::Tangential {
                    dot(d, n[v])
                } else {
                    0.
                };
                next[v] = std::array::from_fn(|k| p[v][k] + factor * (d[k] - normal * n[v][k]));
            }
            steps.push(next);
        }
        steps
    }

    fn metrics(&self, positions: &[Point]) -> Metrics {
        let p: Vec<_> = self.rows.iter().copied().map(xyz).collect();
        let mut sq = 0.;
        let mut peak: f64 = 0.;
        let mut drift: f64 = 0.;
        let mut locked: f64 = 0.;
        for (i, &q) in positions.iter().enumerate() {
            let [x, y, z] = q;
            let deviation = match self.surface {
                Surface::Fold => (z - x.abs()).abs() / 2f64.sqrt(),
                _ => ((x.hypot(y) - 2.5).hypot(z) - 0.75).abs(),
            };
            sq += deviation * deviation;
            peak = peak.max(deviation);
            let movement = distance(p[i], q);
            drift = drift.max(movement);
            if self.pins[i] != 0 {
                locked = locked.max(movement);
            }
        }
        let mut area = 0.;
        let mut volume = 0.;
        let mut angles = 0.;
        let mut quality = Vec::new();
        for &t in &self.tris {
            let n = area_vector(t, positions);
            assert!(
                dot(n, area_vector(t, &p)) > 0.,
                "face {t:?} turned over or collapsed"
            );
            let twice = dot(n, n).sqrt();
            let [a, b, c] = t.map(|i| positions[i as usize]);
            let sum = [minus(a, b), minus(b, c), minus(c, a)]
                .map(|d| dot(d, d))
                .into_iter()
                .sum::<f64>();
            quality.push(2. * 3f64.sqrt() * twice / sum);
            area += 0.5 * twice;
            volume += dot(a, n) / 6.;
            // Compare each flat face with the analytic surface normal
            // at the closest point to its current centroid.
            let [x, y, z]: Point = std::array::from_fn(|k| (a[k] + b[k] + c[k]) / 3.);
            let ideal = match self.surface {
                Surface::Fold => [-x.signum(), 0., 1.],
                _ => {
                    let r = x.hypot(y);
                    [x * (r - 2.5) / r, y * (r - 2.5) / r, z]
                }
            };
            let s = cross(ideal, n);
            angles += dot(s, s).sqrt().atan2(dot(ideal, n)).to_degrees().powi(2);
        }
        let worst = quality
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        quality.sort_unstable_by(f64::total_cmp);
        Metrics {
            rms: (sq / positions.len() as f64).sqrt(),
            peak,
            drift,
            locked,
            area,
            volume: (self.surface != Surface::Fold).then_some(volume),
            normal_degrees: (angles / self.tris.len() as f64).sqrt(),
            worst_face: self.tris[worst],
            minimum: quality[0],
            p05: quality[quality.len() / 20],
        }
    }
}

#[derive(Debug)]
struct Metrics {
    rms: f64,
    peak: f64,
    drift: f64,
    locked: f64,
    area: f64,
    volume: Option<f64>,
    normal_degrees: f64,
    worst_face: [u32; 3],
    minimum: f64,
    p05: f64,
}

struct Run {
    fixture: Fixture,
    batch: Batch,
    gpu: GpuBatch,
    source: Positions,
    values: Vec<Row>,
    frozen: AnalysisPass,
    output: Positions,
    normals: NormalsPass,
    generation: u32,
}

fn rows(device: &wgpu::Device, queue: &wgpu::Queue, buffer: &wgpu::Buffer) -> Vec<Row> {
    bytemuck::cast_slice(&read_buffer(device, queue, buffer)).to_vec()
}

fn reports(device: &wgpu::Device, queue: &wgpu::Queue, buffer: &wgpu::Buffer) -> Vec<VertexReport> {
    read_buffer(device, queue, buffer)
        .as_chunks::<{ VertexReport::WORDS }>()
        .0
        .iter()
        .map(|slot| VertexReport::from_words(slot).unwrap())
        .collect()
}

fn buffer<T: bytemuck::Pod>(device: &wgpu::Device, values: &[T]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("smoothing comparison"),
        contents: bytemuck::cast_slice(values),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
    })
}

impl Run {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, surface: Surface, count: usize) -> Self {
        let fixture = Fixture::new(surface);
        let n = fixture.rows.len();
        let batch = Batch::build(&vec![MeshInput::new(n as u32, &fixture.tris); count]).unwrap();
        let gpu = batch.upload(device).unwrap();
        let mut values = fixture.rows.repeat(count);
        for (i, p) in values.iter_mut().enumerate() {
            p[3] = i as f32;
        }
        let source = gpu.positions(&buffer(device, &values)).unwrap();
        let output = gpu
            .positions(&buffer(device, &vec![[f32::NAN; 4]; n * count]))
            .unwrap();
        let locks = fixture
            .pins
            .iter()
            .map(|&v| v & Marks::CALLER_LOCK)
            .collect::<Vec<_>>()
            .repeat(count);
        let frozen = gpu
            .analyze(
                &source,
                Analysis::crease_angle_degrees(65.).lock(&buffer(device, &locks)),
            )
            .unwrap();
        let normals = gpu.vertex_normals(&output).unwrap();
        let mut encoder = device.create_command_encoder(&Default::default());
        source.mark_written(&mut encoder);
        frozen.encode(&mut encoder);
        queue.submit([encoder.finish()]).unwrap();
        wait(device);
        let stamps = reports(device, queue, source.reports());
        let analysis = read_buffer(device, queue, frozen.reports());
        for (i, words) in analysis
            .as_chunks::<{ AnalysisReport::WORDS }>()
            .0
            .iter()
            .enumerate()
        {
            assert!(
                AnalysisReport::from_words(words)
                    .unwrap()
                    .matches(stamps[i])
            );
        }
        let marks = read_buffer(device, queue, frozen.marks());
        assert_eq!(marks.len(), n * count);
        for (i, &flags) in marks.iter().enumerate() {
            assert_eq!(
                flags,
                fixture.pins[i % n],
                "{surface:?} flags for vertex {i}"
            );
        }
        Self {
            fixture,
            batch,
            gpu,
            source,
            values,
            frozen,
            output,
            normals,
            generation: 0,
        }
    }

    fn prepare(&self, method: Method, steps: usize) -> RelaxationPass {
        let plan = match method {
            Method::Laplacian => Smoothing::laplacian(0.5).steps(steps as u16),
            Method::Taubin => {
                assert!(steps.is_multiple_of(2));
                Relaxation::taubin((steps / 2) as u16)
            }
            Method::Tangential => Smoothing::tangential(0.5).steps(steps as u16),
        };
        self.gpu
            .relax(
                &self.source,
                &self.output,
                plan.freeze_features(&self.frozen),
            )
            .unwrap()
    }

    fn encode(&mut self, encoder: &mut wgpu::CommandEncoder, job: &RelaxationPass) {
        job.encode(encoder);
        self.normals.encode(encoder);
        self.generation += 1;
    }

    fn check_rows(&self, got: &[Row], reference: &[Point]) -> f64 {
        assert_eq!(got.len(), self.values.len());
        let mut worst: f64 = 0.;
        for (i, (&row, &source)) in got.iter().zip(&self.values).enumerate() {
            let v = i % self.fixture.rows.len();
            assert_eq!(row[3], source[3]);
            if self.fixture.pins[v] != 0 {
                assert_eq!(row, source);
            }
            let error = distance(xyz(row), reference[v]);
            assert!(
                error < 2e-5,
                "vertex {i} {row:?}, expected {:?}, error {error}",
                reference[v]
            );
            worst = worst.max(error);
        }
        worst
    }

    fn check(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        job: &RelaxationPass,
        steps: usize,
        reference: &[Point],
    ) -> Check {
        assert_eq!(
            read_buffer(device, queue, self.gpu.mesh()),
            self.batch.words()
        );
        assert_eq!(rows(device, queue, self.source.values()), self.values);
        let result = reports(device, queue, self.output.reports());
        let normals = reports(device, queue, self.normals.reports());
        let progress = read_buffer(device, queue, job.reports());
        let progress = progress.as_chunks::<{ RelaxationReport::WORDS }>().0;
        assert_eq!(progress.len(), self.batch.layout().meshes().len());
        for (m, slot) in progress.iter().enumerate() {
            let r = RelaxationReport::from_words(slot).unwrap();
            assert_eq!((r.steps, r.stop), (steps as u32, RelaxationStop::Fixed));
            assert!(r.matches(result[m]));
            assert!(
                matches!(result[m],VertexReport::Positions(p) if p.generation==self.generation
              && p.vertices as usize==reference.len() && p.revision==0)
            );
            assert!(result[m].normals_match(normals[m]));
        }
        let out = rows(device, queue, self.output.values());
        let position_error = self.check_rows(&out, reference);
        let expected = self.fixture.normals(reference);
        let n = rows(device, queue, self.normals.values());
        let mut normal_error: f64 = 0.;
        for (i, row) in n.into_iter().enumerate() {
            assert_eq!(row[3], 0.);
            let error = distance(xyz(row), expected[i % expected.len()]);
            assert!(error < 5e-4, "normal {i} error {error}");
            normal_error = normal_error.max(error);
        }
        // The copies differ only in w. Report quality from one after
        // verifying identical geometry throughout the batch.
        for (i, row) in out.iter().enumerate().skip(reference.len()) {
            assert_eq!(row[..3], out[i % reference.len()][..3]);
        }
        let metrics = self.fixture.metrics(
            &out[..reference.len()]
                .iter()
                .copied()
                .map(xyz)
                .collect::<Vec<_>>(),
        );
        assert_eq!(metrics.locked, 0.);
        Check {
            metrics,
            position_error,
            normal_error,
        }
    }
}

struct Check {
    metrics: Metrics,
    position_error: f64,
    normal_error: f64,
}

#[test]
fn reference_distinguishes_noise_removal_from_sampling_quality() {
    for surface in SURFACES {
        let fixture = Fixture::new(surface);
        let initial: Vec<_> = fixture.rows.iter().copied().map(xyz).collect();
        let before = fixture.metrics(&initial);
        assert_eq!(fixture.tris.len(), 2048);
        assert_eq!(
            fixture.pins.iter().filter(|&&f| f != 0).count(),
            match surface {
                Surface::Fold => 160,
                Surface::Free => 0,
                _ => 1,
            }
        );
        let expected = if surface == Surface::Ripple {
            0.025
        } else {
            0.
        };
        assert!((before.rms - expected).abs() < 3e-6);
        for method in METHODS {
            let steps = fixture.snapshots(method);
            for p in &steps {
                let current = fixture.metrics(p);
                assert_eq!(current.locked, 0.);
                assert!(current.minimum > 0.);
            }
            let end = fixture.metrics(&steps[STEPS]);
            // These broad bounds describe these specific fixtures.
            match (surface, method) {
                (Surface::Fold, _) => assert!(end.p05 > before.p05 && end.rms < 1e-8),
                (Surface::Ripple, Method::Taubin) => {
                    assert!(end.rms < 0.2 * before.rms);
                    assert!(end.normal_degrees < 0.2 * before.normal_degrees);
                    assert!((end.peak - 0.025).abs() < 3e-6); // the noisy pinned vertex
                }
                (Surface::Torus, Method::Tangential) => {
                    assert!(end.p05 > before.p05 && end.minimum < 0.15);
                    assert!(
                        end.worst_face
                            .iter()
                            .any(|&v| fixture.pins[v as usize] != 0)
                    );
                }
                (Surface::Free, Method::Tangential) => assert!(end.minimum > 0.45),
                (Surface::Ripple, Method::Tangential) => assert!(end.rms > 0.95 * before.rms),
                (Surface::Torus | Surface::Free, Method::Laplacian) => {
                    assert!(end.volume.unwrap() < 0.85 * before.volume.unwrap());
                }
                _ => {}
            }
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn motion_snapshots_match_independent_triangles() {
    let (device, queue) = crate::test_support::device(wgpu::Limits::default());
    for surface in SURFACES {
        let mut run = Run::new(&device, &queue, surface, 2);
        let half = run.gpu.positions(&buffer(&device, &run.values)).unwrap();
        let contract = run
            .gpu
            .smooth(
                &run.output,
                &half,
                Smoothing::laplacian(0.5).freeze_features(&run.frozen),
            )
            .unwrap();
        for method in METHODS {
            let snapshots = run.fixture.snapshots(method);
            for (steps, reference) in snapshots.iter().enumerate() {
                // At odd steps run.output still holds the preceding
                // even prefix. Check the next contraction using that
                // snapshot and the public positive half step.
                if method == Method::Taubin && steps % 2 == 1 {
                    let mut encoder = device.create_command_encoder(&Default::default());
                    contract.encode(&mut encoder);
                    queue.submit([encoder.finish()]).unwrap();
                    let stamps = reports(&device, &queue, half.reports());
                    assert_eq!(stamps.len(), run.batch.layout().meshes().len());
                    for slot in stamps {
                        assert!(matches!(slot, VertexReport::Positions(p)
                            if p.revision==0 && p.vertices as usize==reference.len()
                            && p.generation as usize==steps.div_ceil(2)));
                    }
                    run.check_rows(&rows(&device, &queue, half.values()), reference);
                    continue;
                }
                let job = run.prepare(method, steps);
                let mut encoder = device.create_command_encoder(&Default::default());
                run.encode(&mut encoder, &job);
                queue.submit([encoder.finish()]).unwrap();
                run.check(&device, &queue, &job, steps, reference);
            }
        }
    }
}

#[test]
#[ignore = "benchmark; requires timestamp queries and MOPMESH_BENCH=1"]
fn motion_comparison_benchmark() {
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
        "{} {:?} smoothing comparison with {DEFAULT_LANES} lanes",
        info.name, info.backend
    );
    println!(
        "surface,method,steps,round,meshes,vertices,faces,fixed,span_us,pass_sum_us,rms_before,rms_after,max_distance,max_motion,fixed_motion,area_before,area_after,volume_before,volume_after,min_before,min_after,p05_before,p05_after,angle_before_deg,angle_after_deg,position_error,normal_error"
    );

    let mut runs = SURFACES.map(|s| Run::new(&device, &queue, s, BATCH));
    let mut jobs = Vec::new();
    for (index, run) in runs.iter().enumerate() {
        for method in METHODS {
            let reference = run.fixture.snapshots(method);
            for steps in [2, STEPS] {
                jobs.push((
                    index,
                    method,
                    steps,
                    run.prepare(method, steps),
                    reference[steps].clone(),
                    run.fixture.metrics(&reference[0]),
                ));
            }
        }
    }
    let nan = vec![[f32::NAN; 4]; runs.iter().map(|r| r.values.len()).max().unwrap()];
    let mut seed = 0x3b9aca07_u32;
    for round in 0..12 {
        // Rotate all surfaces, step counts and rules together.
        for end in (1..jobs.len()).rev() {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            jobs.swap(end, seed as usize % (end + 1));
        }
        for (index, method, steps, job, reference, before) in &jobs {
            let run = &mut runs[*index];
            let poison = bytemuck::cast_slice(&nan[..run.values.len()]);
            for b in [run.output.values(), run.normals.values()] {
                queue.write_buffer(b, 0, poison);
            }
            queue.submit([]).unwrap();
            wait(&device);
            let sample = timer.sample(&device, &queue, |encoder| run.encode(encoder, job));
            assert_eq!(sample.passes, *steps as u32 + 3);
            let span = sample.span.as_secs_f64() * 1e6;
            let sum = sample.gpu.as_secs_f64() * 1e6;
            assert!(span > 0. && sum > 0.);
            let check = run.check(&device, &queue, job, *steps, reference);
            if round < 3 {
                continue;
            }
            let a = &check.metrics;
            let f = &run.fixture;
            let volume = |v: Option<f64>| v.map(|x| format!("{x:.9}")).unwrap_or_default();
            println!(
                concat!(
                    "{:?},{:?},{},{},{},{},{},{},{:.3},{:.3},",
                    "{:.9},{:.9},{:.9},{:.9},{:.9},{:.9},{:.9},{},{},",
                    "{:.9},{:.9},{:.9},{:.9},{:.7},{:.7},{:.3e},{:.3e}"
                ),
                f.surface,
                method,
                steps,
                round - 3,
                BATCH,
                run.values.len(),
                f.tris.len() * BATCH,
                f.pins.iter().filter(|&&m| m != 0).count() * BATCH,
                span,
                sum,
                before.rms,
                a.rms,
                a.peak,
                a.drift,
                a.locked,
                before.area,
                a.area,
                volume(before.volume),
                volume(a.volume),
                before.minimum,
                a.minimum,
                before.p05,
                a.p05,
                before.normal_degrees,
                a.normal_degrees,
                check.position_error,
                check.normal_error
            );
        }
    }
}
