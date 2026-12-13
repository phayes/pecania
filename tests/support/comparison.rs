//! End-to-end simplification comparison on matched face budgets.
//! Reuses the correctness driver's packing and complete CPU replay checks.
use super::super::{cases, decimate::Rounds, deviation};
use super::{
    Batch, Case, GpuBatch, Kernel, MeshInput, PAD, Readback, Stop, Surface, ValidationReport,
    ValidationRules, Validator, WorkgroupConfig, app, module, pack, storage, take, wgpu,
};
use std::f64::consts::TAU;

const LANES: u32 = 64;
const CAPS: [(&str, u32); 4] = [("greedy", 0), ("one", 1), ("two", 2), ("all", u32::MAX)];

fn rounded(value: f64) -> f32 {
    ((value * 65536.).round() / 65536.) as f32
}

// Open surface. Pin a road with two bends in addition to the fixed rim.
fn hills() -> Case {
    let mut points = Vec::new();
    for y in 0..9 {
        for x in 0..11 {
            let (x, y) = (x as f64, y as f64);
            let z = 0.45 * (0.71 * x + 0.4 * y).sin()
                + 0.27 * (1.39 * y - 0.52 * x).cos()
                + 0.03 * (x * y + 0.8 * x).sin();
            points.push([x as f32, y as f32, rounded(z)]);
        }
    }
    let mut s = Surface::new(&points, &cases::grid(11, 9, false, false));
    let batch = Batch::build(&[MeshInput::new(99, &cases::grid(11, 9, false, false))]).unwrap();
    let mut marks = batch.constraints().unwrap();
    marks
        .protect_polyline(0, &[34, 35, 36, 48, 60, 61, 62, 63, 64])
        .unwrap();
    for (i, v) in s.vertices.iter_mut().enumerate() {
        let x = (i % 11) as f64;
        let y = (i / 11) as f64;
        v.scalar = rounded((0.95 * x + 0.47 * y).cos() * (0.7 * y).sin());
        v.pinned = marks.pinned_vertices().as_slice()[i] != 0;
    }
    for f in s.faces.values_mut() {
        f.uv = f.tri.map(|v| [(v % 11) as f32, (v / 11) as f32]);
    }
    Case::new(s, 96, 32, 0.125)
}

// Closed surface. Vary the tube radius, protect a landmark, and
// separate the two material joins from the wrap in corner UVs.
fn ring() -> Case {
    let mut points = Vec::new();
    let mut scalars = Vec::new();
    for y in 0..8 {
        for x in 0..12 {
            let u = TAU * (x as f64) / 12.;
            let v = TAU * (y as f64) / 8.;
            let r = 0.8 + 0.052 * (3. * u + 2. * v + 0.37).sin() + 0.035 * (u - v + 0.18).cos();
            let d = 2.5 + r * v.cos();
            points.push([d * u.cos(), d * u.sin(), r * v.sin()].map(rounded));
            scalars.push(rounded(
                (u - 2. * v + 0.3).sin() + 0.52 * (3. * u + v).cos(),
            ));
        }
    }
    let mut s = Surface::new(&points, &cases::grid(12, 8, true, true));
    for (i, v) in s.vertices.iter_mut().enumerate() {
        v.scalar = scalars[i];
        v.pinned = i == 39;
    }
    for (&id, f) in &mut s.faces {
        let cell = id / 2;
        f.material = u32::from(cell % 12 >= 6);
        f.uv = f.tri.map(|i| {
            let y = if cell / 12 == 7 && i / 12 == 0 {
                8
            } else {
                i / 12
            };
            [(i % 12) as f32, y as f32]
        });
    }
    Case::new(s, 96, 48, 0.125)
}

struct Reference {
    cap: u32,
    name: &'static str,
    trial: Rounds,
}

impl Reference {
    fn new(c: &Case, name: &'static str, cap: u32) -> Self {
        let goal = c.goal as usize;
        let limit = c.limit as usize;
        let trial = if cap == 0 {
            let result = c.s.simplify(goal, limit, c.weight).unwrap();
            Rounds {
                revisions: (1..=result.edits.len() as u32).collect(),
                result,
                offered: 0,
                won: 0,
            }
        } else {
            c.s.parallel(goal, limit, c.weight, cap, false)
        };
        let result = &trial.result;
        assert_eq!(
            result.stop,
            Stop::Reached,
            "{name}: {} faces",
            result.faces.len()
        );
        assert_eq!(result.faces.len(), goal);
        Self { cap, name, trial }
    }

    fn quality(&self, fixture: &str, case: &Case, greedy: &Self) {
        let s = &case.s;
        let faces = &self.trial.result.faces;
        let same = faces == &greedy.trial.result.faces;
        if same && self.cap != 0 {
            return;
        }
        for depth in [0, 2, 3] {
            let a = deviation::measure(&s.vertices, &s.faces, faces, depth);
            let b = deviation::measure(&s.vertices, faces, &s.faces, depth);
            println!(
                "quality,{fixture},{},{},{depth},{:.9},{:.9},{:.9},{:.9},{:.9}",
                case.goal, self.name, a.rms, a.max, b.rms, b.max, a.scalar_rms
            );
        }
    }
}

struct Engine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    queries: wgpu::QuerySet,
    resolved: wgpu::Buffer,
    check: Validator,
    init: Kernel,
    serial: Kernel,
    parallel: Kernel,
}

impl Engine {
    fn new() -> Self {
        let adapter =
            pollster::block_on(wgpu::Instance::default().request_adapter(&Default::default()))
                .unwrap();
        let info = adapter.get_info();
        eprintln!("{} {:?}", info.name, info.backend);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::TIMESTAMP_QUERY,
            ..Default::default()
        }))
        .unwrap();
        let shader = module(&device);
        let kernel = |entry| {
            Kernel::new(
                &device,
                &shader,
                entry,
                Some(WorkgroupConfig::linear(LANES).with_scratch_words(LANES)),
            )
        };
        let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("simplification"),
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        });
        let resolved = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("timestamps"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::QUERY_RESOLVE,
            mapped_at_creation: false,
        });
        Self {
            check: Validator::with_rules(&device, LANES, ValidationRules::simplicial()).unwrap(),
            init: kernel("initialize"),
            serial: kernel("step"),
            parallel: kernel("step_batch"),
            device,
            queue,
            queries,
            resolved,
        }
    }

    fn compare(&self, fixture: &str, c: &Case, refs: &[Reference; 4], copies: u32) {
        let device = &self.device;
        let count = copies as usize;
        let tris: Vec<_> = c.s.faces.values().map(|f| f.tri).collect();
        let batch = Batch::build(&vec![
            MeshInput::new(c.s.vertices.len() as u32, &tris);
            count
        ])
        .unwrap();
        let mut packed = pack(&batch, std::iter::repeat_n(c, count));
        let gpu = GpuBatch::upload(device, &batch).unwrap();
        let check = self.check.for_batch(&gpu).unwrap();
        let n = packed.points.len();
        let input = storage(device, "points", &packed.points);
        let pins = storage(device, "pins", &packed.pins);
        let attrs = storage(device, "corners", &packed.faces);
        let state = storage(device, "clusters", &vec![[PAD; 24]; n]);
        let jobs = storage(device, "jobs", &packed.controls);
        let history = storage(device, "log", &vec![[PAD; 4]; n]);
        let mut initial = vec![0u32; packed.temporary_words as usize];
        for job in &packed.controls {
            initial[job[8] as usize - 1] = PAD;
        }
        *initial.last_mut().unwrap() = PAD;
        let reset = storage(device, "empty workspace with guards", &initial);
        let workspace = storage(device, "order and compaction", &initial);
        let init = self.init.bind(&[
            (0, gpu.mesh()),
            (9, &pins),
            (2, &input),
            (3, &attrs),
            (4, &state),
            (5, &jobs),
            (6, check.reports()),
            (7, &history),
        ]);
        let buffers = [
            (0, gpu.mesh()),
            (1, gpu.claims()),
            (3, &attrs),
            (4, &state),
            (5, &jobs),
            (7, &history),
            (8, &workspace),
        ];
        let serial = self.serial.bind(&buffers[..6]);
        let parallel = self.parallel.bind(&buffers);

        let mut run = |reference: &Reference| {
            let step = if reference.cap == 0 {
                &serial
            } else {
                &parallel
            };
            for job in &mut packed.controls {
                job[7] = reference.cap;
            }
            // Reuse allocations and bindings. Restore immutable starting
            // inputs before validation. Initialization regenerates clusters.
            for (buffer, words) in [
                (gpu.mesh(), batch.words()),
                (&attrs, bytemuck::cast_slice(&packed.faces)),
                (&jobs, bytemuck::cast_slice(&packed.controls)),
            ] {
                self.queue
                    .write_buffer(buffer, 0, bytemuck::cast_slice(words));
            }
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.clear_buffer(&history, 0, None);
            encoder.clear_buffer(gpu.claims(), 0, None);
            encoder.copy_buffer_to_buffer(&reset, 0, &workspace, 0, reset.size());
            check.encode(&mut encoder);
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("initialization through bounded rounds"),
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                        query_set: &self.queries,
                        beginning_of_pass_write_index: Some(0),
                        end_of_pass_write_index: Some(1),
                    }),
                });
                init.dispatch(&mut pass, copies);
                // Same safe upper bound for every variant. No oracle
                // knowledge of the GPU's number of successful rounds.
                for _ in 0..c.limit {
                    step.dispatch(&mut pass, copies);
                }
            }
            check.encode(&mut encoder);
            encoder.resolve_query_set(&self.queries, 0..2, &self.resolved, 0);
            let result = app::finish(
                device,
                &self.queue,
                encoder,
                &[
                    gpu.mesh(),
                    &attrs,
                    &state,
                    &jobs,
                    &history,
                    check.reports(),
                    &workspace,
                    &self.resolved,
                ],
            );
            let mut data = result.as_slice();
            let out = Batch::from_words(take(&mut data, batch.words().len())).unwrap();
            let rows = take(&mut data, packed.faces.len());
            let states = take(&mut data, n);
            let reports = take::<[u32; 12]>(&mut data, count);
            let log = take(&mut data, n);
            let check_rows = take::<[u32; ValidationReport::WORDS]>(&mut data, count);
            let read = Readback {
                out: &out,
                rows: &rows,
                states: &states,
                log: &log,
            };
            let expected = &reference.trial;
            let rounds = *expected.revisions.last().unwrap();
            for (m, job) in reports.iter().enumerate() {
                assert!(
                    ValidationReport::from_words(&check_rows[m])
                        .unwrap()
                        .valid()
                );
                assert_eq!(
                    job[3..7],
                    [rounds, 2, c.limit, c.goal],
                    "{fixture} {} job {m}",
                    reference.name
                );
                assert_eq!(
                    job[9..11],
                    [expected.offered, expected.won],
                    "{fixture} {} job {m}",
                    reference.name
                );
                assert_eq!(out.layout().meshes()[m].revision, rounds);
                read.verify(m, &c.s, &expected.result, &expected.revisions);
            }
            let temporary = take::<u32>(&mut data, packed.temporary_words as usize);
            for job in &packed.controls {
                assert_eq!(temporary[job[8] as usize - 1], PAD);
            }
            assert_eq!(temporary.last(), Some(&PAD));
            let stamps = take::<[u32; 2]>(&mut data, 2);
            assert!(data.is_empty());
            let tick = |i: usize| u64::from(stamps[i][0]) | (u64::from(stamps[i][1]) << 32);
            assert!(tick(1) > tick(0), "invalid timestamps {stamps:?}");
            (tick(1) - tick(0)) as f64 * f64::from(self.queue.get_timestamp_period()) / 1000.
        };

        // Each four-trial block balances order and directed neighboring pairs.
        const WARM: usize = 4;
        const SAMPLES: usize = 16;
        for trial in 0..WARM + SAMPLES {
            for offset in [0, 1, 3, 2] {
                let r = &refs[(trial + offset) % refs.len()];
                let us = run(r);
                if trial >= WARM {
                    let order = &r.trial.revisions;
                    let widths = order
                        .chunk_by(|a, b| a == b)
                        .map(|g| g.len().to_string())
                        .collect::<Vec<_>>()
                        .join("+");
                    println!(
                        "sample,{fixture},{copies},{},{},{},{},{},{},{},{},{widths},{us:.3},{}",
                        c.s.faces.len(),
                        c.goal,
                        r.trial.result.faces.len(),
                        r.name,
                        trial - WARM,
                        c.limit,
                        order.len(),
                        order.last().unwrap(),
                        r.trial.result.faces == refs[0].trial.result.faces
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "benchmark, requires timestamp queries and MOPMESH_BENCH=1"]
fn simplification_benchmark() {
    if std::env::var_os("MOPMESH_BENCH").is_none() {
        return;
    }
    let engine = Engine::new();
    println!(
        "sample,fixture,copies,input,target,faces,method,trial,dispatches,edits,rounds,widths,gpu_us,same_as_greedy"
    );
    println!(
        "quality,fixture,target,method,depth,forward_rms,forward_max,reverse_rms,reverse_max,scalar_rms"
    );
    for (fixture, build, middle) in [("hills", hills as fn() -> Case, 12), ("ring", ring, 16)] {
        // The intermediate limits deliberately exercise differences in
        // the selected faces, even when the final coarser meshes agree.
        for limit in [8, middle, build().limit] {
            let mut case = build();
            case.limit = limit;
            case.goal = case.s.faces.len() as u32 - 2 * limit;
            let refs = CAPS.map(|(name, cap)| Reference::new(&case, name, cap));
            assert_eq!(refs[0].trial.result.edits, refs[1].trial.result.edits);
            if fixture == "ring" && case.goal == 160 {
                assert_eq!(refs[2].trial.result.faces, refs[3].trial.result.faces);
            }
            for r in &refs {
                r.quality(fixture, &case, &refs[0]);
            }
            for copies in [1, 64, 1024] {
                eprintln!("{fixture} target {} copies {copies}", case.goal);
                engine.compare(fixture, &case, &refs, copies);
            }
        }
    }
}
