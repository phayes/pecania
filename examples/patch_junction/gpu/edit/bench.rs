//! Manual phase 4 cost experiment. Keep all result checks outside the timed region.
use super::*;
use std::time::Instant;
use wgpu::BufferUsages as Usage;

const LANES: u32 = 64;
const SURFACES: usize = 64;
const WARMUPS: usize = 6;
const RUNS: usize = 24;
const STAMPS: u32 = 13;

fn device() -> (wgpu::Device, wgpu::Queue) {
    let adapter =
        pollster::block_on(wgpu::Instance::default().request_adapter(&Default::default())).unwrap();
    let info = adapter.get_info();
    println!(
        "{} {:?} {} {}",
        info.name, info.backend, info.driver, info.driver_info
    );
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::TIMESTAMP_QUERY,
        ..Default::default()
    }))
    .unwrap()
}

struct Timer {
    marker: Kernel,
    queries: wgpu::QuerySet,
    resolved: wgpu::Buffer,
}

impl Timer {
    fn new(device: &wgpu::Device) -> Self {
        let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("junction stage boundaries"),
            ty: wgpu::QueryType::Timestamp,
            count: STAMPS,
        });
        let resolved = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stage timestamps"),
            size: u64::from(STAMPS) * 8,
            usage: Usage::QUERY_RESOLVE | Usage::COPY_SRC,
            mapped_at_creation: false,
        });
        // Metal can elide empty passes and overlap independent ones.
        // Read the destinations on either side of the clears and copies
        // so these boundaries depend on the actual transfer.
        let marker = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("timestamp boundary"),
            source: wgpu::ShaderSource::Wgsl(
                "@group(0) @binding(0) var<storage,read> topology:u32;
                 @group(0) @binding(1) var<storage,read> rows:u32;
                 @group(0) @binding(2) var<storage,read> claims:u32;
                 @group(0) @binding(3) var<storage,read> reports:u32;
                 @group(0) @binding(4) var<storage,read> local:u32;
                 @group(0) @binding(5) var<storage,read_write> word:u32;
                 @compute @workgroup_size(1) fn mark() {
                     word = topology ^ rows ^ claims ^ reports ^ local;
                 }"
                .into(),
            ),
        });
        Self {
            queries,
            resolved,
            marker: Kernel::new(device, &marker, "mark", None),
        }
    }

    fn bind(&self, device: &wgpu::Device, r: &Round) -> support::Pass {
        self.boundary(device, r, r.pre.local.reports())
    }

    fn boundary(&self, device: &wgpu::Device, r: &Round, watch: &wgpu::Buffer) -> support::Pass {
        self.marker.bind(&[
            (0, &r.trial),
            (1, &r.trial_rows),
            (2, &r.claims),
            (3, &r.after.reports),
            (4, watch),
            (5, &storage(device, "tick", &[0u32])),
        ])
    }

    // Mirror Round::encode with three extra boundary passes. The spans
    // include synchronization and need not add up to the total.
    fn sample(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        r: &Round,
        marker: &support::Pass,
    ) -> [f64; 8] {
        let mut enc = device.create_command_encoder(&Default::default());
        let stamp = |begin, end| {
            Some(wgpu::ComputePassTimestampWrites {
                query_set: &self.queries,
                beginning_of_pass_write_index: begin,
                end_of_pass_write_index: end,
            })
        };
        let end = |i| stamp(None, Some(i));
        marker.encode_timed(&mut enc, 1, end(0));
        r.pre.encode(&mut enc);
        r.begin.encode_timed(&mut enc, r.n, end(1));
        marker.encode_timed(&mut enc, 1, end(2));
        r.reset_trial(&mut enc);
        marker.encode_timed(&mut enc, 1, stamp(Some(3), None));
        r.bid.encode_timed(&mut enc, 3 * r.n, stamp(Some(4), None));
        r.resolve.encode_timed(&mut enc, r.n, end(5));
        r.predict
            .encode_timed(&mut enc, r.n, stamp(Some(6), Some(7)));
        r.stage.encode_timed(&mut enc, r.m, stamp(Some(8), Some(9)));
        r.post.encode_timed(&mut enc, end(10));
        r.publish.encode_timed(&mut enc, r.n, stamp(Some(11), None));
        r.read.encode_timed(&mut enc, r.m, end(12));
        enc.resolve_query_set(&self.queries, 0..STAMPS, &self.resolved, 0);
        let out = support::finish(device, queue, enc, &[&self.resolved]);
        let ticks: Vec<_> = out
            .chunks_exact(2)
            .map(|v| u64::from(v[0]) | (u64::from(v[1]) << 32))
            .collect();
        [
            (0, 1),
            (2, 3),
            (4, 5),
            (6, 7),
            (8, 9),
            (9, 10),
            (11, 12),
            (0, 12),
        ]
        .map(|(a, b)| {
            assert!(
                ticks[a] != 0 && ticks[b] >= ticks[a],
                "invalid span {a}..{b} in {ticks:?}"
            );
            (ticks[b] - ticks[a]) as f64 * f64::from(queue.get_timestamp_period()) / 1000.
        })
    }
}

fn wall(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    encode: impl FnOnce(&mut wgpu::CommandEncoder),
) -> [f64; 2] {
    let start = Instant::now();
    let mut encoder = device.create_command_encoder(&Default::default());
    encode(&mut encoder);
    let submission = queue.submit([encoder.finish()]);
    let submit = start.elapsed().as_secs_f64() * 1e6;
    device
        .poll(wgpu::PollType::Wait {
            submission_index: submission,
            timeout: Some(std::time::Duration::from_secs(60)),
        })
        .unwrap();
    [submit, start.elapsed().as_secs_f64() * 1e6]
}

// All explicit buffers held for one uninstrumented round. Include
// reserved GpuBatch scratch, even the unused edit binding. Count the
// local validator's shared claim storage once across the two checks.
fn memory(r: &Round) -> [u64; 4] {
    let input = &r.input;
    let source = [
        input.gpu.mesh(),
        &input.rows,
        &input.before.elements,
        &input.before.surfaces,
        &input.jobs,
    ];
    let temp = [
        input.gpu.claims(),
        input.gpu.edits(),
        &input.before.seen,
        &input.before.reports,
        &r.claims,
        &r.plans,
        &r.decisions,
        &r.trial,
        &r.trial_rows,
        &r.after.surfaces,
        &r.after.elements,
        &r.after.seen,
        &r.after.reports,
        r.pre.local.reports(),
        r.post.local.reports(),
    ];
    let sum = |buffers: &[&wgpu::Buffer]| buffers.iter().map(|b| b.size()).sum();
    [
        sum(&source),
        sum(&temp),
        r.trial.size() + r.trial_rows.size(),
        r.claims.size() + r.after.reports.size(),
    ]
}

mod cases;
mod schedule;
use cases::{Case, Scene};

fn quartiles(mut v: Vec<f64>) -> [f64; 3] {
    assert_eq!(v.len(), RUNS);
    assert!(RUNS.is_multiple_of(4));
    v.sort_by(f64::total_cmp);
    [1, 2, 3].map(|k| {
        let j = k * RUNS / 4;
        (v[j - 1] + v[j]) / 2.
    })
}

fn report<const N: usize>(name: &str, columns: [&str; N], samples: &[[f64; N]]) {
    print!("{name}");
    for (i, label) in columns.iter().enumerate() {
        let [l, m, h] = quartiles(samples.iter().map(|s| s[i]).collect());
        print!(" {label}={m:.1}[{l:.1},{h:.1}]");
    }
    println!();
}

// Alternate order on every repeat. Keep timestamp resolution and
// all correctness readbacks out of the wall-clock measurements.
fn compare<const N: usize>(
    labels: [&str; 2],
    columns: [&str; N],
    sample: impl Fn(usize) -> [f64; N],
) -> [Vec<[f64; N]>; 2] {
    let mut samples = [vec![], vec![]];
    for i in 0..WARMUPS + RUNS {
        for j in [i % 2, 1 - i % 2] {
            let s = sample(j);
            if i >= WARMUPS {
                samples[j].push(s);
            }
        }
    }
    for (label, data) in labels.into_iter().zip(&samples) {
        report(label, columns, data);
    }
    samples
}

#[test]
#[ignore = "benchmark, requires GPU timestamps and MOPMESH_BENCH=1"]
fn junction_benchmark() {
    if std::env::var("MOPMESH_BENCH").as_deref() != Ok("1") {
        eprintln!("Skipping junction measurements. Set MOPMESH_BENCH=1 to run.");
        return;
    }
    let (device, queue) = device();
    let start = Instant::now();
    let program = Program::new(&device, LANES);
    println!(
        "host_pipelines_ms={:.2} tick_ns={} lanes={LANES} wall_dispatches=11 marked_dispatches=14 warmups={WARMUPS} runs={RUNS} median_us[q1,q3]",
        start.elapsed().as_secs_f64() * 1000.,
        queue.get_timestamp_period()
    );
    let timer = Timer::new(&device);
    for case in [
        Case::Idle,
        Case::Sparse,
        Case::Single,
        Case::Contested,
        Case::Independent,
        Case::Fan,
    ] {
        let scenes = [true, false].map(|whole| Scene::new(case, whole, SURFACES));
        if matches!(case, Case::Independent) {
            println!("Independent accepts different numbers of edits per round");
        }
        let rounds = scenes.each_ref().map(|s| {
            let start = Instant::now();
            let input = Input::upload(&device, &s.original, &s.refs, &s.requests);
            let r = Round::bind(&device, input, &program);
            let setup = start.elapsed().as_secs_f64() * 1000.;
            let [source, temp, copy, clear] = memory(&r);
            let local_faces: u32 = s.original.topology.layout().meshes().iter().map(|d| d.face_count).sum();
            let global_faces = s.refs[0].elements[FACE].len() * s.refs.len();
            println!(
                "{case:?} surfaces={} patches={} faces={local_faces}/{global_faces} host_setup_once_ms={setup:.2} input_B={source} temp_B={temp} copy_B={copy} clear_B={clear} wins={} conflicts={}",
                r.n, r.m, s.wins, s.conflicts
            );
            r
        });
        let check = || {
            for (s, r) in scenes.iter().zip(&rounds) {
                s.check(&device, &queue, r);
            }
        };
        let labels = ["one_patch", "four_patches"];
        let markers = rounds.each_ref().map(|r| timer.bind(&device, r));
        // Exercise the separate timestamp path on fresh buffers. It
        // must not succeed by reusing a previous ordinary round's data.
        for (r, marker) in rounds.iter().zip(&markers) {
            timer.sample(&device, &queue, r, marker);
        }
        check();
        compare(labels, ["encode_submit", "wall"], |i| {
            wall(&device, &queue, |e| rounds[i].encode(e))
        });
        check();
        compare(
            labels,
            [
                "pre_begin",
                "clear_copy",
                "bid_resolve",
                "predict",
                "stage",
                "post",
                "publish_read",
                "gpu_marked",
            ],
            |i| timer.sample(&device, &queue, &rounds[i], &markers[i]),
        );
        check();
    }
}
