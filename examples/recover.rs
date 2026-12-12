//! Recover a protected segment between existing vertices of a planar mesh.
//! Run with `cargo run --release --no-default-features --features flat-gpu --example recover`.
#[path = "support/workgroup.rs"]
mod support;
#[cfg(test)]
#[path = "support/recover_tests.rs"]
mod tests;

use mopmesh::{
    flat::{
        Batch, INVALID, MeshDesc, MeshInput, ValidationReport,
        gpu::{GpuBatch, Validator},
    },
    wgpu,
};
use support::{Kernel, storage};
use workgroup::config::WorkgroupConfig;

#[derive(Clone)]
struct Input {
    points: Vec<[i32; 2]>,
    faces: Vec<[u32; 3]>,
    ends: [u32; 2],
    protected: Vec<([u32; 2], u32)>,
}

// Neither end of this strip admits a flip initially. The first flip
// replaces one crossing by another before the corridor can shrink.
fn corridor() -> Input {
    Input {
        points: vec![[0, 0], [10, 0], [2, 1], [5, 10], [5, -10], [8, -1]],
        faces: vec![[0, 4, 2], [2, 4, 3], [3, 4, 5], [3, 5, 1]],
        ends: [0, 1],
        protected: vec![([0, 4], 17)],
    }
}

const FEATURE: u32 = 42;

fn edge(batch: &Batch, d: MeshDesc, e: u32) -> [u32; 2] {
    let at = (d.ev + 2 * e) as usize;
    [batch.words()[at], batch.words()[at + 1]]
}

struct Scene {
    batch: Batch,
    points: Vec<[i32; 2]>,
    labels: Vec<u32>,
    requests: Vec<[u32; 4]>,
}

impl Scene {
    fn new(inputs: &[Input], budget: u32) -> Self {
        let meshes = inputs
            .iter()
            .map(|input| MeshInput::new(input.points.len() as u32, &input.faces))
            .collect::<Vec<_>>();
        let batch = Batch::build(&meshes).unwrap();
        let mut labels = vec![0; batch.layout().sizes().rows.edges.max(1) as usize];
        let mut requests = Vec::new();
        for (input, &d) in inputs.iter().zip(batch.layout().meshes()) {
            for &(mut pair, value) in &input.protected {
                pair.sort_unstable();
                let e = (0..d.edge_count)
                    .find(|&e| {
                        let mut old = edge(&batch, d, e);
                        old.sort_unstable();
                        pair == old
                    })
                    .unwrap();
                labels[(d.edge_base + e) as usize] = value;
            }
            requests.push([input.ends[0], input.ends[1], FEATURE, budget]);
        }
        Self {
            batch,
            points: inputs
                .iter()
                .flat_map(|x| x.points.iter().copied())
                .collect(),
            labels,
            requests,
        }
    }
}

struct App {
    device: wgpu::Device,
    queue: wgpu::Queue,
    module: wgpu::ShaderModule,
    validator: Validator,
}

#[derive(Debug, PartialEq, Eq)]
struct Output {
    batch: Batch,
    labels: Vec<u32>,
    results: Vec<[u32; 3]>, // status, recovered edge or INVALID, committed flips
}

impl App {
    fn new() -> Self {
        let (device, queue) = support::device();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("recover segments"),
            source: wgpu::ShaderSource::Wgsl(support::shader("recover").into()),
        });
        let validator = Validator::new(&device, 64).unwrap();
        Self {
            device,
            queue,
            module,
            validator,
        }
    }

    // A small budget allows resuming the request in another dispatch.
    // Copies of intermediate states are for diagnostics only.
    fn run(&self, scene: &Scene, lanes: u32, rounds: usize) -> Vec<Output> {
        let device = &self.device;
        let gpu = GpuBatch::upload(device, &scene.batch).unwrap();
        let check = self.validator.for_batch(&gpu).unwrap();
        let points = storage(device, "points", &scene.points);
        let labels = storage(device, "feature labels", &scene.labels);
        let requests = storage(device, "segments", &scene.requests);
        let n = scene.requests.len();
        let results = storage(device, "results", &vec![[INVALID; 3]; n]);
        let pass = Kernel::new(
            device,
            &self.module,
            "recover",
            Some(WorkgroupConfig::linear(lanes)),
        )
        .bind(&[
            (0, gpu.mesh()),
            (1, check.reports()),
            (2, &points),
            (3, &labels),
            (4, &requests),
            (5, &results),
        ]);
        let buffers = [gpu.mesh(), &labels, &results, check.reports()];
        let stride: u64 = buffers.iter().map(|b| b.size()).sum();
        let history = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("segment snapshots"),
            size: stride * rounds as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        check.encode(&mut encoder);
        let mut offset = 0;
        for _ in 0..rounds {
            pass.encode(&mut encoder, n as u32);
            check.encode(&mut encoder);
            for b in buffers {
                encoder.copy_buffer_to_buffer(b, 0, &history, offset, b.size());
                offset += b.size();
            }
        }
        let words = support::finish(device, &self.queue, encoder, &[&history]);
        let mut tail = words.as_slice();
        let mut output = Vec::new();
        for _ in 0..rounds {
            let batch =
                Batch::from_words(support::take(&mut tail, scene.batch.words().len())).unwrap();
            let labels = support::take(&mut tail, scene.labels.len());
            let results = support::take(&mut tail, n);
            let reports: Vec<[u32; ValidationReport::WORDS]> = support::take(&mut tail, n);
            for r in reports {
                let report = ValidationReport::from_words(&r).unwrap();
                assert!(report.valid(), "{report:?}");
            }
            output.push(Output {
                batch,
                labels,
                results,
            });
        }
        assert!(tail.is_empty());
        output
    }
}

fn main() {
    let open = corridor();
    let mut blocked = open.clone();
    blocked.protected.push(([3, 4], 13));
    let scene = Scene::new(&[open, blocked], 2);
    let output = App::new().run(&scene, 64, 2);
    for (i, out) in output.iter().enumerate() {
        let [status, id, flips] = out.results[0];
        println!(
            "round {}   flips {flips}   status {status}   protected neighbor unchanged",
            i + 1
        );
        assert_eq!(out.results[1], [7, INVALID, 0]);
        assert_eq!(flips, 2);
        if i == 0 {
            assert_eq!([status, id], [1, INVALID]);
        } else {
            assert_eq!(status, 0);
            let desc = out.batch.layout().meshes()[0];
            assert_eq!(out.labels[(desc.edge_base + id) as usize], FEATURE);
            let mut pair = edge(&out.batch, desc, id);
            pair.sort_unstable();
            assert_eq!(pair, [0, 1]);
        }
    }
}
