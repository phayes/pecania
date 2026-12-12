//! Single and concurrent edge contractions per mesh. This example is purely
//! combinatorial. A placement policy must also check geometry and seams.
//! cargo run --release --no-default-features --features flat-gpu --example contract
#[path = "support/coarsen.rs"]
mod coarsen;
#[path = "support/workgroup.rs"]
mod support;
#[cfg(test)]
#[path = "support/contract_tests.rs"]
mod tests;

use mopmesh::{
    flat::{
        Batch, MeshInput, ValidationReport, ValidationRules,
        gpu::{GpuBatch, Validator},
    },
    wgpu,
};
use support::{Pass, storage, take};
use workgroup::config::WorkgroupConfig;

struct Scene {
    topology: Batch,
    // Local ID of row i, row of local ID i, generation of local ID i.
    handles: Vec<[u32; 3]>,
    // Preserve a label plus three per-corner samples. Positions, UVs,
    // crease flags etc. would need their own application-specific policy.
    labels: Vec<[u32; 4]>,
    bases: Vec<u32>,
}

impl Scene {
    fn new(topology: Batch) -> Self {
        let mut handles = vec![];
        let mut labels = vec![];
        let mut bases = vec![];
        for d in topology.layout().meshes() {
            bases.push(u32::try_from(handles.len()).unwrap());
            for capacity in [d.vertex_capacity, d.edge_capacity, d.face_capacity] {
                for i in 0..capacity {
                    handles.push([i, i, 0]);
                    let k = u32::try_from(labels.len()).unwrap();
                    labels.push([k, 3 * k, 3 * k + 1, 3 * k + 2]);
                }
            }
        }
        assert!(handles.len() <= u32::MAX as usize / 3);
        Self {
            topology,
            handles,
            labels,
            bases,
        }
    }
}

// Each request contains a stable edge ID, generation, expected topology
// revision and a bit selecting the second endpoint. The host supplies
// table bases from its checked allocation, independently of the requests.
fn run(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    input: &Scene,
    requests: &[[u32; 4]],
    lanes: u32,
) -> (Scene, Vec<[u32; 4]>) {
    let count = input.bases.len();
    assert_eq!(requests.len(), count);
    let requests: Vec<_> = requests
        .iter()
        .zip(&input.bases)
        .map(|(&[e, g, r, k], &base)| [e, g, r, k, base])
        .collect();
    execute(device, queue, input, &requests, lanes, "contract", None)
}

fn execute<T: bytemuck::Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    input: &Scene,
    requests: &[T],
    lanes: u32,
    name: &str,
    scratch: Option<usize>,
) -> (Scene, Vec<[u32; 4]>) {
    let count = input.bases.len();
    let gpu = GpuBatch::upload(device, &input.topology).unwrap();
    let handles = storage(device, "stable IDs", &input.handles);
    let labels = storage(device, "labels and corner data", &input.labels);
    let jobs = storage(device, "requests", requests);
    let reports = storage(device, "collapse results", &vec![[1u32; 4]; count]);
    let validator = Validator::with_rules(device, lanes, ValidationRules::simplicial()).unwrap();
    let check = validator.for_batch(&gpu).unwrap();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(name),
        source: wgpu::ShaderSource::Wgsl(support::shader(name).into()),
    });
    let workspace =
        scratch.map(|n| storage(device, "temporary maps and ranks", &vec![0u32; n.max(1)]));
    let mut bindings = vec![
        (0, gpu.mesh()),
        (1, gpu.claims()),
        (2, &handles),
        (3, &labels),
        (4, &jobs),
        (5, check.reports()),
        (6, &reports),
    ];
    let mut config = WorkgroupConfig::linear(lanes);
    if let Some(ref buffer) = workspace {
        bindings.push((7, buffer));
        config = config.with_scratch_words(lanes);
    }
    let edit = Pass::new(device, &module, name, Some(config), &bindings);
    let mut encoder = device.create_command_encoder(&Default::default());
    check.encode(&mut encoder);
    edit.encode(&mut encoder, count as u32);
    check.encode(&mut encoder);
    let output = support::finish(
        device,
        queue,
        encoder,
        &[gpu.mesh(), &handles, &labels, &reports, check.reports()],
    );
    let mut words = output.as_slice();
    let topology =
        Batch::from_words(take::<u32>(&mut words, input.topology.words().len())).unwrap();
    let handles = take(&mut words, input.handles.len());
    let labels = take(&mut words, input.labels.len());
    let results = take(&mut words, count);
    for slot in take::<[u32; ValidationReport::WORDS]>(&mut words, count) {
        assert!(ValidationReport::from_words(&slot).unwrap().valid());
    }
    assert!(words.is_empty());
    (
        Scene {
            topology,
            handles,
            labels,
            bases: input.bases.clone(),
        },
        results,
    )
}

fn main() {
    let (device, queue) = support::device();
    coarsen::demo(&device, &queue);
    let quad = MeshInput::new(4, &[[0, 1, 2], [0, 2, 3]]);
    let scene = Scene::new(Batch::build(&[quad, quad]).unwrap());
    // Boundary edge 0 can contract. Interior diagonal 2 is a boundary chord.
    let (out, results) = run(&device, &queue, &scene, &[[0, 0, 0, 0], [2, 0, 0, 0]], 64);
    assert_eq!(results[0], [1, 1, 0, 0]);
    assert_eq!(results[1], [7, 0, 0, 0]);
    for (m, d) in out.topology.layout().meshes().iter().enumerate() {
        println!(
            "Mesh {m} has {} vertices, {} edges, {} faces at revision {}",
            d.vertex_count, d.edge_count, d.face_count, d.revision
        );
    }
}

#[cfg(test)]
#[path = "support/recycle_tests.rs"]
mod recycle_tests;

#[cfg(test)]
#[path = "support/coarsen_tests.rs"]
mod coarsen_tests;

#[cfg(test)]
#[path = "support/project_tests.rs"]
mod project_tests;
