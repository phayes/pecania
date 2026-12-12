//! Bounded endpoint simplification. Each mesh has a separate cost budget.
//! cargo run --release --no-default-features --features flat-gpu --example simplify
#[path = "support/scene.rs"]
mod scene;
#[path = "support/workgroup.rs"]
mod support;

use bytemuck::{Pod, Zeroable};
use mopmesh::{
    flat::{
        Batch, Counts, MeshInput, ValidationReport, ValidationRules,
        gpu::{GpuBatch, Validator},
    },
    wgpu,
};
use scene::Scene;
use support::{Pass, storage, take};
use workgroup::config::WorkgroupConfig;

const RUNNING: u32 = 1;
const SETTLED: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
struct Control {
    budget: u32,
    weight: u32,
    status: u32,
    rounds: u32,
    contracted: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
struct Quality {
    samples: [u32; 4],
    continuous: [u32; 4],
}

struct Output {
    quality: Vec<Quality>,
    scene: Scene,
    states: Vec<Control>,
    #[cfg(test)]
    trace: Vec<Vec<[u32; 4]>>,
    #[cfg(test)]
    clusters: Vec<[u32; 24]>,
}

// A caller-owned planar input. A material break runs down the middle
// column. Heights and luminance vary independently across each side.
fn terrain(sides: &[u32]) -> Scene {
    let faces: Vec<Vec<_>> = sides
        .iter()
        .map(|&side| {
            assert!((3..=45).contains(&side) && side % 2 == 1);
            let mut triangles = vec![];
            for y in 0..side - 1 {
                for x in 0..side - 1 {
                    let i = y * side + x;
                    triangles.extend([[i, i + 1, i + 1 + side], [i, i + 1 + side, i + side]]);
                }
            }
            triangles
        })
        .collect();
    let inputs: Vec<_> = faces
        .iter()
        .zip(sides)
        .map(|(f, &n)| {
            MeshInput::new(n * n, f).with_spare(Counts {
                vertices: 3,
                edges: 7,
                faces: 4,
            })
        })
        .collect();
    let mut scene = Scene::new(Batch::build(&inputs).unwrap());
    scene.labels.fill([0; 4]);
    for (m, d) in scene.topology.layout().meshes().iter().enumerate() {
        let n = sides[m];
        let vb = scene.bases[m] as usize;
        let eb = vb + d.vertex_capacity as usize;
        let fb = eb + d.edge_capacity as usize;
        for i in 0..d.vertex_count {
            let (x, y) = (i % n, i / n);
            let z = 12 + x.abs_diff(n / 2) + (x * x + y * y + x * y) % 5;
            let luma = if y < n / 2 { 24 } else { 220 };
            let pinned = u32::from(x == 1 && y == 1);
            scene.labels[vb + i as usize] = [x, y, z, (luma << 8) | pinned];
        }
        for e in 0..d.edge_count {
            let at = (d.ev + 2 * e) as usize;
            let line = scene.topology.words()[at..at + 2]
                .iter()
                .all(|v| v % n == n / 2);
            scene.labels[eb + e as usize] = [if line { 42 } else { 0 }, 0, 0, 0];
        }
        for (f, t) in faces[m].iter().enumerate() {
            let material = if t.iter().any(|v| v % n < n / 2) {
                7
            } else {
                13
            };
            scene.labels[fb + f] = [material, 0, 0, 0];
        }
    }
    scene
}

// The checked scene owns the initial full-capacity handle permutations
// and the disjoint attribute allocations. This example only shrinks them.
fn run(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    input: &Scene,
    settings: &[[u32; 2]],
    lanes: u32,
    limit: u32,
) -> Output {
    record(
        device,
        queue,
        input,
        settings,
        lanes,
        limit,
        |_, _, _, _| {},
    )
}

// The hook lets tests invalidate a validation report before or after
// applying a round, without introducing a CPU wait between passes.
fn record(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    input: &Scene,
    settings: &[[u32; 2]],
    lanes: u32,
    limit: u32,
    inspect: impl Fn(u32, bool, &mut wgpu::CommandEncoder, &wgpu::Buffer),
) -> Output {
    let count = input.bases.len();
    assert_eq!(count, settings.len());
    let groups = u32::try_from(count).unwrap();
    let vertices = input.topology.layout().sizes().rows.vertices as usize;
    let gpu = GpuBatch::upload(device, &input.topology).unwrap();
    let mut headers = vec![[0u32; 4]; count];
    let mut workspace = 3 * input.handles.len();
    for (m, d) in input.topology.layout().meshes().iter().enumerate() {
        headers[m] = [
            input.bases[m],
            d.revision,
            headers.len().try_into().unwrap(),
            workspace.try_into().unwrap(),
        ];
        headers.resize(headers.len() + d.edge_count as usize, [0; 4]);
        workspace += 4 * d.edge_count as usize;
    }
    assert!(u32::try_from(workspace).is_ok() && u32::try_from(headers.len()).is_ok());
    let initial: Vec<_> = settings
        .iter()
        .map(|&[budget, weight]| Control {
            budget,
            weight,
            ..Control::zeroed()
        })
        .collect();
    let controls = storage(device, "simplification", &initial);
    let handles = storage(device, "row and stable ID", &input.handles);
    let labels = storage(device, "points, constraints, materials", &input.labels);
    let jobs = storage(device, "prioritized proposals", &headers);
    let reports = storage(
        device,
        "outcomes and lineage",
        &vec![[0u32; 4]; count + vertices],
    );
    let scratch = storage(device, "row maps and ranks", &vec![0u32; workspace]);
    let clusters = storage(
        device,
        "original incidences by vertex ID",
        &vec![[0u32; 24]; vertices],
    );
    let validator = Validator::with_rules(device, lanes, ValidationRules::simplicial()).unwrap();
    let check = validator.for_batch(&gpu).unwrap();
    let module = |name: &'static str| {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(name),
            source: wgpu::ShaderSource::Wgsl(support::shader(name).into()),
        })
    };
    let policy = module("simplify");
    let edit = module("coarsen");
    let linear = WorkgroupConfig::linear(lanes);
    let collective = linear.with_scratch_words(lanes);
    let bindings = [
        (0, gpu.mesh()),
        (1, &labels),
        (2, &jobs),
        (3, &handles),
        (4, &clusters),
        (5, &controls),
        (6, check.reports()),
    ];
    let initialize = Pass::new(device, &policy, "initialize", Some(collective), &bindings);
    let propose = Pass::new(device, &policy, "propose", Some(linear), &bindings);
    let coarsen = Pass::new(
        device,
        &edit,
        "coarsen",
        Some(collective),
        &[
            (0, gpu.mesh()),
            (1, gpu.claims()),
            (2, &handles),
            (3, &labels),
            (4, &jobs),
            (5, check.reports()),
            (6, &reports),
            (7, &scratch),
        ],
    );
    let advance = Pass::new(
        device,
        &policy,
        "advance",
        Some(linear),
        &[
            (0, gpu.mesh()),
            (2, &jobs),
            (4, &clusters),
            (5, &controls),
            (6, check.reports()),
            (7, &reports),
        ],
    );

    // Only the audit needs the original rows. Preserve a snapshot before
    // editing and run one final comparison in the same submission.
    let original = storage(device, "original topology", input.topology.words());
    let points = storage(device, "original attributes", &input.labels);
    let errors = storage(
        device,
        "height and scalar maxima",
        &vec![Quality::zeroed(); count],
    );
    let measure = Pass::new(
        device,
        &policy,
        "measure",
        Some(linear),
        &[
            (0, gpu.mesh()),
            (1, &labels),
            (2, &jobs),
            (5, &controls),
            (6, check.reports()),
            (8, &original),
            (9, &points),
            (10, &errors),
        ],
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    check.encode(&mut encoder);
    initialize.encode(&mut encoder, groups);
    #[cfg(test)]
    let mut history = Vec::new();
    for step in 0..limit {
        propose.encode(&mut encoder, groups);
        inspect(step, false, &mut encoder, check.reports());
        coarsen.encode(&mut encoder, groups);
        check.encode(&mut encoder);
        inspect(step, true, &mut encoder, check.reports());
        advance.encode(&mut encoder, groups);
        #[cfg(test)]
        {
            let snapshot = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("trace for independent replay"),
                size: reports.size(),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            encoder.copy_buffer_to_buffer(&reports, 0, &snapshot, 0, reports.size());
            history.push(snapshot);
        }
    }
    measure.encode(&mut encoder, groups);
    let buffers = vec![
        gpu.mesh(),
        &handles,
        &labels,
        &controls,
        &errors,
        check.reports(),
    ];
    #[cfg(test)]
    let buffers: Vec<_> = buffers
        .into_iter()
        .chain(&history)
        .chain([&clusters])
        .collect();
    let all = support::finish(device, queue, encoder, &buffers);
    let mut words = all.as_slice();
    let topology =
        Batch::from_words(take::<u32>(&mut words, input.topology.words().len())).unwrap();
    let handles = take(&mut words, input.handles.len());
    let labels = take(&mut words, input.labels.len());
    let states = take(&mut words, count);
    let quality = take(&mut words, count);
    for report in take::<[u32; ValidationReport::WORDS]>(&mut words, count) {
        assert!(ValidationReport::from_words(&report).unwrap().valid());
    }
    #[cfg(test)]
    let trace = (0..limit)
        .map(|_| take(&mut words, count + vertices))
        .collect();
    #[cfg(test)]
    let clusters = take(&mut words, vertices);
    assert!(words.is_empty());
    Output {
        quality,
        scene: Scene {
            topology,
            handles,
            labels,
            bases: input.bases.clone(),
        },
        states,
        #[cfg(test)]
        trace,
        #[cfg(test)]
        clusters,
    }
}

fn main() {
    let (device, queue) = support::device();
    let input = terrain(&[9, 9, 9, 13]);
    let settings = [[0, 0], [600, 0], [600, 1], [1200, 1]];
    let output = run(&device, &queue, &input, &settings, 64, 32);
    for (m, state) in output.states.iter().enumerate() {
        let before = input.topology.layout().meshes()[m];
        let after = output.scene.topology.layout().meshes()[m];
        let status = match state.status {
            RUNNING => "round limit",
            SETTLED => "settled",
            _ => panic!("mesh {m}: {state:?}"),
        };
        assert_eq!(before.vertex_count - after.vertex_count, state.contracted);
        println!(
            "Mesh {m} at cost ≤ {} and weight {} {status} after {} edits in {} rounds, {} → {} faces",
            state.budget,
            state.weight,
            state.contracted,
            state.rounds,
            before.face_count,
            after.face_count
        );
        let q = output.quality[m];
        let values = |[h, d, s, e]: [u32; 4]| {
            assert!(d > 0 && e > 0);
            (h as f64 / d as f64, s as f64 / e as f64)
        };
        let (hs, ss) = values(q.samples);
        let (h, s) = values(q.continuous);
        println!(
            "  Max height error {hs:.3} at samples, {h:.3} overall. Scalar error {ss:.3} at samples, {s:.3} overall."
        );
    }
}

#[cfg(test)]
#[path = "support/simplify_tests.rs"]
mod tests;
