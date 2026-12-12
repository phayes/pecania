//! Subdivide labeled interior and boundary edges in a single batch.
//! Run with `cargo run --release --example split`.
#[path = "support/workgroup.rs"]
mod support;
#[cfg(test)]
#[path = "support/split_tests.rs"]
mod tests;

use bytemuck::{Pod, Zeroable};
use mopmesh::{
    ElementKind, wgpu,
    workgroup::{
        Batch, Counts, INVALID, MeshInput, ValidationReport,
        gpu::{AttributeCopy, GpuBatch, Runtime, ValidationPass},
    },
};
use support::{Kernel, storage};
use workgroup::config::WorkgroupConfig;

// Positions on a common integer grid. One kind of split per mesh in a
// round so every admitted edit in that mesh has the same cost.
#[derive(Clone)]
struct Input {
    points: Vec<[i32; 2]>,
    triangles: Vec<[u32; 3]>,
    boundary: bool,
    room: u32,
}

fn square(boundary: bool) -> Input {
    Input {
        points: vec![[0, 0], [6, 0], [6, 6], [0, 6]],
        triangles: vec![[0, 1, 2], [0, 2, 3]],
        boundary,
        room: 1,
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq, Eq)]
struct Vertex {
    point: [i32; 2],
    locked: u32,
    dirty: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq, Eq)]
struct Edge {
    feature: u32,
    dirty: u32,
    key: [u32; 2],
    request: u32,
    point: [i32; 2],
    samples: [u32; 2],
    // Consume the following provenance only when the status is DONE.
    vertex: u32,
    other: u32,
    spokes: [u32; 2],
    children: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq, Eq)]
struct Face {
    corners: [u32; 3],
    material: u32,
    locked: u32,
    dirty: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq, Eq)]
struct Round {
    ranked: u32,
    boundary: u32,
    ok: u32,
    eligible: u32,
    admitted: u32,
    missing: u32,
    original_edges: u32,
    limited_by: u32,
    short_live: u32,
    refusal: u32,
    revision: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Attributes {
    vertices: Vec<Vertex>,
    edges: Vec<Edge>,
    faces: Vec<Face>,
    rounds: Vec<Round>,
}

#[derive(Clone)]
struct Scene {
    batch: Batch,
    data: Attributes,
}

impl Scene {
    fn new(inputs: &[Input]) -> Self {
        let meshes: Vec<_> = inputs
            .iter()
            .map(|src| {
                let count = u32::try_from(src.points.len()).unwrap();
                let sides = if src.boundary { 1 } else { 2 };
                MeshInput::new(count, &src.triangles).with_spare(Counts {
                    vertices: src.room,
                    edges: src.room.checked_mul(sides + 1).unwrap(),
                    faces: src.room.checked_mul(sides).unwrap(),
                })
            })
            .collect();
        let batch = Batch::build(&meshes).unwrap();
        let n = batch.layout().sizes().rows;
        let mut vertices = vec![
            Vertex {
                locked: INVALID,
                ..Default::default()
            };
            n.vertices.max(1) as usize
        ];
        let mut edges = vec![
            Edge {
                feature: INVALID,
                ..Default::default()
            };
            n.edges.max(1) as usize
        ];
        let mut faces = vec![
            Face {
                material: INVALID,
                ..Default::default()
            };
            n.faces.max(1) as usize
        ];
        let mut rounds = vec![Round::default(); inputs.len().max(1)];
        for (m, d) in batch.layout().meshes().iter().enumerate() {
            rounds[m].boundary = u32::from(inputs[m].boundary);
            for (i, &point) in inputs[m].points.iter().enumerate() {
                vertices[d.vertex_base as usize + i] = Vertex {
                    point,
                    ..Default::default()
                };
            }
            for i in 0..d.edge_count {
                edges[(d.edge_base + i) as usize] = Edge::default();
            }
            for i in 0..d.face_count {
                let f = d.face_base + i;
                faces[f as usize] = Face {
                    corners: [3 * f, 3 * f + 1, 3 * f + 2],
                    material: f,
                    ..Default::default()
                };
            }
        }
        Self {
            batch,
            data: Attributes {
                vertices,
                edges,
                faces,
                rounds,
            },
        }
    }

    fn request(&mut self, mesh: usize, edge: u32, point: [i32; 2], feature: u32) {
        let d = self.batch.layout().meshes()[mesh];
        assert!(edge < d.edge_count);
        let target = &mut self.data.edges[self.batch.layout().edge_row(mesh, edge).unwrap()];
        assert_eq!(target.request, 0);
        target.request = if feature == 0 { 1 } else { 2 };
        target.feature = feature;
        target.point = point;
        // The new point has a different chart value on each side.
        target.samples = [100, 200];
    }

    // Reserve space for one additional interior split per mesh, which
    // also moves every following mesh's bases in this packed example.
    fn expanded(&self) -> Vec<Counts> {
        self.batch
            .layout()
            .meshes()
            .iter()
            .map(|d| Counts {
                vertices: d.vertex_capacity + 1,
                edges: d.edge_capacity + 3,
                faces: d.face_capacity + 2,
            })
            .collect()
    }
}

struct App {
    device: wgpu::Device,
    queue: wgpu::Queue,
    module: wgpu::ShaderModule,
    runtime: Runtime,
}

const DONE: u32 = 7;

#[derive(Debug, PartialEq, Eq)]
struct Output {
    batch: Batch,
    data: Attributes,
    edits: Vec<u32>,
}

impl Output {
    fn status(&self, m: usize, e: u32) -> u32 {
        let result = self.data.rounds[m];
        assert_eq!(result.ok, 1);
        assert!(e < result.original_edges);
        let d = self.batch.layout().meshes()[m];
        self.edits[(d.edit_base + e) as usize]
    }
}

// One allocation. Rebuild validation and split bindings when it moves.
struct Storage {
    gpu: GpuBatch,
    check: ValidationPass,
    vertices: wgpu::Buffer,
    edges: wgpu::Buffer,
    faces: wgpu::Buffer,
    rounds: wgpu::Buffer,
}

impl Storage {
    fn upload(app: &App, scene: &Scene) -> Self {
        let gpu = app.runtime.upload(&scene.batch).unwrap();
        let data = &scene.data;
        Self {
            check: gpu.validate().unwrap(),
            gpu,
            vertices: storage(&app.device, "vertices", &data.vertices),
            edges: storage(&app.device, "edges", &data.edges),
            faces: storage(&app.device, "faces", &data.faces),
            rounds: storage(&app.device, "rounds", &data.rounds),
        }
    }

    fn encode(&self, encoder: &mut wgpu::CommandEncoder, kernel: &Kernel) {
        self.check.encode(encoder);
        let n = self.gpu.layout().meshes().len();
        if n != 0 {
            kernel
                .bind(&[
                    (0, self.gpu.mesh()),
                    (1, self.gpu.claims()),
                    (2, self.gpu.edits()),
                    (3, self.check.reports()),
                    (4, &self.vertices),
                    (5, &self.edges),
                    (6, &self.faces),
                    (7, &self.rounds),
                ])
                .encode(encoder, n as u32);
        }
        // Validation only borrows claim storage. Decisions in edits survive.
        self.check.encode(encoder);
    }

    // Only faces may be short here. The first round guarded every write
    // with growth_bindings and every live input had to exist at upload.
    fn grow_for_retry(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        capacities: &[Counts],
    ) -> Self {
        fn array<T: Pod>(device: &wgpu::Device, n: u32) -> wgpu::Buffer {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(std::any::type_name::<T>()),
                size: u64::from(n.max(1)) * size_of::<T>() as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        }
        let n = self.gpu.layout().grow_to(capacities).unwrap().sizes().rows;
        let vertices = array::<Vertex>(device, n.vertices);
        let edges = array::<Edge>(device, n.edges);
        let faces = array::<Face>(device, n.faces);
        let rounds = array::<Round>(device, capacities.len() as u32);
        let full = [
            AttributeCopy {
                kind: ElementKind::Vertex,
                row_bytes: size_of::<Vertex>() as u32,
                source: &self.vertices,
                destination: &vertices,
            },
            AttributeCopy {
                kind: ElementKind::Edge,
                row_bytes: size_of::<Edge>() as u32,
                source: &self.edges,
                destination: &edges,
            },
        ];
        let prefix = AttributeCopy {
            kind: ElementKind::Face,
            row_bytes: size_of::<Face>() as u32,
            source: &self.faces,
            destination: &faces,
        };
        let growth = self
            .gpu
            .prepare_growth_with_prefixes(capacities, &full, &[prefix])
            .unwrap();
        let gpu = growth.encode(encoder);

        // Carry the previous reports and their matching decisions together.
        // Only original_edges decisions per mesh are live. Copy the upper
        // bound to avoid a trip to the CPU. Claims and ranks are rebuilt.
        encoder.copy_buffer_to_buffer(&self.rounds, 0, &rounds, 0, rounds.size());
        for (old, new) in self.gpu.layout().meshes().iter().zip(gpu.layout().meshes()) {
            if old.edge_capacity != 0 {
                encoder.copy_buffer_to_buffer(
                    self.gpu.edits(),
                    u64::from(old.edit_base) * 4,
                    gpu.edits(),
                    u64::from(new.edit_base) * 4,
                    u64::from(old.edge_capacity) * 4,
                );
            }
        }
        Self {
            check: gpu.validate().unwrap(),
            gpu,
            vertices,
            edges,
            faces,
            rounds,
        }
    }

    fn buffers(&self) -> [&wgpu::Buffer; 7] {
        [
            self.gpu.mesh(),
            &self.vertices,
            &self.edges,
            &self.faces,
            &self.rounds,
            self.gpu.edits(),
            self.check.reports(),
        ]
    }

    fn output(&self, words: &mut &[u32]) -> Output {
        fn read<T: Pod>(words: &mut &[u32], buffer: &wgpu::Buffer) -> Vec<T> {
            support::take(words, buffer.size() as usize / size_of::<T>())
        }
        let batch = Batch::from_words(read(words, self.gpu.mesh())).unwrap();
        let data = Attributes {
            vertices: read(words, &self.vertices),
            edges: read(words, &self.edges),
            faces: read(words, &self.faces),
            rounds: read(words, &self.rounds),
        };
        let edits = read(words, self.gpu.edits());
        let reports: Vec<u32> = read(words, self.check.reports());
        for slot in reports
            .as_chunks::<{ ValidationReport::WORDS }>()
            .0
            .iter()
            .take(self.check.len() as usize)
        {
            let report = ValidationReport::from_words(slot).unwrap();
            assert!(report.valid(), "{report:?}");
        }
        Output { batch, data, edits }
    }
}

impl App {
    fn new() -> Self {
        let (device, queue) = support::device();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("subdivide edges"),
            source: wgpu::ShaderSource::Wgsl(support::shader("split").into()),
        });
        Self {
            runtime: Runtime::new(&device),
            device,
            queue,
            module,
        }
    }

    fn kernel(&self, entry: &str, config: WorkgroupConfig) -> Kernel {
        Kernel::new(&self.device, &self.module, entry, Some(config))
    }

    fn run(&self, scene: &Scene, config: WorkgroupConfig) -> Output {
        let input = Storage::upload(self, scene);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        input.encode(&mut encoder, &self.kernel("split", config));
        let words = support::finish(&self.device, &self.queue, encoder, &input.buffers());
        input.output(&mut words.as_slice())
    }

    // Preselect the new capacities on the host. The GPU decides which
    // requests to retry. Read both snapshots only after the second round.
    fn run_with_retry(
        &self,
        scene: &Scene,
        config: WorkgroupConfig,
        capacities: &[Counts],
    ) -> (Output, Output) {
        let first = Storage::upload(self, scene);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        first.encode(&mut encoder, &self.kernel("split", config));
        let grown = first.grow_for_retry(&self.device, &mut encoder, capacities);
        grown.encode(&mut encoder, &self.kernel("retry", config));
        let buffers = [first.buffers(), grown.buffers()].concat();
        let words = support::finish(&self.device, &self.queue, encoder, &buffers);
        let mut rest = words.as_slice();
        let outputs = (first.output(&mut rest), grown.output(&mut rest));
        assert!(rest.is_empty());
        outputs
    }
}

fn main() {
    let mut scene = Scene::new(&[square(false), square(true)]);
    let diagonal = scene.batch.mesh(0).unwrap().edge_between(0, 2).unwrap();
    let boundary = scene.batch.mesh(1).unwrap().edge_between(0, 1).unwrap();
    scene.request(0, diagonal, [3, 3], 17);
    scene.request(1, boundary, [3, 0], 42);
    let app = App::new();
    let config = WorkgroupConfig::linear(64);
    let output = app.run(&scene, config);
    for (m, edge) in [diagonal, boundary].into_iter().enumerate() {
        assert_eq!(output.status(m, edge), DONE);
        let d = output.batch.layout().meshes()[m];
        let row = output.data.edges[(d.edge_base + edge) as usize];
        assert_eq!(
            row.feature,
            output.data.edges[(d.edge_base + row.other) as usize].feature
        );
        println!(
            "mesh {m}   edge {edge} split at vertex {}   both halves keep feature {}   {} faces",
            row.vertex, row.feature, d.face_count
        );
    }

    // Repeat with one face missing from the boundary mesh's spare rows.
    scene.data.faces.pop();
    let (first, retry) = app.run_with_retry(&scene, config, &scene.expanded());
    assert_eq!(first.status(0, diagonal), DONE);
    assert_eq!(first.data.rounds[1].limited_by, 32); // GROWTH_FACE_VALUES
    assert_eq!(retry.data.rounds[0].admitted, 0);
    assert_eq!(retry.status(1, boundary), DONE);
    let row = |out: &Output| out.data.edges[out.batch.layout().edge_row(1, boundary).unwrap()];
    assert_eq!(row(&retry), row(&output));
    println!("Grew face storage and retried only the boundary split in one submission.");
}
