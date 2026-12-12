//! Subdivide labeled interior and boundary edges in a single batch.
//! Run with `cargo run --release --example split`.
#[path = "support/workgroup.rs"]
mod support;
#[cfg(test)]
#[path = "support/split_tests.rs"]
mod tests;

use bytemuck::{Pod, Zeroable};
use mopmesh::{
    wgpu,
    workgroup::{
        Batch, Counts, INVALID, MeshInput, ValidationReport,
        gpu::{GpuBatch, Validator},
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
}

struct App {
    device: wgpu::Device,
    queue: wgpu::Queue,
    module: wgpu::ShaderModule,
    validator: Validator,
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
        self.edits[(d.edit_base + result.original_edges + e) as usize]
    }
}

impl App {
    fn new() -> Self {
        let (device, queue) = support::device();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("subdivide edges"),
            source: wgpu::ShaderSource::Wgsl(support::shader("split").into()),
        });
        let validator = Validator::new(&device, 64).unwrap();
        Self {
            device,
            queue,
            module,
            validator,
        }
    }

    fn run(&self, scene: &Scene, config: WorkgroupConfig) -> Output {
        let device = &self.device;
        let data = &scene.data;
        let gpu = GpuBatch::upload(device, &scene.batch).unwrap();
        let check = self.validator.for_batch(&gpu).unwrap();
        let vertices = storage(device, "vertices", &data.vertices);
        let edges = storage(device, "edges", &data.edges);
        let faces = storage(device, "faces", &data.faces);
        let rounds = storage(device, "rounds", &data.rounds);
        let pass = Kernel::new(device, &self.module, "split", Some(config)).bind(&[
            (0, gpu.mesh()),
            (1, gpu.claims()),
            (2, gpu.edits()),
            (3, check.reports()),
            (4, &vertices),
            (5, &edges),
            (6, &faces),
            (7, &rounds),
        ]);
        let n = gpu.layout().meshes().len();
        let mut encoder = device.create_command_encoder(&Default::default());
        check.encode(&mut encoder);
        if n != 0 {
            pass.encode(&mut encoder, n as u32);
        }
        check.encode(&mut encoder);
        let words = support::finish(
            device,
            &self.queue,
            encoder,
            &[
                gpu.mesh(),
                &vertices,
                &edges,
                &faces,
                &rounds,
                gpu.edits(),
                check.reports(),
            ],
        );

        let mut rest = words.as_slice();
        let batch = Batch::from_words(support::take(&mut rest, scene.batch.words().len())).unwrap();
        let data = Attributes {
            vertices: support::take(&mut rest, data.vertices.len()),
            edges: support::take(&mut rest, data.edges.len()),
            faces: support::take(&mut rest, data.faces.len()),
            rounds: support::take(&mut rest, data.rounds.len()),
        };
        let edits = support::take(&mut rest, gpu.edits().size() as usize / 4);
        for slot in rest
            .as_chunks::<{ ValidationReport::WORDS }>()
            .0
            .iter()
            .take(n)
        {
            let report = ValidationReport::from_words(slot).unwrap();
            assert!(report.valid(), "{report:?}");
        }
        Output { batch, data, edits }
    }
}

fn main() {
    let mut scene = Scene::new(&[square(false), square(true)]);
    let diagonal = scene.batch.mesh(0).unwrap().edge_between(0, 2).unwrap();
    let boundary = scene.batch.mesh(1).unwrap().edge_between(0, 1).unwrap();
    scene.request(0, diagonal, [3, 3], 17);
    scene.request(1, boundary, [3, 0], 42);
    let app = App::new();
    let output = app.run(&scene, WorkgroupConfig::linear(64));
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
}
