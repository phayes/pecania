//! Insert two neighboring points per quad. The second mesh has room
//! for just one insertion. Its lower-numbered face wins even though
//! the requests arrive in reverse order.
//! Run with `cargo run --release --no-default-features --features flat-gpu --example insert`.
#[path = "support/workgroup.rs"]
mod support;
#[cfg(test)]
#[path = "support/insert_tests.rs"]
mod tests;

use bytemuck::{Pod, Zeroable};
use mopmesh::{
    flat::{
        Batch, Counts, INVALID, MeshInput, ValidationReport,
        gpu::{GpuBatch, Validator},
    },
    wgpu,
};
use support::{Pass, storage};
use workgroup::config::WorkgroupConfig;

#[derive(Clone, Debug)]
struct Input {
    points: Vec<[i32; 2]>,
    triangles: Vec<[u32; 3]>,
    spare: Counts,
    requests: Vec<(u32, [i32; 2], u32)>, // local face, grid point, chart value
}

fn quad(room: u32) -> Input {
    Input {
        points: vec![[0, 0], [6, 0], [6, 6], [0, 6]],
        triangles: vec![[0, 1, 2], [0, 2, 3]],
        spare: Counts {
            vertices: room,
            edges: 3 * room,
            faces: 2 * room,
        },
        requests: vec![(1, [2, 4], 101), (0, [4, 2], 100)],
    }
}

// Application-owned storage. Each struct matches examples/shaders/insert.wesl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
struct Vertex {
    point: [i32; 2],
    locked: u32,
    dirty: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
struct Edge {
    locked: u32,
    dirty: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
struct Face {
    corners: [u32; 3],
    material: u32,
    locked: u32,
    dirty: u32,
    requested: u32,
    x: i32,
    y: i32,
    value: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
struct Record {
    parent: u32,
    vertex: u32,
    first_spoke: u32,
    first_child: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
struct Control {
    room: [u32; 4], // free vertex, edge, face and provenance rows
    ok: u32,
    missing: u32,
    eligible: u32,
    admitted: u32,
    original_faces: u32,
    refusal: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Data {
    vertices: Vec<Vertex>,
    edges: Vec<Edge>,
    faces: Vec<Face>,
    records: Vec<Record>,
    controls: Vec<Control>,
}

struct Scene {
    batch: Batch,
    data: Data,
}

impl Scene {
    fn new(inputs: &[Input]) -> Result<Self, Box<dyn std::error::Error>> {
        let meshes = inputs
            .iter()
            .map(|src| {
                Ok(
                    MeshInput::new(u32::try_from(src.points.len())?, &src.triangles)
                        .with_spare(src.spare),
                )
            })
            .collect::<Result<Vec<_>, std::num::TryFromIntError>>()?;
        let batch = Batch::build(&meshes)?;
        let len = batch.layout().sizes().rows;
        // At least one element for each bound array. Unused slots are
        // deliberately nonzero to expose missing initialization.
        let mut vertices = vec![
            Vertex {
                point: [-1, -1],
                locked: INVALID,
                dirty: INVALID
            };
            len.vertices.max(1) as usize
        ];
        let mut edges = vec![
            Edge {
                locked: INVALID,
                dirty: INVALID
            };
            len.edges.max(1) as usize
        ];
        let mut faces = vec![
            Face {
                material: INVALID,
                locked: INVALID,
                dirty: INVALID,
                ..Default::default()
            };
            len.faces.max(1) as usize
        ];
        let records = vec![
            Record {
                parent: INVALID,
                ..Default::default()
            };
            len.faces.max(1) as usize
        ];
        let controls = vec![
            Control {
                room: [INVALID; 4],
                ok: INVALID,
                ..Default::default()
            };
            inputs.len().max(1)
        ];

        for (src, d) in inputs.iter().zip(batch.layout().meshes()) {
            for (i, &point) in src.points.iter().enumerate() {
                vertices[d.vertex_base as usize + i] = Vertex {
                    point,
                    ..Default::default()
                };
            }
            for e in 0..d.edge_count {
                edges[(d.edge_base + e) as usize] = Edge::default();
            }
            let local = &mut faces[d.face_base as usize..][..d.face_count as usize];
            for (i, face) in local.iter_mut().enumerate() {
                let id = d.face_base + i as u32;
                *face = Face {
                    corners: [3 * id, 3 * id + 1, 3 * id + 2],
                    material: id,
                    ..Default::default()
                };
            }
            // Canonicalize by parent ID. Duplicates are an input error.
            for &(id, [x, y], value) in &src.requests {
                let face = local
                    .get_mut(id as usize)
                    .ok_or("request outside live faces")?;
                if face.requested != 0 {
                    return Err("duplicate request for one face".into());
                }
                face.requested = 1;
                face.x = x;
                face.y = y;
                face.value = value;
            }
        }
        Ok(Self {
            batch,
            data: Data {
                vertices,
                edges,
                faces,
                records,
                controls,
            },
        })
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Output {
    topology: Vec<u32>,
    data: Data,
    edits: Vec<u32>,
    reports: Vec<ValidationReport>,
}

// All these types have four-byte alignment on the host.
fn take<T: Pod>(words: &mut &[u32], len: usize) -> Vec<T> {
    let (head, tail) = words.split_at(len * size_of::<T>() / 4);
    *words = tail;
    bytemuck::cast_slice(head).to_vec()
}

struct Application {
    device: wgpu::Device,
    queue: wgpu::Queue,
    module: wgpu::ShaderModule,
    check: Validator,
}

impl Application {
    fn new() -> Self {
        let (device, queue) = support::device();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("interior insertion"),
            source: wgpu::ShaderSource::Wgsl(support::shader("insert").into()),
        });
        let check = Validator::new(&device, 64).unwrap();
        Self {
            device,
            queue,
            module,
            check,
        }
    }

    fn run(&self, scene: &Scene, config: WorkgroupConfig) -> Output {
        self.run_after_upload(scene, config, |_| {})
    }

    fn run_after_upload(
        &self,
        scene: &Scene,
        config: WorkgroupConfig,
        producer: impl FnOnce(&GpuBatch),
    ) -> Output {
        let device = &self.device;
        let data = &scene.data;
        let gpu = GpuBatch::upload(device, &scene.batch).unwrap();
        producer(&gpu);
        let check = self.check.for_batch(&gpu).unwrap();
        let vertices = storage(device, "vertices", &data.vertices);
        let edges = storage(device, "edges", &data.edges);
        let faces = storage(device, "faces", &data.faces);
        let records = storage(device, "provenance", &data.records);
        let controls = storage(device, "controls", &data.controls);
        let insert = Pass::new(
            device,
            &self.module,
            "insert",
            Some(config),
            &[
                (0, gpu.mesh()),
                (1, gpu.edits()),
                (2, check.reports()),
                (3, &vertices),
                (4, &edges),
                (5, &faces),
                (6, &records),
                (7, &controls),
            ],
        );
        let n = gpu.layout().meshes().len();
        let mut encoder = device.create_command_encoder(&Default::default());
        check.encode(&mut encoder);
        if n > 0 {
            insert.encode(&mut encoder, n as u32);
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
                &records,
                &controls,
                gpu.edits(),
                check.reports(),
            ],
        );
        let mut rest = words.as_slice();
        let topology = take(&mut rest, scene.batch.words().len());
        let data = Data {
            vertices: take(&mut rest, data.vertices.len()),
            edges: take(&mut rest, data.edges.len()),
            faces: take(&mut rest, data.faces.len()),
            records: take(&mut rest, data.records.len()),
            controls: take(&mut rest, data.controls.len()),
        };
        let edits = take(&mut rest, gpu.edits().size() as usize / 4);
        let reports = rest
            .as_chunks::<{ ValidationReport::WORDS }>()
            .0
            .iter()
            .take(n)
            .map(|r| ValidationReport::from_words(r).unwrap())
            .collect();
        Output {
            topology,
            data,
            edits,
            reports,
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let scene = Scene::new(&[quad(2), quad(1)])?;
    let app = Application::new();
    let out = app.run(&scene, WorkgroupConfig::linear(64));
    let updated = Batch::from_words(out.topology)?;
    for (m, d) in updated.layout().meshes().iter().enumerate() {
        let result = out.data.controls[m];
        assert!(out.reports[m].valid());
        assert_eq!(result.ok, 1);
        assert_eq!(result.admitted, [2, 1][m]);
        let records = &out.data.records[d.face_base as usize..][..result.admitted as usize];
        let parents = records.iter().map(|r| r.parent).collect::<Vec<_>>();
        println!(
            "mesh {m}   inserted in {parents:?}   {} vertices, {} edges, {} faces   revision {}",
            d.vertex_count, d.edge_count, d.face_count, d.revision
        );
    }
    Ok(())
}
