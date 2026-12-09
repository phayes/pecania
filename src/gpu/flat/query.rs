//! The crate's query kernel on the packed flat layout
//! (`runtime_shaders/flat_query.wesl`), linked with `mesh_read_only` so the
//! mesh is bound read-only, and a runner that uploads one batch, dispatches
//! both entry points and reads every output back.
use super::kernel::{compile_with, read_words};
use crate::gpu::pipeline;
use wesl::Mangler;
use wgpu::util::DeviceExt;

/// What output rows hold before the kernel runs, so rows it must not write
/// can be told apart.
pub const UNWRITTEN: u32 = 0xdead_beef;

/// The query kernel's two pipelines for one workgroup size.
pub struct QueryKernel {
    geometry: wgpu::ComputePipeline,
    topology: wgpu::ComputePipeline,
}

impl QueryKernel {
    /// The kernel with `lanes` per workgroup.
    pub fn new(device: &wgpu::Device, lanes: u32) -> Self {
        Self::from_wgsl(device, &Self::wgsl(), lanes)
    }

    /// The kernel's WGSL, linked with `mesh_read_only`.
    pub fn wgsl() -> String {
        compile_with("flat_query", &[("mesh_read_only", true)])
    }

    /// A kernel with the entry points and bindings of `flat_query.wesl`,
    /// from linked `wgsl`, with `lanes` per workgroup.
    pub fn from_wgsl(device: &wgpu::Device, wgsl: &str, lanes: u32) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("flat query"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let size = wesl::mangler::EscapeMangler.mangle(
            &"nibe_gpu::workgroup::context".parse().unwrap(),
            "WORKGROUP_SIZE",
        );
        let constants = [(size.as_str(), f64::from(lanes))];
        let entry = |name: &str| {
            pipeline::compute_pipeline_with(
                device,
                "flat query",
                &module,
                name,
                None,
                wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
            )
        };
        Self {
            geometry: entry("geometry"),
            topology: entry("topology"),
        }
    }
}

/// The settings of one run; `Params` in the shader.
#[derive(Clone, Copy, Debug)]
pub struct QueryParams {
    /// Meshes the kernel is told about; one workgroup is dispatched for each.
    pub mesh_count: u32,
    /// Steps each walk and existing-edge check may take.
    pub limit: u32,
    /// How far each smoothed vertex moves towards its neighbours' mean.
    pub lambda: f32,
}

/// Every output of one run, as read back.
#[derive(Clone, Debug, PartialEq)]
pub struct QueryOutputs {
    /// Two rows per face row: centroid and area, then normal.
    pub face_geometry: Vec<[f32; 4]>,
    pub vertex_normals: Vec<[f32; 4]>,
    pub smoothed: Vec<[f32; 4]>,
    /// Eight words per vertex row.
    pub vertex_info: Vec<u32>,
    /// Four words per face row.
    pub face_info: Vec<u32>,
    /// Four words per edge row.
    pub edge_info: Vec<u32>,
}

impl QueryOutputs {
    /// The outputs as `run` fills them before the kernel runs, for
    /// `vertex_rows`, `face_rows` and `edge_rows` rows of the caller's
    /// arrays.
    pub fn unwritten(vertex_rows: usize, face_rows: usize, edge_rows: usize) -> Self {
        let rows = |n: usize| vec![[f32::from_bits(UNWRITTEN); 4]; n.max(1)];
        Self {
            face_geometry: rows(2 * face_rows),
            vertex_normals: rows(vertex_rows),
            smoothed: rows(vertex_rows),
            vertex_info: vec![UNWRITTEN; (8 * vertex_rows).max(1)],
            face_info: vec![UNWRITTEN; (4 * face_rows).max(1)],
            edge_info: vec![UNWRITTEN; (4 * edge_rows).max(1)],
        }
    }

    /// Every output as raw words, for exact comparison: NaN values compare
    /// by their bits.
    pub fn words(&self) -> Vec<u32> {
        let mut out: Vec<u32> = Vec::new();
        for floats in [&self.face_geometry, &self.vertex_normals, &self.smoothed] {
            out.extend_from_slice(bytemuck::cast_slice(floats));
        }
        for words in [&self.vertex_info, &self.face_info, &self.edge_info] {
            out.extend_from_slice(words);
        }
        out
    }
}

/// Rows of the caller's per-face and per-edge arrays the outputs have room
/// for: every mesh's base plus its capacity.
#[derive(Clone, Copy, Debug)]
pub struct OutputRows {
    pub faces: usize,
    pub edges: usize,
}

/// Uploads `mesh` and `positions`, runs both entry points of `kernel` with
/// `params`, and reads every output back. The outputs start as
/// [`QueryOutputs::unwritten`] with `positions.len()` vertex rows and
/// `rows`. Blocks until the GPU has finished.
pub fn run(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    kernel: &QueryKernel,
    mesh: &[u32],
    positions: &[[f32; 4]],
    rows: OutputRows,
    params: QueryParams,
) -> QueryOutputs {
    // Buffers, with outputs filled so unwritten rows show.
    let start = QueryOutputs::unwritten(positions.len(), rows.faces, rows.edges);
    let storage = |label: &str, contents: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        })
    };
    let padded = [positions, &[[0.; 4]]].concat();
    let buffers = [
        storage("flat query mesh", bytemuck::cast_slice(mesh)),
        storage("flat query positions", bytemuck::cast_slice(&padded)),
        storage(
            "flat query faces",
            bytemuck::cast_slice(&start.face_geometry),
        ),
        storage(
            "flat query normals",
            bytemuck::cast_slice(&start.vertex_normals),
        ),
        storage("flat query smoothed", bytemuck::cast_slice(&start.smoothed)),
        storage(
            "flat query vertex info",
            bytemuck::cast_slice(&start.vertex_info),
        ),
        storage(
            "flat query face info",
            bytemuck::cast_slice(&start.face_info),
        ),
        storage(
            "flat query edge info",
            bytemuck::cast_slice(&start.edge_info),
        ),
    ];
    let words = [params.mesh_count, params.limit, params.lambda.to_bits(), 0];
    let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("flat query parameters"),
        contents: bytemuck::cast_slice(&words),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    // Both entry points, each with only its own bindings.
    let mut encoder = device.create_command_encoder(&Default::default());
    let passes = [
        (&kernel.geometry, [0, 1, 2, 3, 4].as_slice()),
        (&kernel.topology, [0, 5, 6, 7].as_slice()),
    ];
    for (entry, bound) in passes {
        let mut entries: Vec<(u32, &wgpu::Buffer)> =
            bound.iter().map(|&b| (b, &buffers[b as usize])).collect();
        entries.push((8, &uniform));
        let layout = entry.get_bind_group_layout(0);
        let bindings = pipeline::bind_buffers_at(device, "flat query", &layout, &entries);
        pipeline::dispatch(
            &mut encoder,
            "flat query",
            entry,
            &bindings,
            params.mesh_count,
        );
    }
    queue.submit([encoder.finish()]);

    // Read back.
    let read = |i: usize| read_words(device, queue, &buffers[i]);
    let floats = |i: usize| -> Vec<[f32; 4]> { bytemuck::cast_slice(&read(i)).to_vec() };
    QueryOutputs {
        face_geometry: floats(2),
        vertex_normals: floats(3),
        smoothed: floats(4),
        vertex_info: read(5),
        face_info: read(6),
        edge_info: read(7),
    }
}
