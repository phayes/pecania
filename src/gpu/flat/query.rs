//! The crate's query kernel on the packed flat layout
//! (`runtime_shaders/flat_query.wesl`), linked with `mesh_read_only` so the
//! mesh is bound read-only, and a runner that uploads one batch, dispatches
//! every entry point and reads every output back.
use super::kernel::{compile_with, read_words};
use crate::gpu::pipeline;
use crate::gpu::test_support::WorkgroupConstants;
use wgpu::util::DeviceExt;
use workgroup::config::WorkgroupConfig;

/// What output rows hold before the kernel runs, so rows it must not write
/// can be told apart.
pub const UNWRITTEN: u32 = 0xdead_beef;
/// Words in each mesh's block of `summary` results; `SUMMARY_WORDS` in the
/// shader.
pub const SUMMARY_WORDS: usize = 16;

/// The query kernel's pipelines for one workgroup size.
pub struct QueryKernel {
    geometry: wgpu::ComputePipeline,
    topology: wgpu::ComputePipeline,
    summary: wgpu::ComputePipeline,
}

impl QueryKernel {
    /// The kernel with `lanes` per workgroup and default workgroup scratch.
    pub fn new(device: &wgpu::Device, lanes: u32) -> Self {
        Self::from_wgsl(device, &Self::wgsl(), lanes, None)
    }

    /// The kernel with `lanes` per workgroup and ordinary scratch
    /// overridden to `scratch_words` words, for the `summary` entry point.
    pub fn with_scratch(device: &wgpu::Device, lanes: u32, scratch_words: u32) -> Self {
        Self::from_wgsl(device, &Self::wgsl(), lanes, Some(scratch_words))
    }

    /// The kernel's WGSL, linked with `mesh_read_only`.
    pub fn wgsl() -> String {
        compile_with("flat_query", &[("mesh_read_only", true)])
    }

    /// A kernel with the entry points and bindings of `flat_query.wesl`,
    /// from linked `wgsl`, with `lanes` per workgroup and, if given,
    /// `scratch_words` of ordinary scratch. The scratch allocator requires
    /// zero-initialized workgroup memory.
    pub fn from_wgsl(
        device: &wgpu::Device,
        wgsl: &str,
        lanes: u32,
        scratch_words: Option<u32>,
    ) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("flat query"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let entry = |name: &str, config| {
            let constants = WorkgroupConstants::new(config);
            pipeline::compute_pipeline_with(
                device,
                "flat query",
                &module,
                name,
                None,
                wgpu::PipelineCompilationOptions {
                    constants: &constants.as_wgpu(),
                    zero_initialize_workgroup_memory: true,
                },
            )
        };
        let config = WorkgroupConfig::linear(lanes);
        // Only the summary entry point uses the scratch override.
        let summary = scratch_words.map_or(config, |words| config.with_scratch_words(words));
        Self {
            geometry: entry("geometry", config),
            topology: entry("topology", config),
            summary: entry("summary", summary),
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
    /// [`SUMMARY_WORDS`] words per mesh the kernel was told about.
    pub summaries: Vec<u32>,
}

impl QueryOutputs {
    /// The outputs as `run` fills them before the kernel runs, for
    /// `vertex_rows` rows of the caller's per-vertex arrays, `rows` of its
    /// per-face and per-edge arrays, and `meshes` summary blocks.
    pub fn unwritten(vertex_rows: usize, rows: OutputRows, meshes: usize) -> Self {
        let floats = |n: usize| vec![[f32::from_bits(UNWRITTEN); 4]; n.max(1)];
        let words = |n: usize| vec![UNWRITTEN; n.max(1)];
        Self {
            face_geometry: floats(2 * rows.faces),
            vertex_normals: floats(vertex_rows),
            smoothed: floats(vertex_rows),
            vertex_info: words(8 * vertex_rows),
            face_info: words(4 * rows.faces),
            edge_info: words(4 * rows.edges),
            summaries: words(SUMMARY_WORDS * meshes),
        }
    }

    /// Every output as raw words, for exact comparison: NaN values compare
    /// by their bits.
    pub fn words(&self) -> Vec<u32> {
        let mut out: Vec<u32> = Vec::new();
        for floats in [&self.face_geometry, &self.vertex_normals, &self.smoothed] {
            out.extend_from_slice(bytemuck::cast_slice(floats));
        }
        for words in [
            &self.vertex_info,
            &self.face_info,
            &self.edge_info,
            &self.summaries,
        ] {
            out.extend_from_slice(words);
        }
        out
    }

    /// Every per-element output as raw words, as [`words`](Self::words)
    /// gives them but without the summary blocks: the outputs that do not
    /// depend on the workgroup size.
    pub fn row_words(&self) -> Vec<u32> {
        let all = self.words();
        all[..all.len() - self.summaries.len()].to_vec()
    }

    /// Mesh `m`'s block of `summary` results.
    pub fn summary(&self, m: usize) -> &[u32] {
        &self.summaries[SUMMARY_WORDS * m..][..SUMMARY_WORDS]
    }
}

/// Rows of the caller's per-face and per-edge arrays the outputs have room
/// for: every mesh's base plus its capacity.
#[derive(Clone, Copy, Debug)]
pub struct OutputRows {
    pub faces: usize,
    pub edges: usize,
}

/// Uploads `mesh` and `positions`, runs every entry point of `kernel` with
/// `params`, and reads every output back. The outputs start as
/// [`QueryOutputs::unwritten`] with `positions.len()` vertex rows, `rows`,
/// and one summary block per mesh in `params`. Blocks until the GPU has
/// finished.
pub fn run(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    kernel: &QueryKernel,
    mesh: &[u32],
    positions: &[[f32; 4]],
    rows: OutputRows,
    params: QueryParams,
) -> QueryOutputs {
    // Buffers, by binding, with outputs filled so unwritten rows show.
    let start = QueryOutputs::unwritten(positions.len(), rows, params.mesh_count as usize);
    let storage = |label: &str, contents: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        })
    };
    let padded = [positions, &[[0.; 4]]].concat();
    let words = [params.mesh_count, params.limit, params.lambda.to_bits(), 0];
    let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("flat query parameters"),
        contents: bytemuck::cast_slice(&words),
        usage: wgpu::BufferUsages::UNIFORM,
    });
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
        uniform,
        storage(
            "flat query summaries",
            bytemuck::cast_slice(&start.summaries),
        ),
    ];

    // Every entry point, each with only its own bindings and the uniform.
    let mut encoder = device.create_command_encoder(&Default::default());
    let passes = [
        (&kernel.geometry, [0, 1, 2, 3, 4, 8].as_slice()),
        (&kernel.topology, [0, 5, 6, 7, 8].as_slice()),
        (&kernel.summary, [0, 1, 8, 9].as_slice()),
    ];
    for (entry, bound) in passes {
        let entries: Vec<(u32, &wgpu::Buffer)> =
            bound.iter().map(|&b| (b, &buffers[b as usize])).collect();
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
        summaries: read(9),
    }
}
