//! The crate's flip kernel on the packed flat layout
//! (`runtime_shaders/flat_flip.wesl`), its buffers on the GPU, and decoding
//! of the per-edge statuses and per-mesh result blocks it writes.
use super::layout::{FLIP_CANDIDATE_WORDS, FLIP_RESULT_WORDS, FlatBatch, MeshDesc};
use super::model::PassCounts;
use crate::gpu::pipeline;
use crate::gpu::test_support::WorkgroupConstants;
use wgpu::util::DeviceExt;
use workgroup::config::WorkgroupConfig;

/// Which edges the kernel asks to flip; `rule` in the shader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    /// Every edge.
    All = 0,
    /// Edges failing the Delaunay example's angle test.
    Delaunay = 1,
    /// Edges whose ends have at least three more edges than c and d.
    Valence = 2,
}

/// One dispatch's settings; `Params` in the shader.
#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub rule: Rule,
    pub seed: u32,
    /// Selection rounds per pass.
    pub rounds: u32,
    /// Steps per fan in the existing-edge check.
    pub fan_limit: u32,
    /// The most passes in the dispatch; it stops early once one settles.
    pub passes: u32,
    /// Word 6 of the parameters: unused by `flat_flip`; the fault switch of
    /// the test kernel `flat_flip_fault`.
    pub fault: bool,
    /// Meshes to claim beyond the batch's in the kernel's `mesh_count`
    /// parameter, with one more workgroup dispatched for each. The header
    /// still holds only the batch's meshes.
    pub extra_meshes: u32,
    /// Workgroups to dispatch beyond one per claimed mesh.
    pub extra_workgroups: u32,
}

impl Params {
    /// One pass with rounds enough to decide everything.
    pub fn once(rule: Rule, seed: u32) -> Self {
        Self {
            rule,
            seed,
            rounds: u32::MAX,
            fan_limit: 4096,
            passes: 1,
            fault: false,
            extra_meshes: 0,
            extra_workgroups: 0,
        }
    }
}

/// One mesh's result block, decoded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Results {
    /// The last pass's counts.
    pub last: PassCounts,
    pub passes: u32,
    pub flips_total: u32,
    pub converged: bool,
    pub settled: bool,
}

/// Decodes mesh `d`'s result block from the edit buffer's words.
pub fn results(edits: &[u32], d: &MeshDesc) -> Results {
    let w = &edits[d.edit_base as usize..][..FLIP_RESULT_WORDS as usize];
    Results {
        last: PassCounts {
            requested: w[0],
            flipped: w[1],
            retry: w[2],
            boundary: w[3],
            degenerate: w[4],
            joined: w[5],
            lost: w[6],
            fan_limit: w[7],
            invalid: w[8],
            rounds: w[9],
        },
        passes: w[10],
        flips_total: w[11],
        converged: w[12] == 1,
        settled: w[13] == 1,
    }
}

/// Mesh `d`'s per-edge statuses from the edit buffer's words.
pub fn statuses(edits: &[u32], d: &MeshDesc) -> Vec<u32> {
    let at = d.edit_base + FLIP_RESULT_WORDS + FLIP_CANDIDATE_WORDS * d.edge_capacity;
    edits[at as usize..][..d.edge_count as usize].to_vec()
}

/// A compiled flip kernel for one workgroup size.
pub struct FlipKernel {
    pipeline: wgpu::ComputePipeline,
    bindings: wgpu::BindGroupLayout,
}

impl FlipKernel {
    /// The crate's kernel, `flat_flip.wgsl`, with `lanes` per workgroup.
    pub fn new(device: &wgpu::Device, lanes: u32) -> Self {
        Self::from_wgsl(
            device,
            include_str!(concat!(env!("OUT_DIR"), "/flat_flip.wgsl")),
            lanes,
        )
    }

    /// A kernel with the same bindings as `flat_flip.wgsl` and an entry
    /// point `flip`, from linked `wgsl`, with `lanes` per workgroup.
    /// Link `workgroup::context::WORKGROUP_SIZE` under its own package name.
    pub fn from_wgsl(device: &wgpu::Device, wgsl: &str, lanes: u32) -> Self {
        Self::from_wgsl_with(device, wgsl, lanes, true)
    }

    /// The crate's kernel with `lanes` per workgroup and no zero-fill of
    /// workgroup memory, as the benchmark times it.
    pub fn without_zero_fill(device: &wgpu::Device, lanes: u32) -> Self {
        Self::from_wgsl_with(
            device,
            include_str!(concat!(env!("OUT_DIR"), "/flat_flip.wgsl")),
            lanes,
            false,
        )
    }

    /// Like [`from_wgsl`](Self::from_wgsl), with workgroup memory
    /// zero-filled at the start of each workgroup only if `zero_fill`.
    /// Without it, the shader must write each workgroup variable before
    /// reading it.
    pub fn from_wgsl_with(device: &wgpu::Device, wgsl: &str, lanes: u32, zero_fill: bool) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("flat flip"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let constants = WorkgroupConstants::new(WorkgroupConfig::linear(lanes));
        let (read_write, read) = (
            wgpu::BufferBindingType::Storage { read_only: false },
            wgpu::BufferBindingType::Storage { read_only: true },
        );
        let types = [
            read_write,
            read_write,
            read_write,
            read,
            read_write,
            wgpu::BufferBindingType::Uniform,
        ];
        let (bindings, layout) = pipeline::buffer_layout(device, "flat flip", &types);
        let pipeline = pipeline::compute_pipeline_with(
            device,
            "flat flip",
            &module,
            "flip",
            Some(&layout),
            wgpu::PipelineCompilationOptions {
                constants: &constants.as_wgpu(),
                zero_initialize_workgroup_memory: zero_fill,
            },
        );
        Self { pipeline, bindings }
    }
}

/// A [`FlatBatch`] in GPU buffers, with its scratch.
pub struct GpuBatch {
    pub mesh: wgpu::Buffer,
    pub claims: wgpu::Buffer,
    pub edits: wgpu::Buffer,
    positions: wgpu::Buffer,
    /// Edges per vertex at each mesh's vertex base, written by the valence
    /// rule; zero when uploaded.
    pub valence: wgpu::Buffer,
    pub descs: Vec<MeshDesc>,
}

impl GpuBatch {
    /// Uploads `batch`, with its claim and edit scratch filled with
    /// `scratch_fill`, which kernels must not depend on.
    pub fn upload(device: &wgpu::Device, batch: &FlatBatch, scratch_fill: u32) -> Self {
        let buffer = |label, words: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: words,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            })
        };
        let filled = |words: u32| vec![scratch_fill; words.max(1) as usize];
        let vertices = batch.positions.len().max(1);
        Self {
            mesh: buffer("flat mesh", bytemuck::cast_slice(&batch.words)),
            claims: buffer(
                "flat claims",
                bytemuck::cast_slice(&filled(batch.claim_words)),
            ),
            edits: buffer(
                "flat edits",
                bytemuck::cast_slice(&filled(batch.edit_words)),
            ),
            positions: buffer(
                "flat positions",
                bytemuck::cast_slice(&[&batch.positions[..], &[[0.; 4]]].concat()),
            ),
            valence: buffer("flat valence", bytemuck::cast_slice(&vec![0u32; vertices])),
            descs: batch.descs.clone(),
        }
    }

    /// Records one dispatch of `kernel` over every mesh with `params`.
    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        kernel: &FlipKernel,
        params: Params,
    ) {
        self.encode_with_input(device, encoder, kernel, params, &self.positions);
    }

    /// Use a different read-only rule input at binding 3.
    pub(super) fn encode_with_input(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        kernel: &FlipKernel,
        params: Params,
        input: &wgpu::Buffer,
    ) {
        let claimed = self.descs.len() as u32 + params.extra_meshes;
        let words = [
            claimed,
            params.rule as u32,
            params.seed,
            params.rounds,
            params.fan_limit,
            params.passes,
            u32::from(params.fault),
            0,
        ];
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("flat flip parameters"),
            contents: bytemuck::cast_slice(&words),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let buffers = [
            &self.mesh,
            &self.claims,
            &self.edits,
            input,
            &self.valence,
            &uniform,
        ];
        let bindings = pipeline::bind_buffers(device, "flat flip", &kernel.bindings, &buffers);
        pipeline::dispatch(
            encoder,
            "flat flip",
            &kernel.pipeline,
            &bindings,
            claimed + params.extra_workgroups,
        );
    }

    /// Records `params` once and submits it.
    pub fn run(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        kernel: &FlipKernel,
        params: Params,
    ) {
        let mut encoder = device.create_command_encoder(&Default::default());
        self.encode(device, &mut encoder, kernel, params);
        queue.submit([encoder.finish()]);
    }

    /// Each mesh's result block alone, copied out of the edit buffer so
    /// that only those words cross to the CPU. Blocks until the GPU has
    /// finished all submitted work.
    pub fn result_blocks(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<Results> {
        // Gather the blocks into one small buffer.
        let block = u64::from(FLIP_RESULT_WORDS) * 4;
        let gathered = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("flat result blocks"),
            size: block * self.descs.len().max(1) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        for (m, d) in self.descs.iter().enumerate() {
            let from = u64::from(d.edit_base) * 4;
            encoder.copy_buffer_to_buffer(&self.edits, from, &gathered, block * m as u64, block);
        }
        queue.submit([encoder.finish()]);

        // Decode them as if each started an edit buffer.
        let words = read_words(device, queue, &gathered);
        words
            .chunks(FLIP_RESULT_WORDS as usize)
            .take(self.descs.len())
            .map(|w| {
                let d = MeshDesc {
                    edit_base: 0,
                    ..self.descs[0]
                };
                results(w, &d)
            })
            .collect()
    }

    /// Bytes of resident topology: the mesh buffer.
    pub fn resident_bytes(&self) -> u64 {
        self.mesh.size()
    }

    /// Bytes of storage scratch the kernel uses: the claim and edit buffers.
    pub fn scratch_bytes(&self) -> u64 {
        self.claims.size() + self.edits.size()
    }
}

/// Copies the whole of `buffer`, which needs `COPY_SRC` usage, back as words.
/// Blocks until the GPU has finished all submitted work.
pub fn read_words(device: &wgpu::Device, queue: &wgpu::Queue, buffer: &wgpu::Buffer) -> Vec<u32> {
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("flat readback"),
        size: buffer.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &readback, 0, buffer.size());
    queue.submit([encoder.finish()]);
    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |result| result.unwrap());
    crate::gpu::bench::wait(device);
    let words = bytemuck::cast_slice(&slice.get_mapped_range().unwrap()).to_vec();
    readback.unmap();
    words
}

/// Compiles `runtime_shaders/<name>.wesl` to WGSL with MOPMesh's and Nibe's
/// shaders available, for test kernels not built by the build script.
/// Panics on a WESL error.
pub fn compile(name: &str) -> String {
    compile_with(name, &[])
}

/// [`compile`] with each of `conditions`, such as `mesh_read_only`, set to
/// its value. Panics on a WESL error.
pub fn compile_with(name: &str, conditions: &[(&str, bool)]) -> String {
    try_compile_with(name, conditions).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// [`compile_with`], returning the WESL error as text instead of panicking.
pub fn try_compile_with(name: &str, conditions: &[(&str, bool)]) -> Result<String, String> {
    let mut resolver = wesl::resolver::StandardResolver::new(env!("CARGO_MANIFEST_DIR"));
    for package in crate::mopmesh::PACKAGE.dependencies {
        resolver.add_package(package);
    }
    let mut options = wesl::CompileOptions::default();
    for &(condition, value) in conditions {
        options.features.set(condition, value);
    }
    wesl::Compiler::new(options)
        .with_resolver(resolver)
        .compile_module(&format!("package::runtime_shaders::{name}").parse().unwrap())
        .map(|wgsl| wgsl.to_string())
        .map_err(|e| e.to_string())
}
