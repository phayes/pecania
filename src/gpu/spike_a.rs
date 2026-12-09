//! Spike, variant A: one workgroup flips edges of one whole ribbon-free
//! mesh, all lanes cooperating (`runtime_shaders/spike_a.wesl`).
use super::pipeline;
use super::spike_mesh::FlatBatch;
use super::spike_support::compile;
use wgpu::util::DeviceExt;

/// Words per candidate; `CAND_WORDS` in the shader.
const CAND_WORDS: u64 = 5;
/// Words of results per mesh; `STAT_WORDS` in the shader.
pub const STAT_WORDS: usize = 8;

/// Which edges a batch asks to flip.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rule {
    /// Every edge.
    All = 0,
    /// Edges that fail the Delaunay example's angle test.
    Delaunay = 1,
}

/// One mesh's results from a variant A batch.
#[derive(Debug, Default, Clone, Copy)]
pub struct StatsA {
    /// Edges the rule asked to flip.
    pub candidates: u32,
    pub flipped: u32,
    /// Candidates still competing when the rounds ran out.
    pub undecided: u32,
    /// Candidates whose other diagonal was already an edge.
    pub joined: u32,
    /// Candidates that shared a vertex with a selected flip.
    pub lost: u32,
    pub rounds: u32,
}

/// The variant A kernel for one workgroup size.
pub struct SpikeA {
    pipeline: wgpu::ComputePipeline,
    pub lanes: u32,
}

/// Scratch buffers for variant A batches on one [`FlatBatch`].
pub struct ScratchA {
    claims: wgpu::Buffer,
    cands: wgpu::Buffer,
    pub stats: wgpu::Buffer,
}

impl ScratchA {
    /// Allocates one claim word per vertex, a candidate list with room for
    /// every edge, and the per-mesh results.
    pub fn new(device: &wgpu::Device, batch: &FlatBatch) -> Self {
        let buffer = |label, words: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 4 * words.max(1),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        Self {
            claims: buffer("spike A claims", u64::from(batch.vertex_count)),
            cands: buffer(
                "spike A candidates",
                CAND_WORDS * u64::from(batch.edge_count),
            ),
            stats: buffer(
                "spike A stats",
                (STAT_WORDS as u64) * u64::from(batch.mesh_count),
            ),
        }
    }

    /// Bytes of scratch storage.
    pub fn bytes(&self) -> u64 {
        self.claims.size() + self.cands.size() + self.stats.size()
    }

    /// Decodes the results read back from `stats`.
    pub fn decode(words: &[u32]) -> Vec<StatsA> {
        words
            .chunks_exact(STAT_WORDS)
            .map(|w| StatsA {
                candidates: w[0],
                flipped: w[1],
                undecided: w[2],
                joined: w[3],
                lost: w[4],
                rounds: w[5],
            })
            .collect()
    }
}

impl SpikeA {
    /// Compiles the kernel with `lanes` invocations per workgroup.
    pub fn new(device: &wgpu::Device, lanes: u32) -> Self {
        Self::with_fault(device, lanes, false)
    }

    /// Like [`new`](Self::new); with `fault`, every flip leaves one EF word
    /// stale, for testing that the checks notice.
    pub fn with_fault(device: &wgpu::Device, lanes: u32, fault: bool) -> Self {
        let constants = [("LANES", lanes), ("FAULT", u32::from(fault))];
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("spike A"),
            source: wgpu::ShaderSource::Wgsl(compile("spike_a", &constants).into()),
        });
        Self {
            pipeline: pipeline::compute_pipeline_no_zero_fill(
                device, "spike A", &module, "flip", None,
            ),
            lanes,
        }
    }

    /// Records one batch on every mesh of `batch`: one dispatch with one
    /// workgroup per mesh. `seed` varies which competing flips win.
    /// `max_rounds` bounds the selection rounds and must be at most 61.
    /// Every mesh must have fewer than 65,536 edges.
    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        batch: &FlatBatch,
        scratch: &ScratchA,
        rule: Rule,
        seed: u32,
        max_rounds: u32,
    ) {
        assert!(max_rounds <= 61);
        assert!(batch.descs.iter().all(|d| d[3] < 1 << 16));
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("spike A parameters"),
            contents: bytemuck::cast_slice(&[batch.mesh_count, rule as u32, seed, max_rounds]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bindings = pipeline::bind_buffers(
            device,
            "spike A",
            &self.pipeline.get_bind_group_layout(0),
            &[
                &batch.desc,
                &batch.positions,
                &batch.ev,
                &batch.fe,
                &batch.ef,
                &scratch.claims,
                &scratch.cands,
                &scratch.stats,
                &params,
            ],
        );
        pipeline::dispatch(
            encoder,
            "spike A",
            &self.pipeline,
            &bindings,
            batch.mesh_count,
        );
    }
}
