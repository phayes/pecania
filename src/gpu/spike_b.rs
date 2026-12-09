//! Spike, variant B, stage 1: one workgroup flips edges of one whole mesh,
//! each lane working alone on its own group of vertices
//! (`runtime_shaders/spike_b.wesl`).
use super::pipeline;
use super::spike_a::Rule;
use super::spike_mesh::{DESC_WORDS, FlatBatch, FlatMesh};
use super::spike_support::compile;
use wgpu::util::DeviceExt;

/// Words of results per mesh; `STAT_WORDS` in the shader.
const STAT_WORDS: usize = 8;

/// One mesh's results from a variant B batch.
#[derive(Debug, Default, Clone, Copy)]
pub struct StatsB {
    pub flipped: u32,
    /// Wanted edges, in the last sweep, whose other diagonal was already an
    /// edge.
    pub joined: u32,
    /// The most sweeps any lane ran.
    pub sweeps: u32,
}

/// How a mesh's edges are shared among the lanes.
#[derive(Debug, Clone, Copy, Default)]
pub struct LaneWork {
    /// Lanes with no edge to walk.
    pub idle: u32,
    /// The fewest and most edges walked by a lane that has any.
    pub smallest: u32,
    pub largest: u32,
    /// Edges no lane walks, because their ends are in different groups.
    pub unwalked: u32,
}

/// The variant B kernel for one workgroup size.
pub struct SpikeB {
    pipeline: wgpu::ComputePipeline,
    pub lanes: u32,
}

/// A batch of meshes with the vertex groups and per-lane edge lists that
/// variant B needs.
pub struct BatchB {
    pub flat: FlatBatch,
    labels: wgpu::Buffer,
    lanes: wgpu::Buffer,
    pub stats: wgpu::Buffer,
    /// Each mesh's split of edges among the lanes.
    pub work: Vec<LaneWork>,
}

impl BatchB {
    /// Uploads `meshes`, where `labels[m]` gives each vertex of mesh `m` a
    /// group below `lanes`.
    pub fn upload(
        device: &wgpu::Device,
        meshes: &[FlatMesh],
        labels: &[Vec<u32>],
        lanes: u32,
    ) -> Self {
        // Per mesh: a begin and end for each lane, then each lane's edges,
        // those with both ends in its group.
        let mut flat = FlatBatch::layout(meshes);
        let (mut table, mut all_labels, mut work) = (Vec::new(), Vec::new(), Vec::new());
        assert_eq!(meshes.len(), labels.len());
        for ((mesh, labels), desc) in meshes.iter().zip(labels).zip(&mut flat.descs) {
            assert_eq!(labels.len(), mesh.vertex_count());
            assert!(labels.iter().all(|&l| l < lanes));
            let mut lists = vec![Vec::new(); lanes as usize];
            let mut unwalked = 0;
            for (e, ends) in mesh.ev.chunks_exact(2).enumerate() {
                let [a, b] = [labels[ends[0] as usize], labels[ends[1] as usize]];
                if a == b {
                    lists[a as usize].push(e as u32);
                } else {
                    unwalked += 1;
                }
            }
            // The lane ranges, then each edge's home lane (the lane whose
            // list holds it, or INVALID_ID), then the lists.
            desc[6] = table.len() as u32;
            let mut next = 0;
            for list in &lists {
                table.extend([next, next + list.len() as u32]);
                next += list.len() as u32;
            }
            table.extend(mesh.ev.chunks_exact(2).map(|ends| {
                let [a, b] = [labels[ends[0] as usize], labels[ends[1] as usize]];
                if a == b { a } else { super::INVALID_ID }
            }));
            table.extend(lists.iter().flatten());
            all_labels.extend_from_slice(labels);
            let busy = lists.iter().filter(|l| !l.is_empty());
            work.push(LaneWork {
                idle: lists.iter().filter(|l| l.is_empty()).count() as u32,
                smallest: busy.clone().map(|l| l.len() as u32).min().unwrap_or(0),
                largest: busy.map(|l| l.len() as u32).max().unwrap_or(0),
                unwalked,
            });
        }
        let buffer = |label, words: &[u32]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(words),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            })
        };
        Self {
            labels: buffer("spike B labels", &all_labels),
            lanes: buffer("spike B lanes", &table),
            stats: buffer("spike B stats", &vec![0; STAT_WORDS * meshes.len()]),
            flat: flat.create(device),
            work,
        }
    }

    /// Bytes of resident storage beyond the flat topology: vertex groups and
    /// lane tables.
    pub fn extra_bytes(&self) -> u64 {
        self.labels.size() + self.lanes.size()
    }

    /// Decodes the results read back from `stats`.
    pub fn decode(words: &[u32]) -> Vec<StatsB> {
        words
            .chunks_exact(STAT_WORDS)
            .map(|w| StatsB {
                flipped: w[0],
                joined: w[1],
                sweeps: w[2],
            })
            .collect()
    }
}

impl SpikeB {
    /// Compiles the kernel with `lanes` invocations per workgroup.
    pub fn new(device: &wgpu::Device, lanes: u32) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("spike B"),
            source: wgpu::ShaderSource::Wgsl(compile("spike_b", &[("LANES", lanes)]).into()),
        });
        Self {
            pipeline: pipeline::compute_pipeline_no_zero_fill(
                device, "spike B", &module, "flip", None,
            ),
            lanes,
        }
    }

    /// Records one batch on every mesh of `batch`, which must have been
    /// uploaded for this kernel's lane count: one dispatch with one
    /// workgroup per mesh. Each lane walks its edges up to `sweeps` times.
    /// With [`Rule::All`], use one sweep, since further sweeps would flip
    /// the same edges back.
    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        batch: &BatchB,
        rule: Rule,
        sweeps: u32,
    ) {
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("spike B parameters"),
            contents: bytemuck::cast_slice(&[batch.flat.mesh_count, rule as u32, sweeps, 0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bindings = pipeline::bind_buffers(
            device,
            "spike B",
            &self.pipeline.get_bind_group_layout(0),
            &[
                &batch.flat.desc,
                &batch.flat.positions,
                &batch.flat.ev,
                &batch.flat.fe,
                &batch.flat.ef,
                &batch.labels,
                &batch.lanes,
                &batch.stats,
                &params,
            ],
        );
        pipeline::dispatch(
            encoder,
            "spike B",
            &self.pipeline,
            &bindings,
            batch.flat.mesh_count,
        );
    }
}

const _: () = assert!(DESC_WORDS == 8);

/// One mesh's results from a batch of variant B with stage 2.
#[derive(Debug, Default, Clone, Copy)]
pub struct StatsB2 {
    /// Flips made by lanes inside their own groups.
    pub lane_flips: u32,
    /// Edges spanning groups that the rule asked to flip.
    pub candidates: u32,
    /// Flips of edges spanning groups.
    pub flipped: u32,
    /// Candidates still competing when the rounds ran out.
    pub undecided: u32,
    /// Candidates whose other diagonal was already an edge.
    pub joined: u32,
    /// Candidates that shared a vertex with a selected flip.
    pub lost: u32,
    pub rounds: u32,
}

/// Variant B with stage 2 (`runtime_shaders/spike_b2.wesl`) for one
/// workgroup size. It binds ten storage buffers, so the device needs
/// `max_storage_buffers_per_shader_stage` of at least 10.
pub struct SpikeB2 {
    pipeline: wgpu::ComputePipeline,
    pub lanes: u32,
}

/// Scratch buffers for stage 2 batches on one [`BatchB`].
pub struct ScratchB2 {
    claims: wgpu::Buffer,
    cands: wgpu::Buffer,
    pub stats: wgpu::Buffer,
}

impl ScratchB2 {
    /// Allocates one claim word per vertex, a candidate list with room for
    /// every edge, and the per-mesh results.
    pub fn new(device: &wgpu::Device, batch: &BatchB) -> Self {
        let buffer = |label, words: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 4 * words.max(1),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        Self {
            claims: buffer("spike B2 claims", u64::from(batch.flat.vertex_count)),
            cands: buffer("spike B2 candidates", 5 * u64::from(batch.flat.edge_count)),
            stats: buffer(
                "spike B2 stats",
                STAT_WORDS as u64 * u64::from(batch.flat.mesh_count),
            ),
        }
    }

    /// Bytes of scratch storage.
    pub fn bytes(&self) -> u64 {
        self.claims.size() + self.cands.size() + self.stats.size()
    }

    /// Decodes the results read back from `stats`.
    pub fn decode(words: &[u32]) -> Vec<StatsB2> {
        words
            .chunks_exact(STAT_WORDS)
            .map(|w| StatsB2 {
                lane_flips: w[0],
                candidates: w[1],
                flipped: w[2],
                undecided: w[3],
                joined: w[4],
                lost: w[5],
                rounds: w[6],
            })
            .collect()
    }
}

impl SpikeB2 {
    /// Compiles the kernel with `lanes` invocations per workgroup.
    pub fn new(device: &wgpu::Device, lanes: u32) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("spike B2"),
            source: wgpu::ShaderSource::Wgsl(compile("spike_b2", &[("LANES", lanes)]).into()),
        });
        Self {
            pipeline: pipeline::compute_pipeline_no_zero_fill(
                device, "spike B2", &module, "flip", None,
            ),
            lanes,
        }
    }

    /// Records one batch on every mesh of `batch`, which must have been
    /// uploaded for this kernel's lane count: one dispatch with one
    /// workgroup per mesh. Each lane first walks its edges up to `sweeps`
    /// times; use one sweep with [`Rule::All`]. `seed` and `max_rounds`
    /// (at most 61) are as for variant A, and every mesh must have fewer
    /// than 65,536 edges.
    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        batch: &BatchB,
        scratch: &ScratchB2,
        rule: Rule,
        sweeps: u32,
        seed: u32,
        max_rounds: u32,
    ) {
        assert!(max_rounds <= 61);
        assert!(batch.flat.descs.iter().all(|d| d[3] < 1 << 16));
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("spike B2 parameters"),
            contents: bytemuck::cast_slice(&[
                batch.flat.mesh_count,
                rule as u32,
                sweeps,
                seed,
                max_rounds,
                0,
                0,
                0,
            ]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bindings = pipeline::bind_buffers(
            device,
            "spike B2",
            &self.pipeline.get_bind_group_layout(0),
            &[
                &batch.flat.desc,
                &batch.flat.positions,
                &batch.flat.ev,
                &batch.flat.fe,
                &batch.flat.ef,
                &batch.labels,
                &batch.lanes,
                &scratch.claims,
                &scratch.cands,
                &scratch.stats,
                &params,
            ],
        );
        pipeline::dispatch(
            encoder,
            "spike B2",
            &self.pipeline,
            &bindings,
            batch.flat.mesh_count,
        );
    }
}
