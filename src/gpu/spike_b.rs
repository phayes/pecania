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
        for ((mesh, labels), desc) in meshes.iter().zip(labels).zip(&mut flat.descs) {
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
            desc[6] = table.len() as u32;
            let mut next = 0;
            for list in &lists {
                table.extend([next, next + list.len() as u32]);
                next += list.len() as u32;
            }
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
            pipeline: pipeline::compute_pipeline(device, "spike B", &module, "flip", None),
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
