//! Bounded, restartable simplification from a published position field.
use super::{
    DEFAULT_LANES, GpuBatch, Input, Operation, Positions, ReportKernel, ReportPass, ReportReadback,
    SetupError, SimplificationReport, ValidationPass, Validator, binding, bytes, groups, require,
    smooth::params, storage, storage_limit,
};
use crate::workgroup::{SimplificationFace, ValidationRules, simplify::MAX_SAMPLES};
use std::sync::Arc;

pub(super) const JOB_WORDS: usize = 12;
pub(super) const VERTEX_BYTES: u64 = 96;

#[derive(Debug, Clone, Copy)]
pub(super) enum Stage {
    Prepare,
    Start,
    One,
    Batch,
    Finish,
}

impl Stage {
    pub(super) fn entry(self) -> &'static str {
        match self {
            Self::Prepare => "prepare",
            Self::Start => "initialize",
            Self::One | Self::Batch => "advance",
            Self::Finish => "finish",
        }
    }

    pub(super) fn source(self) -> &'static str {
        match self {
            Self::Prepare => include_str!(concat!(env!("OUT_DIR"), "/flat_simplify_prepare.wgsl")),
            Self::Start => include_str!(concat!(env!("OUT_DIR"), "/flat_simplify_start.wgsl")),
            Self::One => include_str!(concat!(env!("OUT_DIR"), "/flat_simplify_one.wgsl")),
            Self::Batch => include_str!(concat!(env!("OUT_DIR"), "/flat_simplify_batch.wgsl")),
            Self::Finish => include_str!(concat!(env!("OUT_DIR"), "/flat_simplify_finish.wgsl")),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum Targets<'a> {
    Uniform(u32),
    Each(&'a [u32]),
}

/// Simplify to a face count per mesh, subject to hard constraints and
/// a maximum number of contractions. Keeps the cheaper legal endpoint.
/// The default selects the global minimum within each mesh every round.
#[derive(Clone, Copy, Debug)]
pub struct Simplification<'a> {
    targets: Targets<'a>,
    limit: u16,
    weight: f32,
    pins: Option<&'a wgpu::Buffer>,
    faces: Option<&'a wgpu::Buffer>,
    concurrent: bool,
}

impl<'a> Simplification<'a> {
    /// The same upper bound for every mesh. Each edit removes two faces.
    /// A zero edit budget still checks and copies valid inputs.
    pub fn to_faces(target: u32, max_edits: u16) -> Self {
        Self {
            targets: Targets::Uniform(target),
            limit: max_edits,
            weight: 0.,
            pins: None,
            faces: None,
            concurrent: false,
        }
    }

    /// One upper bound per mesh in batch order, with a common edit limit.
    pub fn per_mesh(targets: &'a [u32], max_edits: u16) -> Self {
        Self {
            targets: Targets::Each(targets),
            ..Self::to_faces(0, max_edits)
        }
    }

    /// Keep vertices with nonzero u32 marks fixed. Supply one word per
    /// vertex slot, including padding. Pin both ends to preserve an edge.
    pub fn lock(mut self, pins: &'a wgpu::Buffer) -> Self {
        self.pins = Some(pins);
        self
    }

    /// Add this weight times the sum of squared scalar errors to the
    /// geometric cost. Scalars occupy position.w. Default zero, maximum
    /// 2^20. All four input components must be finite with magnitude ≤ 2^30.
    pub fn scalar_weight(mut self, weight: f32) -> Self {
        self.weight = weight;
        self
    }

    /// Supply one [SimplificationFace] per input face slot. Boundaries
    /// between materials and discontinuous UVs lock both endpoints against
    /// any collapse. Without this buffer all materials and UVs are zero
    /// and tags start at the mesh-local input face IDs.
    pub fn faces(mut self, faces: &'a wgpu::Buffer) -> Self {
        self.faces = Some(faces);
        self
    }

    /// Accept compatible winners in the same workgroup round. This needs
    /// additional storage, changes edit order and can increase surface
    /// error. Check the result at the required face count.
    pub fn concurrent(mut self) -> Self {
        self.concurrent = true;
        self
    }
}

/// A reusable simplifier with its own output topology and fields.
/// The source topology, positions, pins and faces stay unchanged. The
/// source and output use shared scratch in queue order. Every encoding
/// replaces the previous result, including any later edits made to it.
#[derive(Debug)]
#[must_use = "call encode to simplify the source batch"]
pub struct SimplificationPass {
    prepare: ReportPass<Job>,
    validate: ValidationPass,
    start: ReportPass<Job>,
    advance: ReportPass<Job>,
    finish: ReportPass<SimplificationReport>,
    rounds: u32,
    source: wgpu::Buffer,
    _points: Arc<wgpu::Buffer>,
    output: GpuBatch,
    positions: Positions,
    origins: wgpu::Buffer,
    faces: wgpu::Buffer,
    history: wgpu::Buffer,
}

// Only the final report can be decoded by an application.
#[derive(Debug)]
struct Job;

impl SimplificationPass {
    /// Restart from current source data. No allocation of GPU buffers,
    /// submission, CPU decisions between rounds or intermediate readback.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        // Even a batch with no meshes needs its packed header copied.
        self.prepare.encode(encoder);
        encoder.copy_buffer_to_buffer(&self.source, 0, self.output.mesh(), 0, self.source.size());
        self.validate.encode(encoder);
        self.start.encode(encoder);
        for _ in 0..self.rounds {
            self.advance.encode(encoder);
        }
        self.finish.encode(encoder);
    }

    /// Distinct topology with the source allocation layout. Read live
    /// counts on the GPU. Use only meshes whose report is usable.
    pub fn output(&self) -> &GpuBatch {
        &self.output
    }

    /// Published output field, ready for [GpuBatch::vertex_normals] or
    /// another position consumer. Failed meshes have invalid position slots.
    pub fn positions(&self) -> &Positions {
        &self.positions
    }

    /// One u32 per vertex slot. Each live slot gives that survivor's
    /// mesh-local vertex ID at the start of this execution.
    pub fn vertex_origins(&self) -> &wgpu::Buffer {
        &self.origins
    }

    /// One [SimplificationFace] per face slot in output order.
    pub fn faces(&self) -> &wgpu::Buffer {
        &self.faces
    }

    /// Read the first [SimplificationReport::edits] vec4u rows at the
    /// vertex base. Each gives removed and retained input vertex IDs,
    /// cost bits and the round's topology revision.
    pub fn history(&self) -> &wgpu::Buffer {
        &self.history
    }

    /// One [SimplificationReport] per mesh in batch order.
    pub fn reports(&self) -> &wgpu::Buffer {
        self.finish.reports()
    }

    /// Schedule an optional copy of the terminal reports.
    pub fn prepare_readback(&self) -> Result<ReportReadback<SimplificationReport>, SetupError> {
        self.finish.prepare_readback()
    }
}

struct Plan {
    requests: Vec<[u32; 6]>,
    rounds: u32,
    temporary: u64,
}

impl Simplification<'_> {
    fn plan(self, layout: &super::BatchLayout, limit: u64) -> Result<Plan, SetupError> {
        if !(0.0..=1_048_576.).contains(&self.weight) {
            return Err(SetupError::InvalidScalarWeight);
        }
        let count = layout.meshes().len();
        if let Targets::Each(targets) = self.targets
            && targets.len() != count
        {
            return Err(SetupError::TargetCount {
                expected: count,
                supplied: targets.len(),
            });
        }
        let mut requests = vec![[0; 6]; count.max(1)];
        let mut total = 0u64;
        let mut rounds = 0;
        for (m, d) in layout.meshes().iter().enumerate() {
            let goal = match self.targets {
                Targets::Uniform(target) => target,
                Targets::Each(targets) => targets[m],
            };
            // Plan for changes in live counts between executions. Oversized
            // live meshes fail initialization before accessing these ranges.
            let faces = d.face_capacity.min(MAX_SAMPLES / 3);
            let words = if self.concurrent {
                3 * d.vertex_capacity.min(MAX_SAMPLES)
                    + 8 * d.edge_capacity.min(MAX_SAMPLES)
                    + 2 * faces
            } else {
                0
            };
            let base = total;
            total += u64::from(words);
            require("simplification workspace", (total * 4).max(4), limit)?;
            // Each active round removes at least two faces or stops.
            let edits = u32::from(self.limit);
            rounds = rounds.max(edits.min(faces.saturating_sub(goal).div_ceil(2)));
            requests[m] = [
                goal,
                edits,
                self.weight.to_bits(),
                base as u32,
                words,
                u32::from(self.faces.is_some()),
            ];
        }
        Ok(Plan {
            requests,
            rounds,
            temporary: (total * 4).max(4),
        })
    }
}

impl GpuBatch {
    /// Simplify each validated surface into a distinct output batch.
    /// Encode [Positions::mark_written] after providing external source
    /// positions. Supply attributes for the current topology on every run.
    /// Use disjoint buffers and keep the checked allocation layout fixed.
    ///
    /// The pass enforces strict simplicial validation and supports up to
    /// 65,536 live vertices and 21,845 live faces per mesh. The fixed
    /// endpoint rule keeps boundary vertices, pins and material/UV seams.
    /// It filters flat, thin and locally reversed triangles. It provides
    /// no global self-intersection or distance guarantee.
    ///
    /// Allocate once. Each execution copies the topology, validates,
    /// initializes, runs bounded rounds and publishes the output. Finished
    /// meshes skip extra rounds. Keep the edit limit modest.
    pub fn simplify(
        &self,
        source: &Positions,
        rule: Simplification<'_>,
    ) -> Result<SimplificationPass, SetupError> {
        source.check(self)?;
        let defaults = &self.scratch.defaults;
        let device = &defaults.device;
        let limits = device.limits();
        let max = storage_limit(&limits);
        let layout = self.layout();
        let n = u64::from(groups(layout, &limits)?.max(1));
        let rows = layout.sizes().rows;
        let pins = bytes(rows.vertices);
        let faces_bytes = bytes(rows.faces) * (SimplificationFace::BYTES as u64 / 4);
        let state_bytes = u64::from(rows.vertices.max(1)) * VERTEX_BYTES;
        for (label, needed) in [
            ("simplification faces", faces_bytes),
            ("simplification vertices", state_bytes),
            ("simplification jobs", n * JOB_WORDS as u64 * 4),
        ] {
            require(label, needed, max)?;
        }
        if rule.pins.is_some() && rule.pins == rule.faces {
            return Err(SetupError::AliasedBuffers);
        }
        for (label, buffer, size) in [
            ("simplification pins", rule.pins, pins),
            ("simplification faces", rule.faces, faces_bytes),
        ] {
            if let Some(buffer) = buffer {
                if [
                    self.mesh(),
                    self.edits(),
                    self.claims(),
                    source.values(),
                    source.reports(),
                ]
                .contains(&buffer)
                {
                    return Err(SetupError::AliasedBuffers);
                }
                binding(label, buffer, size, &limits)?;
            }
        }
        let plan = rule.plan(layout, max)?;
        let kernel = |stage: Stage| {
            defaults.simplify[stage as usize]
                .get_or_init(|| {
                    ReportKernel::new(device, Operation::Simplify(stage), DEFAULT_LANES)
                })
                .as_ref()
                .map_err(Clone::clone)
        };
        let prepare = kernel(Stage::Prepare)?;
        let start = kernel(Stage::Start)?;
        let advance = kernel(if rule.concurrent {
            Stage::Batch
        } else {
            Stage::One
        })?;
        let finish = kernel(Stage::Finish)?;
        let strict = defaults
            .simplicial
            .get_or_init(|| {
                Validator::with_rules(device, DEFAULT_LANES, ValidationRules::simplicial())
            })
            .as_ref()
            .map_err(Clone::clone)?;

        let output = self.scratch.attach(
            layout.clone(),
            storage(device, "simplified topology", self.mesh().size()),
        );
        let positions =
            output.positions(&storage(device, "simplified points", self.vertex_bytes()))?;
        let origins = storage(device, "vertex origins", pins);
        let faces = storage(device, "simplified faces", faces_bytes);
        let state = storage(device, "simplification vertices", state_bytes);
        let history = storage(device, "collapse history", self.vertex_bytes());
        let requests = params(device, plan.requests.as_flattened());
        let validate = strict.for_batch(&output)?;

        let face_rows = Input::bound("faces", &faces, faces_bytes);
        let vertex_rows = Input::bound("vertices", &state, state_bytes);
        let log = Input::bound("history", &history, self.vertex_bytes());
        let topology = output.topology();
        let prepare = prepare.bind_reports(
            layout,
            [
                self.topology(),
                topology,
                Input::bound("source reports", source.reports(), source.reports().size()),
                Input {
                    name: "source faces",
                    buffer: rule.faces,
                    bytes: if rule.faces.is_some() {
                        faces_bytes
                    } else {
                        SimplificationFace::BYTES as u64
                    },
                },
                face_rows,
                Input::bound("requests", &requests, requests.size()),
            ],
            None,
        )?;
        let jobs = prepare.reports();
        let start = start.bind_reports(
            layout,
            [
                topology,
                Input::bound("points", source.values(), self.vertex_bytes()),
                Input {
                    name: "pins",
                    buffer: rule.pins,
                    bytes: pins,
                },
                face_rows,
                vertex_rows,
                Input::bound("validation", validate.reports(), validate.reports().size()),
                log,
            ],
            Some(jobs),
        )?;
        let claims = Input::bound(
            "claims",
            self.claims(),
            bytes(layout.validation_claim_words()),
        );
        let advance = if rule.concurrent {
            let workspace = Input {
                name: "simplification workspace",
                buffer: None,
                bytes: plan.temporary,
            };
            advance.bind_reports(
                layout,
                [topology, claims, face_rows, vertex_rows, log, workspace],
                Some(jobs),
            )?
        } else {
            advance.bind_reports(
                layout,
                [topology, claims, face_rows, vertex_rows, log],
                Some(jobs),
            )?
        };
        let finish = finish.bind_reports(
            layout,
            [
                topology,
                vertex_rows,
                Input::bound("jobs", jobs, jobs.size()),
                Input::bound("output positions", positions.values(), self.vertex_bytes()),
                Input::bound("origins", &origins, pins),
                Input::bound(
                    "position reports",
                    positions.reports(),
                    positions.reports().size(),
                ),
            ],
            None,
        )?;
        Ok(SimplificationPass {
            prepare,
            validate,
            start,
            advance,
            finish,
            rounds: plan.rounds,
            source: self.mesh().clone(),
            _points: source.values.clone(),
            output,
            positions,
            origins,
            faces,
            history,
        })
    }
}
