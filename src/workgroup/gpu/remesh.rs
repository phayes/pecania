//! One group per mesh, ordered trials and separate accepted storage.
use super::{
    DEFAULT_LANES, GpuBatch, Input, Operation, Positions, ReferenceSurface, ReportKernel,
    ReportPass, ReportReadback, SetupError, ValidationPass, Validator, binding, bytes, groups,
    require, smooth::params, storage, storage_limit,
};
use crate::workgroup::{RemeshingReport, ValidationRules};
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
pub(super) enum Stage {
    Start,
    Seed,
    Tags,
    Prepare,
    Choose,
    Edit,
    Begin,
    Relax,
    Assess,
    Decide,
    Save,
    Finish,
}

pub(super) const STAGE_COUNT: usize = Stage::Finish as usize + 1;

impl Stage {
    pub(super) fn entry(self) -> &'static str {
        match self {
            Self::Start => "remesh_start",
            Self::Seed => "remesh_seed",
            Self::Tags => "remesh_tags",
            Self::Prepare => "remesh_prepare",
            Self::Choose => "remesh_choose",
            Self::Edit => "remesh_edit",
            Self::Begin => "remesh_begin",
            Self::Relax => "remesh_relax",
            Self::Assess => "remesh_assess",
            Self::Decide => "remesh_decide",
            Self::Save => "remesh_save",
            Self::Finish => "remesh_finish",
        }
    }

    pub(super) fn source(self) -> &'static str {
        match self {
            Self::Start => include_str!(concat!(env!("OUT_DIR"), "/flat_remesh_start.wgsl")),
            Self::Seed => include_str!(concat!(env!("OUT_DIR"), "/flat_remesh_seed.wgsl")),
            Self::Tags => include_str!(concat!(env!("OUT_DIR"), "/flat_remesh_tags.wgsl")),
            Self::Prepare => include_str!(concat!(env!("OUT_DIR"), "/flat_remesh_prepare.wgsl")),
            Self::Choose => include_str!(concat!(env!("OUT_DIR"), "/flat_remesh_choose.wgsl")),
            Self::Edit => include_str!(concat!(env!("OUT_DIR"), "/flat_remesh_edit.wgsl")),
            Self::Begin => include_str!(concat!(env!("OUT_DIR"), "/flat_remesh_begin.wgsl")),
            Self::Relax => include_str!(concat!(env!("OUT_DIR"), "/flat_remesh_relax.wgsl")),
            Self::Assess => include_str!(concat!(env!("OUT_DIR"), "/flat_remesh_assess.wgsl")),
            Self::Decide => include_str!(concat!(env!("OUT_DIR"), "/flat_remesh_decide.wgsl")),
            Self::Save => include_str!(concat!(env!("OUT_DIR"), "/flat_remesh_save.wgsl")),
            Self::Finish => include_str!(concat!(env!("OUT_DIR"), "/flat_remesh_finish.wgsl")),
        }
    }

    pub(super) fn slots(self) -> u64 {
        match self {
            Self::Decide => 3,
            Self::Begin | Self::Assess => 4,
            Self::Seed => 5,
            Self::Choose | Self::Finish => 6,
            Self::Start => 7,
            Self::Tags | Self::Prepare | Self::Edit | Self::Relax | Self::Save => 8,
        }
    }

    pub(super) fn words(self) -> usize {
        match self {
            Self::Start | Self::Seed | Self::Tags | Self::Decide | Self::Save => 15, // Job
            Self::Prepare | Self::Choose | Self::Edit => 14,                         // Trial
            Self::Begin | Self::Relax | Self::Assess => 16,                          // Evaluation
            Self::Finish => RemeshingReport::WORDS,
        }
    }

    pub(super) fn scratch(self) -> bool {
        matches!(
            self,
            Self::Prepare | Self::Choose | Self::Relax | Self::Assess | Self::Finish
        )
    }

    pub(super) fn workgroup_bytes(self, lanes: u32) -> u64 {
        if matches!(self, Self::Finish) {
            32 + (4 * u64::from(lanes)).next_multiple_of(16)
        } else if self.scratch() {
            16 + 32 + (4 * u64::from(lanes)).next_multiple_of(16)
        } else if matches!(self, Self::Edit) {
            16 // broadcast
        } else {
            0
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Lengths<'a> {
    Uniform(f32),
    Each(&'a [f32]),
}

/// Uniform target length per mesh. A round tries one split, one collapse
/// and one flip, then relaxes and projects free vertices to the original.
#[derive(Clone, Copy, Debug)]
pub struct Remeshing<'a> {
    original: &'a ReferenceSurface,
    lengths: Lengths<'a>,
    rounds: u16,
    pins: Option<&'a wgpu::Buffer>,
    segments: Option<&'a wgpu::Buffer>,
    charts: Option<&'a wgpu::Buffer>,
    distance: Option<(f32, u32)>,
}

impl<'a> Remeshing<'a> {
    /// Use one target length in [2⁻³⁰, 2³⁰] for the entire batch.
    /// A zero budget validates and copies the input with its constraints.
    pub fn uniform(original: &'a ReferenceSurface, length: f32, max_rounds: u16) -> Self {
        Self {
            original,
            lengths: Lengths::Uniform(length),
            rounds: max_rounds,
            pins: None,
            segments: None,
            charts: None,
            distance: None,
        }
    }

    /// One target per mesh in batch order. All meshes share the round budget.
    pub fn per_mesh(original: &'a ReferenceSurface, lengths: &'a [f32], max_rounds: u16) -> Self {
        Self {
            lengths: Lengths::Each(lengths),
            ..Self::uniform(original, 1., max_rounds)
        }
    }

    /// Keep nonzero vertices fixed. Supply one u32 per vertex slot.
    /// A pair of pins alone does not prevent splitting their edge.
    pub fn lock(mut self, pins: &'a wgpu::Buffer) -> Self {
        self.pins = Some(pins);
        self
    }

    /// Preserve each marked segment and pin both ends. Supply one u32
    /// per edge slot, nonzero on protected edges. Boundaries are automatic.
    pub fn protect(mut self, segments: &'a wgpu::Buffer) -> Self {
        self.segments = Some(segments);
        self
    }

    /// Preserve edges between different labels. Supply one u32 per face
    /// slot. Each split copies the label on each side.
    pub fn charts(mut self, charts: &'a wgpu::Buffer) -> Self {
        self.charts = Some(charts);
        self
    }

    /// Check seven samples per face in both directions on every candidate.
    /// Require a positive normal tolerance in position units. Bound each
    /// face count separately. This quadratic check can miss larger errors
    /// between samples. Without it only vertices are projected.
    pub fn check_distance(mut self, tolerance: f32, face_limit: u32) -> Self {
        self.distance = Some((tolerance, face_limit));
        self
    }

    fn requests(&self, count: usize) -> Result<Vec<[u32; 4]>, SetupError> {
        self.original.check_count(count)?;
        if let Lengths::Each(lengths) = self.lengths
            && lengths.len() != count
        {
            return Err(SetupError::TargetCount {
                expected: count,
                supplied: lengths.len(),
            });
        }
        if let Some((t, _)) = self.distance
            && !(t > 0. && t.is_normal())
        {
            return Err(SetupError::InvalidDistance);
        }
        let (t, limit) = self.distance.unwrap_or_default();
        let mut requests = vec![[0; 4]; count.max(1)];
        for (m, row) in requests.iter_mut().enumerate() {
            let h = match self.lengths {
                Lengths::Uniform(h) => h,
                Lengths::Each([]) => break,
                Lengths::Each(lengths) => lengths[m],
            };
            if !(2f32.powi(-30)..=2f32.powi(30)).contains(&h) {
                return Err(SetupError::InvalidTargetLength);
            }
            *row = [h.to_bits(), u32::from(self.rounds), t.to_bits(), limit];
        }
        Ok(requests)
    }
}

// The working arrays can be discarded on any refusal. No inverse edits
// or host decisions are needed to roll back.
#[derive(Debug)]
struct Tags {
    pins: wgpu::Buffer,
    segments: wgpu::Buffer,
    charts: wgpu::Buffer,
}

fn whole<'a>(name: &'static str, buffer: &'a wgpu::Buffer) -> Input<'a> {
    Input::bound(name, buffer, buffer.size())
}

impl Tags {
    fn inputs(&self) -> [Input<'_>; 3] {
        [
            whole("pins", &self.pins),
            whole("segments", &self.segments),
            whole("charts", &self.charts),
        ]
    }
}

/// A reusable run with independent output topology, positions, IDs and
/// constraints. Encode again to replace the result from current inputs.
/// Source and output share scratch in queue order.
#[derive(Debug)]
#[must_use = "call encode to remesh the source batch"]
pub struct RemeshingPass {
    source: wgpu::Buffer,
    _source_values: Arc<wgpu::Buffer>,
    working: wgpu::Buffer,
    validate: ValidationPass,
    start: ReportPass<()>,
    seed: ReportPass<()>,
    seed_tags: ReportPass<()>,
    prepare: ReportPass<()>,
    choose: ReportPass<()>,
    edit: ReportPass<()>,
    begin: ReportPass<()>,
    relax: ReportPass<()>,
    assess: Option<ReportPass<()>>,
    decide: ReportPass<()>,
    save_tags: ReportPass<()>,
    save: ReportPass<()>,
    finish: ReportPass<RemeshingReport>,
    rounds: u16,
    output: GpuBatch,
    positions: Positions,
    ids: wgpu::Buffer,
    tags: Tags,
}

impl RemeshingPass {
    /// Record all dispatches without submission, allocation of GPU buffers
    /// or readback. Finished meshes ignore further trials in this execution.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        let bytes = self.source.size();
        encoder.copy_buffer_to_buffer(&self.source, 0, &self.working, 0, bytes);
        self.validate.encode(encoder);
        self.start.encode(encoder);
        // The output gets a fresh revision even when the source is refused.
        encoder.copy_buffer_to_buffer(&self.working, 0, self.output.mesh(), 0, bytes);
        self.seed.encode(encoder);
        self.seed_tags.encode(encoder);
        self.prepare.encode(encoder);
        self.save_tags.encode(encoder);
        self.save.encode(encoder);
        for round in 0..self.rounds {
            if round != 0 {
                self.prepare.encode(encoder);
            }
            for _ in 0..3 {
                self.choose.encode(encoder);
                self.edit.encode(encoder);
            }
            self.begin.encode(encoder);
            for _ in 0..3 {
                self.relax.encode(encoder);
                if let Some(check) = &self.assess {
                    check.encode(encoder);
                }
            }
            self.decide.encode(encoder);
            self.save_tags.encode(encoder);
            self.save.encode(encoder);
        }
        self.finish.encode(encoder);
    }

    /// Last accepted topology per usable mesh. Read live counts on the
    /// GPU or from [RemeshingReport::counts]. Allocation layout is unchanged.
    pub fn output(&self) -> &GpuBatch {
        &self.output
    }

    /// Published position field. Invalid meshes have refused or stale slots.
    pub fn positions(&self) -> &Positions {
        &self.positions
    }

    /// One u32 per vertex. IDs start at the mesh-local input row and
    /// increase for every birth. A new execution starts a new ID scope.
    pub fn vertex_ids(&self) -> &wgpu::Buffer {
        &self.ids
    }

    /// One u32 per output vertex slot, including derived locks.
    pub fn pins(&self) -> &wgpu::Buffer {
        &self.tags.pins
    }

    /// One u32 per output edge slot, including boundaries and chart seams.
    pub fn protected_edges(&self) -> &wgpu::Buffer {
        &self.tags.segments
    }

    /// One u32 label per output face slot.
    pub fn charts(&self) -> &wgpu::Buffer {
        &self.tags.charts
    }

    /// One [RemeshingReport] per mesh, in batch order.
    pub fn reports(&self) -> &wgpu::Buffer {
        self.finish.reports()
    }

    /// Prepare an optional copy of the terminal reports.
    pub fn prepare_readback(&self) -> Result<ReportReadback<RemeshingReport>, SetupError> {
        self.finish.prepare_readback()
    }
}

impl GpuBatch {
    /// Remesh an oriented simplicial surface per workgroup. Publish the
    /// source positions and encode [ReferenceSurface::encode] before the
    /// first run. Keep the original captured across retries. Use the same
    /// mesh order throughout. Input buffers must be distinct and all
    /// attributes must cover the full capacity, including padding.
    ///
    /// The source stays intact. Only meshes with usable reports may be
    /// consumed. All output attributes follow compacted rows. New positions
    /// have w = 0. This operation provides no self-intersection guarantee.
    /// Keep budgets modest. Each free vertex scans every original face.
    pub fn remesh(
        &self,
        source: &Positions,
        rule: Remeshing<'_>,
    ) -> Result<RemeshingPass, SetupError> {
        source.check(self)?;
        let defaults = &self.scratch.defaults;
        let device = &defaults.device;
        let limits = device.limits();
        let max = storage_limit(&limits);
        let layout = self.layout();
        let count = groups(layout, &limits)?;
        let requests = rule.requests(count as usize)?;
        let rows = layout.sizes().rows;
        let v = bytes(rows.vertices);
        let e = bytes(rows.edges);
        let f = bytes(rows.faces);
        let xyz = self.vertex_bytes();
        let prepared_bytes = if rule.distance.is_some() { f * 16 } else { 64 };
        for (name, size) in [
            (
                "remeshing reports",
                u64::from(count.max(1)) * RemeshingReport::BYTES as u64,
            ),
            ("remeshing vertices", xyz),
            ("remeshing segments", e),
            ("remeshing charts", f),
            ("trial triangles", prepared_bytes),
        ] {
            require(name, size, max)?;
        }
        let original = rule.original;
        let tags = [
            Input {
                name: "input pins",
                buffer: rule.pins,
                bytes: v,
            },
            Input {
                name: "input segments",
                buffer: rule.segments,
                bytes: e,
            },
            Input {
                name: "input charts",
                buffer: rule.charts,
                bytes: f,
            },
        ];
        let reserved = [
            self.mesh(),
            self.claims(),
            self.edits(),
            source.values(),
            source.reports(),
            original.triangles(),
            original.reports(),
        ];
        for (i, input) in tags.iter().enumerate() {
            if let Some(buf) = input.buffer {
                if reserved.contains(&buf) || tags[..i].iter().any(|b| b.buffer == Some(buf)) {
                    return Err(SetupError::AliasedBuffers);
                }
                binding(input.name, buf, input.bytes, &limits)?;
            }
        }
        let kernel = |stage: Stage| {
            defaults.remesh[stage as usize]
                .get_or_init(|| ReportKernel::new(device, Operation::Remesh(stage), DEFAULT_LANES))
                .as_ref()
                .map_err(Clone::clone)
        };
        let strict = defaults
            .simplicial
            .get_or_init(|| {
                Validator::with_rules(device, DEFAULT_LANES, ValidationRules::simplicial())
            })
            .as_ref()
            .map_err(Clone::clone)?;
        let topology = |label| {
            self.scratch
                .attach(layout.clone(), storage(device, label, self.mesh().size()))
        };
        let working = topology("remeshing trial");
        let output = topology("remeshed topology");
        let positions = output.positions(&storage(device, "remeshed positions", xyz))?;
        let ids = storage(device, "remeshed IDs", v);
        let allocate_tags = || Tags {
            pins: storage(device, "remeshing pins", v),
            segments: storage(device, "remeshing segments", e),
            charts: storage(device, "remeshing charts", f),
        };
        let output_tags = allocate_tags();
        let work_tags = allocate_tags();
        let work_ids = storage(device, "trial IDs", v);
        let points = storage(device, "trial positions", xyz);
        let moved = storage(device, "projected positions", xyz);
        let prepared = storage(device, "trial triangles", prepared_bytes);
        let requests = params(device, requests.as_flattened());
        let validate = strict.for_batch(&working)?;

        let mesh = working.topology();
        let surfaces = whole("captures", original.reports());
        let triangles = whole("original", original.triangles());
        let start = kernel(Stage::Start)?.bind_reports(
            layout,
            [
                mesh,
                output.topology(),
                whole("stamps", source.reports()),
                whole("validation", validate.reports()),
                surfaces,
                whole("requests", &requests),
            ],
            None,
        )?;
        let job_buffer = Some(start.reports());
        let jobs = whole("jobs", start.reports());
        let current = whole("trial positions", &points);
        let labels = whole("trial IDs", &work_ids);
        let seed = kernel(Stage::Seed)?.bind_reports(
            layout,
            [
                mesh,
                Input::bound("source", source.values(), xyz),
                current,
                labels,
            ],
            job_buffer,
        )?;
        let [p, s, c] = tags;
        let [pins, segments, charts] = work_tags.inputs();
        let seed_tags = kernel(Stage::Tags)?.bind_reports(
            layout,
            [mesh, p, s, c, pins, segments, charts],
            job_buffer,
        )?;
        let prepare = kernel(Stage::Prepare)?.bind_reports(
            layout,
            [mesh, current, labels, pins, segments, charts, jobs],
            None,
        )?;
        let trials = whole("trials", prepare.reports());
        let choose = kernel(Stage::Choose)?.bind_reports(
            layout,
            [mesh, current, labels, pins, segments],
            Some(prepare.reports()),
        )?;
        let claims = Input::bound(
            "claims",
            self.claims(),
            bytes(layout.validation_claim_words()),
        );
        let edit = kernel(Stage::Edit)?.bind_reports(
            layout,
            [mesh, claims, current, labels, pins, segments, charts],
            Some(prepare.reports()),
        )?;
        let begin = kernel(Stage::Begin)?.bind_reports(layout, [trials, surfaces, jobs], None)?;
        let candidates = whole("trial triangles", &prepared);
        let projected = whole("projected positions", &moved);
        let relax = kernel(Stage::Relax)?.bind_reports(
            layout,
            [
                mesh, current, pins, triangles, surfaces, projected, candidates,
            ],
            Some(begin.reports()),
        )?;
        let assess = if rule.distance.is_some() {
            Some(kernel(Stage::Assess)?.bind_reports(
                layout,
                [triangles, surfaces, candidates],
                Some(begin.reports()),
            )?)
        } else {
            None
        };
        let decide = kernel(Stage::Decide)?.bind_reports(
            layout,
            [trials, whole("evaluation", begin.reports())],
            job_buffer,
        )?;
        let [p, s, c] = output_tags.inputs();
        let save_tags = kernel(Stage::Tags)?.bind_reports(
            layout,
            [mesh, pins, segments, charts, p, s, c],
            job_buffer,
        )?;
        let save = kernel(Stage::Save)?.bind_reports(
            layout,
            [
                mesh,
                output.topology(),
                current,
                projected,
                whole("published", positions.values()),
                labels,
                whole("output IDs", &ids),
            ],
            job_buffer,
        )?;
        let finish = kernel(Stage::Finish)?.bind_reports(
            layout,
            [
                output.topology(),
                jobs,
                whole("published", positions.values()),
                whole("output segments", &output_tags.segments),
                whole("stamps", positions.reports()),
            ],
            None,
        )?;
        Ok(RemeshingPass {
            source: self.mesh().clone(),
            _source_values: source.values.clone(),
            working: working.mesh,
            validate,
            start,
            seed,
            seed_tags,
            prepare,
            choose,
            edit,
            begin,
            relax,
            assess,
            decide,
            save_tags,
            save,
            finish,
            rounds: rule.rounds,
            output,
            positions,
            ids,
            tags: output_tags,
        })
    }
}
