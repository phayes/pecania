//! Construct indexed triangles. Only an explicit request prepares solid geometry.
use super::cleanup::{BooleanAttributes, BooleanCleanup, BooleanEdits, CleanupPass};
use super::{
    BatchLayout, DEFAULT_LANES, Input, Preparation, PreparedGeometry, PreparedPair, PreparedSolid,
    ReportPass, ReportReadback, SetupError, Stage, input, params, require, storage, storage_limit,
};
use crate::workgroup::{
    BooleanOp, BooleanReport, Checks, Counts, MeshCheckReport, SplitLayout, VertexReport,
    gpu::{BatchScratch, BuildPass, GpuBatch, Positions, TriangleBuilder},
};

/// Record selection, indexing, and any requested seam edits.
#[derive(Debug)]
#[must_use = "record construction before using the mesh"]
pub struct BooleanPass {
    select: ReportPass<BooleanReport>,
    index: ReportPass<BooleanReport>,
    cleanup: Option<CleanupPass>,
    mesh: IndexedMesh,
}

/// An immutable batch of indexed triangles. Counts and indices are local
/// to each slot. Unchecked geometry can have defects. Inspect the producer
/// reports before consuming any slot, including both slots of an XOR.
#[derive(Debug)]
pub struct IndexedMesh<S = BooleanSource> {
    pub(super) defaults: std::sync::Arc<super::Defaults>,
    pub(super) count: u32,
    pub(super) cap: u32,
    pub(super) points: wgpu::Buffer,
    pub(super) triangles: wgpu::Buffer,
    pub(super) sizes: wgpu::Buffer,
    pub(super) generation: u32,
    pub(super) source: S,
}

/// Per-operation metadata, kept separate from mesh validity.
#[derive(Debug)]
pub struct BooleanSource {
    layout: SplitLayout,
    jobs: u32,
    options: wgpu::Buffer,
    origins: wgpu::Buffer,
    pub(super) indexed: wgpu::Buffer,
    edits: Option<BooleanEdits>,
    policy: super::BooleanPolicy,
}

/// Build adjacency, capture the indexed mesh and prepare its spatial
/// index. Keep all source buffers immutable until execution completes.
#[derive(Debug)]
#[must_use = "record after the last writer of the indexed buffers"]
pub struct IndexedPreparation<'a, S> {
    source: &'a IndexedMesh<S>,
    start: IndexedStart,
    batch: GpuBatch,
    positions: Positions,
    geometry: PreparedGeometry,
}

#[derive(Debug)]
struct IndexedStart {
    prefix: wgpu::Buffer,
    build: BuildPass,
    checks: Option<ReportPass<MeshCheckReport>>,
    publish: ReportPass<VertexReport>,
    peers: Option<ReportPass<crate::workgroup::PreparedReport>>,
}

impl IndexedStart {
    fn encode(&self, e: &mut wgpu::CommandEncoder, batch: &GpuBatch) {
        e.copy_buffer_to_buffer(&self.prefix, 0, batch.mesh(), 0, self.prefix.size());
        self.build.encode(e);
        if let Some(pass) = &self.checks {
            pass.encode(e);
        }
        self.publish.encode(e);
    }
}

/// Explicitly check a Boolean result for publication as editable topology.
#[derive(Debug)]
#[must_use = "record after mesh construction"]
pub struct SolidPreparation {
    start: IndexedStart,
    check: PreparedSolid,
    output: CheckedMesh,
}

/// Result meshes and their provenance. Consume only slots whose
/// [BooleanReport] is valid. Failed slots have no live elements.
#[derive(Debug)]
pub struct CheckedMesh {
    policy: super::BooleanPolicy,
    layout: SplitLayout,
    batch: GpuBatch,
    positions: Positions,
    triangles: wgpu::Buffer,
    origins: wgpu::Buffer,
    edits: Option<BooleanEdits>,
    finish: ReportPass<BooleanReport>,
}

// Identical output limits, allocation and provenance for fused and staged calls.
pub(super) struct Output {
    jobs: u32,
    count: u32,
    pub cap: u32,
    pub origins: wgpu::Buffer,
    pub points: wgpu::Buffer,
    pub triangles: wgpu::Buffer,
    pub sizes: wgpu::Buffer,
}

impl Output {
    pub fn new(
        device: &wgpu::Device,
        jobs: u32,
        operation: BooleanOp,
        capacity: u32,
    ) -> Result<Self, SetupError> {
        let limits = device.limits();
        let outputs = u64::from(jobs) * u64::from(operation.slots());
        require(
            "Boolean outputs",
            outputs,
            u64::from(limits.max_compute_workgroups_per_dimension),
        )?;
        let count = outputs as u32;
        let cap = capacity.max(1);
        require("Boolean faces per output", u64::from(cap), 65536)?;
        let slots = outputs.max(1) * u64::from(cap);
        require("Boolean positions", slots, storage_limit(&limits) / 48)?;
        let origins = storage(device, "source pieces", 4 * slots);
        let points = storage(device, "Boolean positions", 48 * slots);
        let triangles = storage(device, "Boolean indices", 12 * slots);
        let sizes = storage(device, "Boolean mesh counts", 8 * outputs.max(1));
        Ok(Self {
            jobs,
            count,
            cap,
            origins,
            points,
            triangles,
            sizes,
        })
    }

    pub fn slots(&self) -> u64 {
        u64::from(self.count.max(1)) * u64::from(self.cap)
    }

    pub fn finish(
        self,
        defaults: &std::sync::Arc<super::Defaults>,
        policy: super::BooleanPolicy,
        options: wgpu::Buffer,
        indexed: wgpu::Buffer,
        edits: Option<BooleanEdits>,
    ) -> IndexedMesh {
        IndexedMesh {
            defaults: defaults.clone(),
            count: self.count,
            cap: self.cap,
            points: self.points,
            triangles: self.triangles,
            sizes: self.sizes,
            generation: super::checks::generation(),
            source: BooleanSource {
                layout: policy.layout,
                jobs: self.jobs,
                options,
                origins: self.origins,
                indexed,
                edits,
                policy,
            },
        }
    }
}

impl PreparedPair {
    /// Construct indexed triangles. Capacity counts faces per output slot.
    /// XOR reserves two slots. No output validation or topology allocation.
    pub fn construct(
        &self,
        operation: BooleanOp,
        capacity: u32,
    ) -> Result<BooleanPass, SetupError> {
        self.construct_with_attributes(operation, capacity, None)
    }

    /// Protect per-corner attributes when the policy allows seam cleanup.
    pub fn construct_with_attributes(
        &self,
        operation: BooleanOp,
        capacity: u32,
        attributes: Option<&[BooleanAttributes]>,
    ) -> Result<BooleanPass, SetupError> {
        let cleanup = (self.policy.tolerance > 0.).then_some((
            BooleanCleanup {
                short_edge: self.policy.tolerance,
                ..Default::default()
            },
            attributes,
        ));
        self.selection(operation, capacity, cleanup)
    }

    /// Explicit local edit controls for a pair built without a motion policy.
    /// Read edits().corners() for the actual attribute donors.
    pub fn construct_with_cleanup(
        &self,
        operation: BooleanOp,
        capacity: u32,
        options: BooleanCleanup,
        attributes: Option<&[BooleanAttributes]>,
    ) -> Result<BooleanPass, SetupError> {
        if self.configured
            && (options.short_edge > self.policy.tolerance
                || options.simplify_distance > self.policy.tolerance)
        {
            return Err(SetupError::InvalidTolerance);
        }
        self.selection(operation, capacity, Some((options, attributes)))
    }

    fn selection(
        &self,
        operation: BooleanOp,
        capacity: u32,
        cleanup: Option<(BooleanCleanup, Option<&[BooleanAttributes]>)>,
    ) -> Result<BooleanPass, SetupError> {
        let defaults = &self.defaults;
        let device = &defaults.device;
        let output = Output::new(device, self.pass.len(), operation, capacity)?;
        let count = output.count;
        let options = params(device, &[operation as u32, output.cap]);
        let select = Stage::Select
            .split_kernel(defaults, self.layout())?
            .bind_rows(
                count,
                u64::from(count),
                [
                    input("source captures", &self.descriptors),
                    input("classification", self.reports()),
                    input("split faces", self.faces()),
                    input("neighbors", &self.links),
                    input("membership", self.sides()),
                    input("Boolean operation", &options),
                    input("source pieces", &output.origins),
                ],
                None,
                None,
            )?;
        let index = Stage::Index
            .split_kernel(defaults, self.layout())?
            .bind_rows(
                count,
                u64::from(count),
                [
                    input("selection", select.reports()),
                    input("split faces", self.faces()),
                    input("source pieces", &output.origins),
                    Input {
                        name: "corner buckets",
                        buffer: None,
                        bytes: 16 * output.slots(),
                    },
                    input("points", &output.points),
                    input("indices", &output.triangles),
                    input("counts", &output.sizes),
                ],
                None,
                None,
            )?;
        let mut policy = self.policy;
        policy.cleanup = cleanup.map(|(options, _)| options);
        policy.tolerance = policy
            .cleanup
            .map_or(0., |c| c.short_edge.max(c.simplify_distance));
        let (cleanup, edits) = if let Some((options, attributes)) = cleanup {
            let buffers = super::cleanup::Buffers {
                indexed: index.reports(),
                points: &output.points,
                triangles: &output.triangles,
                sizes: &output.sizes,
                origins: &output.origins,
            };
            let (pass, edits) = CleanupPass::new(self, count, options, attributes, buffers)?;
            (Some(pass), Some(edits))
        } else {
            (None, None)
        };
        let indexed = cleanup
            .as_ref()
            .map_or(index.reports(), |p| p.repack.reports());
        let report = indexed.clone();
        Ok(BooleanPass {
            select,
            index,
            cleanup,
            mesh: output.finish(defaults, policy, options, report, edits),
        })
    }
}

impl<S> IndexedMesh<S> {
    /// Number of output slots. Inspect the producer reports for live counts.
    pub fn len(&self) -> u32 {
        self.count
    }
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
    pub fn capacity(&self) -> u32 {
        self.cap
    }
    /// Four f32s per vertex. The vertex stride for Boolean results is
    /// three times the face capacity. Raw imports use the supplied stride.
    pub fn positions(&self) -> &wgpu::Buffer {
        &self.points
    }
    /// Three local u32 indices per face. Slot i starts at capacity * i faces.
    pub fn triangles(&self) -> &wgpu::Buffer {
        &self.triangles
    }
}
impl IndexedMesh {
    /// Settings that produced this mesh. Independent of any output checks.
    pub fn policy(&self) -> super::BooleanPolicy {
        self.source.policy
    }
    pub fn edits(&self) -> Option<&BooleanEdits> {
        self.source.edits.as_ref()
    }
    pub fn layout(&self) -> SplitLayout {
        self.source.layout
    }
    /// Same source piece IDs as [CheckedMesh::origins].
    pub fn origins(&self) -> &wgpu::Buffer {
        &self.source.origins
    }
    /// One BooleanReport per slot. Ignore counts unless the slot is Indexed.
    pub fn reports(&self) -> &wgpu::Buffer {
        &self.source.indexed
    }

    /// Stage construction reports using this split layout. Check both slots for XOR.
    pub fn prepare_readback(&self) -> Result<ReportReadback<BooleanReport>, SetupError> {
        let reader =
            ReportReadback::for_rows(&self.defaults.device, &self.source.indexed, self.count)?;
        Ok(match self.layout() {
            SplitLayout::Compact => reader,
            SplitLayout::Wide => reader.with_decoder(|slot| {
                BooleanReport::from_bytes_with_layout(slot, SplitLayout::Wide)
            }),
        })
    }

    /// Reuse this result as a Boolean operand. Incomplete jobs, including
    /// either slot of a failed XOR, cannot enter the next operation.
    /// No solid validation runs unless explicitly requested.
    pub fn prepare_geometry(&self) -> Result<IndexedPreparation<'_, BooleanSource>, SetupError> {
        self.prepare_geometry_with_checks(Checks::empty())
    }

    /// Require individual diagnostic checks as a condition of capture.
    pub fn prepare_geometry_with_checks(
        &self,
        checks: Checks,
    ) -> Result<IndexedPreparation<'_, BooleanSource>, SetupError> {
        let mut plan = self.capture_indexed(3 * self.cap, Some(self.reports()), checks)?;
        // One slot for every regular job and two for every XOR.
        // CheckedMesh publication already guards the two reports in certify.
        if self.count > self.source.jobs {
            plan.start.peers = Some(Stage::XorCaptures.kernel(&self.defaults)?.bind_rows(
                self.count,
                u64::from(self.count.div_ceil(2 * DEFAULT_LANES)),
                [],
                Some(plan.geometry.surface().descriptors()),
                None,
            )?);
        }
        Ok(plan)
    }
}

impl IndexedMesh<super::Imported> {
    /// Build adjacency and a spatial index over resident indexed arrays.
    /// See [PreparedGeometry] for the unchecked Boolean preconditions.
    pub fn prepare_geometry(&self) -> Result<IndexedPreparation<'_, super::Imported>, SetupError> {
        self.prepare_geometry_with_checks(Checks::empty())
    }

    /// Require individual diagnostic checks as a condition of capture.
    pub fn prepare_geometry_with_checks(
        &self,
        checks: Checks,
    ) -> Result<IndexedPreparation<'_, super::Imported>, SetupError> {
        self.capture_indexed(self.source.vertices, None, checks)
    }
}

impl<S> IndexedMesh<S> {
    fn capture_indexed(
        &self,
        vertices: u32,
        prior: Option<&wgpu::Buffer>,
        required: Checks,
    ) -> Result<IndexedPreparation<'_, S>, SetupError> {
        let defaults = &self.defaults;
        let device = &defaults.device;
        let cap = self.cap;
        let count = self.count;
        let limits = device.limits();
        let sizes = Counts {
            faces: cap,
            vertices,
            edges: 3 * cap,
        };
        let layout =
            BatchLayout::empty(&vec![sizes; count as usize]).map_err(SetupError::Layout)?;
        let (claims, edits) = BatchScratch::requirements(&[&layout], &limits)?;
        let (batch, prefix) =
            BatchScratch::allocate(defaults.clone(), claims, edits).with_prefix(layout);
        let build = defaults
            .triangles
            .get_or_init(|| TriangleBuilder::new(device, DEFAULT_LANES))
            .as_ref()
            .map_err(Clone::clone)?
            .for_batch(&batch, &self.sizes, &self.triangles)?;
        let positions = batch.positions(&self.points)?;
        let checks = (required != Checks::empty())
            .then(|| self.diagnose(required, vertices, prior))
            .transpose()?;
        let settings = params(
            device,
            &[
                u32::from(prior.is_some()),
                cap,
                required.bits(),
                self.generation,
            ],
        );
        let n = u64::from(count.max(1));
        let publish = Stage::PublishIndexed.kernel(defaults)?.bind_reports(
            batch.layout(),
            [
                input("indexed mesh", batch.mesh()),
                input("build", build.reports()),
                input("points", &self.points),
                Input {
                    name: "construction",
                    buffer: prior,
                    bytes: if prior.is_some() { n * 64 } else { 64 },
                },
                Input {
                    name: "required checks",
                    buffer: checks.as_ref().map(ReportPass::reports),
                    bytes: if checks.is_some() { n * 104 } else { 104 },
                },
                input("source options", &settings),
            ],
            Some(positions.reports()),
        )?;
        let geometry = batch.prepare_geometry(&positions, Preparation::new(cap))?;
        Ok(IndexedPreparation {
            source: self,
            start: IndexedStart {
                prefix,
                build,
                checks,
                publish,
                peers: None,
            },
            batch,
            positions,
            geometry,
        })
    }
}

impl<S> IndexedPreparation<'_, S> {
    /// Builder diagnostics. Clone the buffer handle before consuming the plan.
    pub fn build_reports(&self) -> &wgpu::Buffer {
        self.start.build.reports()
    }
    /// Optional reports of the individual checks requested on indexed data.
    pub fn checks(&self) -> Option<&ReportPass<MeshCheckReport>> {
        self.start.checks.as_ref()
    }
    /// Build once. To require a certificate, call [PreparedGeometry::validate_solid]
    /// on the returned snapshot and record that separate validation pass.
    pub fn encode(mut self, e: &mut wgpu::CommandEncoder) -> PreparedGeometry {
        self.start.encode(e, &self.batch);
        if let Some(guard) = self.start.peers.take() {
            self.geometry.pair_slots(guard);
        }
        self.geometry.encode_capture(e);
        self.geometry
    }
}

impl IndexedPreparation<'_, BooleanSource> {
    /// Check the result and publish editable topology with provenance.
    /// Use [Self::encode] and [PreparedGeometry::validate_solid] instead
    /// when retaining a certified snapshot for subsequent selections.
    pub fn validate_solid(self) -> Result<SolidPreparation, SetupError> {
        self.validate_solid_with_budget(8192, 262144)
    }
    /// Set per-lane test and visit limits for contacts and orientation.
    pub fn validate_solid_with_budget(
        self,
        tests: u32,
        visits: u32,
    ) -> Result<SolidPreparation, SetupError> {
        let IndexedPreparation {
            source: mesh,
            start,
            batch,
            positions,
            geometry,
        } = self;
        let source = &mesh.source;
        let check = geometry.validate_solid_with_budget(tests, visits)?;
        let finish = Stage::Certify.kernel(&mesh.defaults)?.bind_rows(
            mesh.count,
            u64::from(source.jobs),
            [
                input("mesh", batch.mesh()),
                input("indexed", &source.indexed),
                input("build", start.build.reports()),
                input("solid", check.reports()),
                input("Boolean operation", &source.options),
            ],
            None,
            None,
        )?;
        Ok(SolidPreparation {
            start,
            check,
            output: CheckedMesh {
                policy: mesh.policy(),
                layout: source.layout,
                batch,
                positions,
                triangles: mesh.triangles.clone(),
                origins: source.origins.clone(),
                edits: source.edits.clone(),
                finish,
            },
        })
    }
}

impl BooleanPass {
    pub fn encode(self, e: &mut wgpu::CommandEncoder) -> IndexedMesh {
        self.select.encode(e);
        self.index.encode(e);
        if let Some(cleanup) = self.cleanup {
            cleanup.plan.encode(e);
            cleanup.repack.encode(e);
        }
        self.mesh
    }
}

impl SolidPreparation {
    /// Record topology construction and all final solid checks.
    pub fn encode(self, e: &mut wgpu::CommandEncoder) -> CheckedMesh {
        let result = self.output;
        self.start.encode(e, &result.batch);
        self.check.encode_capture(e);
        self.check.encode_validation(e);
        result.finish.encode(e);
        // A refusal may have retired all rows of its transient mesh.
        result.positions.mark_written(e);
        result
    }
}

impl CheckedMesh {
    /// Construction evidence is independent of solid validation.
    pub fn policy(&self) -> super::BooleanPolicy {
        self.policy
    }
    pub fn layout(&self) -> SplitLayout {
        self.layout
    }
    pub fn batch(&self) -> &GpuBatch {
        &self.batch
    }
    pub fn positions(&self) -> &Positions {
        &self.positions
    }
    /// Three consecutive mesh-local u32s per selected face.
    pub fn triangles(&self) -> &wgpu::Buffer {
        &self.triangles
    }
    /// One job-relative piece ID per face. Decode with
    /// [crate::workgroup::BooleanOrigin] or the WESL `piece_face`
    /// and `boolean::corner` helpers. Bit 31 reverses winding.
    /// Identifies the surviving face. After cleanup use edits().corners
    /// for per-corner attribute transfer instead of the original triple.
    pub fn origins(&self) -> &wgpu::Buffer {
        &self.origins
    }
    /// Per-output diagnostics and per-corner provenance when cleanup ran.
    pub fn edits(&self) -> Option<&BooleanEdits> {
        self.edits.as_ref()
    }
    pub fn reports(&self) -> &wgpu::Buffer {
        self.finish.reports()
    }
    pub fn prepare_readback(&self) -> Result<ReportReadback<BooleanReport>, SetupError> {
        let reader = self.finish.prepare_readback()?;
        Ok(match self.layout {
            SplitLayout::Compact => reader,
            SplitLayout::Wide => reader.with_decoder(|slot| {
                BooleanReport::from_bytes_with_layout(slot, SplitLayout::Wide)
            }),
        })
    }
}
