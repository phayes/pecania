//! Construct indexed triangles. Only an explicit request prepares solid geometry.
use super::cleanup::{BooleanAttributes, BooleanCleanup, BooleanEdits, CleanupPass};
use super::{
    BatchLayout, DEFAULT_LANES, Input, Preparation, PreparedPair, PreparedSolid, ReportPass,
    ReportReadback, SetupError, Stage, input, params, require, storage, storage_limit,
};
use crate::workgroup::{
    BooleanOp, BooleanReport, Counts, SplitLayout,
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

/// Build connectivity and check a Boolean result on request.
#[derive(Debug)]
#[must_use = "record after mesh construction"]
pub struct SolidPreparation {
    prefix: wgpu::Buffer,
    build: BuildPass,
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
        let limits = device.limits();
        let jobs = self.pass.len();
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
        let options = params(device, &[operation as u32, cap]);
        let select = Stage::Select
            .split_kernel(defaults, self.layout())?
            .bind_rows(
                count,
                outputs,
                [
                    input("source captures", &self.descriptors),
                    input("classification", self.reports()),
                    input("split faces", self.faces()),
                    input("neighbors", &self.links),
                    input("membership", self.sides()),
                    input("Boolean operation", &options),
                    input("source pieces", &origins),
                ],
                None,
                None,
            )?;
        let points = storage(device, "Boolean positions", 48 * slots);
        let triangles = storage(device, "Boolean indices", 12 * slots);
        let sizes = storage(device, "Boolean mesh counts", 8 * outputs.max(1));
        let index = Stage::Index
            .split_kernel(defaults, self.layout())?
            .bind_rows(
                count,
                outputs,
                [
                    input("selection", select.reports()),
                    input("split faces", self.faces()),
                    input("source pieces", &origins),
                    Input {
                        name: "corner buckets",
                        buffer: None,
                        bytes: 16 * slots,
                    },
                    input("points", &points),
                    input("indices", &triangles),
                    input("counts", &sizes),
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
                points: &points,
                triangles: &triangles,
                sizes: &sizes,
                origins: &origins,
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
            mesh: IndexedMesh {
                defaults: defaults.clone(),
                count,
                cap,
                points,
                triangles,
                sizes,
                generation: super::checks::generation(),
                source: BooleanSource {
                    layout: self.layout(),
                    jobs,
                    options,
                    origins,
                    indexed: report,
                    edits,
                    policy,
                },
            },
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

    /// Explicitly request topology, capture and solid checks. The indexed
    /// data must stay immutable through submission and remain available on
    /// refusal. Only slots with a Valid final report authorize solid use.
    pub fn prepare_solid(&self) -> Result<SolidPreparation, SetupError> {
        let defaults = &self.defaults;
        let device = &defaults.device;
        let cap = self.cap;
        let count = self.count;
        let source = &self.source;
        let limits = device.limits();
        let sizes = Counts {
            faces: cap,
            vertices: 3 * cap,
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
        let check = batch
            .prepare_geometry(&positions, Preparation::new(cap))?
            .validate_solid()?;
        let finish = Stage::Certify.kernel(defaults)?.bind_rows(
            count,
            u64::from(source.jobs),
            [
                input("mesh", batch.mesh()),
                input("indexed", &source.indexed),
                input("build", build.reports()),
                input("solid", check.reports()),
                input("Boolean operation", &source.options),
            ],
            None,
            None,
        )?;
        Ok(SolidPreparation {
            prefix,
            build,
            check,
            output: CheckedMesh {
                policy: self.policy(),
                layout: source.layout,
                batch,
                positions,
                triangles: self.triangles.clone(),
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
        e.copy_buffer_to_buffer(&self.prefix, 0, result.batch.mesh(), 0, self.prefix.size());
        self.build.encode(e);
        result.positions.mark_written(e);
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
    /// One job-relative piece ID per face. Bit 31 reverses winding.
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
