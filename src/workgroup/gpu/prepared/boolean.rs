//! Select into a fresh allocation. Completion gates each job on validation.
use super::cleanup::{BooleanAttributes, BooleanCleanup, BooleanEdits, CleanupPass};
use super::{
    BatchLayout, DEFAULT_LANES, Input, Preparation, PreparedPair, PreparedSolid, ReportPass,
    ReportReadback, SetupError, Stage, input, params, require, storage, storage_limit,
};
use crate::workgroup::{
    BooleanOp, BooleanReport, Counts, SplitLayout,
    gpu::{BatchScratch, BuildPass, GpuBatch, Positions, TriangleBuilder},
};

/// A prepared one-shot Boolean. Each trial owns an empty destination.
#[derive(Debug)]
#[must_use = "call encode to build and check this operation"]
pub struct BooleanPass {
    construct: Construction,
    validate: BooleanValidation,
}

#[derive(Debug)]
struct Construction {
    select: ReportPass<BooleanReport>,
    index: ReportPass<BooleanReport>,
    cleanup: Option<CleanupPass>,
}

/// Select and index a display candidate without allocating validation
/// scratch, building half-edges or certifying the result.
#[derive(Debug)]
#[must_use = "record the preview before using the candidate"]
pub struct BooleanPreviewPass {
    construct: Construction,
    candidate: BooleanCandidate,
}

/// Indexed triangles awaiting optional validation. Treat every returned
/// buffer as immutable. Only slots with BooleanStatus::Indexed are complete.
/// For XOR both slots must be Indexed before using either one. Even then
/// the candidate can have open boundaries or unwanted contacts.
#[derive(Debug)]
pub struct BooleanCandidate {
    defaults: std::sync::Arc<super::Defaults>,
    layout: SplitLayout,
    jobs: u32,
    count: u32,
    cap: u32,
    options: wgpu::Buffer,
    points: wgpu::Buffer,
    triangles: wgpu::Buffer,
    origins: wgpu::Buffer,
    sizes: wgpu::Buffer,
    indexed: wgpu::Buffer,
    edits: Option<BooleanEdits>,
}

/// Build and certify the very same indexed data as a preview.
#[derive(Debug)]
#[must_use = "record the validation after the preview"]
pub struct BooleanValidation {
    prefix: wgpu::Buffer,
    build: BuildPass,
    check: PreparedSolid,
    output: BooleanOutput,
}

/// Result meshes and their provenance. Consume only slots whose
/// [BooleanReport] is valid. Failed slots have no live elements.
#[derive(Debug)]
pub struct BooleanOutput {
    layout: SplitLayout,
    batch: GpuBatch,
    positions: Positions,
    triangles: wgpu::Buffer,
    origins: wgpu::Buffer,
    edits: Option<BooleanEdits>,
    finish: ReportPass<BooleanReport>,
}

impl PreparedPair {
    /// Select a regularized mesh Boolean. Capacity counts faces per
    /// output slot, with a minimum allocation of one. XOR reserves
    /// two slots per job. Reuse the prepared pair across operations.
    pub fn select(&self, operation: BooleanOp, capacity: u32) -> Result<BooleanPass, SetupError> {
        self.preview(operation, capacity)?.checked()
    }

    /// Select an indexed candidate. The ordinary split, fragment checks
    /// and classification still apply. Use [Self::select] for checked solids.
    pub fn preview(
        &self,
        operation: BooleanOp,
        capacity: u32,
    ) -> Result<BooleanPreviewPass, SetupError> {
        self.selection(operation, capacity, None)
    }

    /// For early snapping use Intersections::match_seams before encoding
    /// the intersection plan. This method makes later, single-round edits before
    /// building or certifying it. The original splits remain reusable. Pass
    /// source attributes in FaceSplit row order to guard discontinuities.
    /// Read BooleanOutput::edits for the actual corner donors. A refused
    /// result can be retried with select on this same classified pair.
    pub fn select_with_cleanup(
        &self,
        operation: BooleanOp,
        capacity: u32,
        options: BooleanCleanup,
        attributes: Option<&[BooleanAttributes]>,
    ) -> Result<BooleanPass, SetupError> {
        self.preview_with_cleanup(operation, capacity, options, attributes)?
            .checked()
    }

    /// Apply the same selected-boundary edits as [Self::select_with_cleanup]
    /// before indexing is finalized. Keep the per-corner donor table.
    pub fn preview_with_cleanup(
        &self,
        operation: BooleanOp,
        capacity: u32,
        options: BooleanCleanup,
        attributes: Option<&[BooleanAttributes]>,
    ) -> Result<BooleanPreviewPass, SetupError> {
        self.selection(operation, capacity, Some((options, attributes)))
    }

    fn selection(
        &self,
        operation: BooleanOp,
        capacity: u32,
        cleanup: Option<(BooleanCleanup, Option<&[BooleanAttributes]>)>,
    ) -> Result<BooleanPreviewPass, SetupError> {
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
        Ok(BooleanPreviewPass {
            construct: Construction {
                select,
                index,
                cleanup,
            },
            candidate: BooleanCandidate {
                defaults: defaults.clone(),
                layout: self.layout(),
                jobs,
                count,
                cap,
                options,
                points,
                triangles,
                origins,
                sizes,
                indexed: report,
                edits,
            },
        })
    }
}

impl BooleanCandidate {
    /// Per-corner provenance and diagnostics for an edited preview.
    pub fn edits(&self) -> Option<&BooleanEdits> {
        self.edits.as_ref()
    }

    pub fn layout(&self) -> SplitLayout {
        self.layout
    }
    /// Four f32s per vertex. Slot i starts at 3 * capacity * i vertices.
    pub fn positions(&self) -> &wgpu::Buffer {
        &self.points
    }
    /// Three local u32 indices per face. Slot i starts at capacity * i faces.
    pub fn triangles(&self) -> &wgpu::Buffer {
        &self.triangles
    }
    /// Same source piece IDs as [BooleanOutput::origins].
    pub fn origins(&self) -> &wgpu::Buffer {
        &self.origins
    }
    /// One BooleanReport per slot. Ignore counts unless the slot is Indexed.
    pub fn reports(&self) -> &wgpu::Buffer {
        &self.indexed
    }

    /// Stage candidate reports using this split layout. Check both slots for XOR.
    pub fn prepare_readback(&self) -> Result<ReportReadback<BooleanReport>, SetupError> {
        let reader = ReportReadback::for_rows(&self.defaults.device, &self.indexed, self.count)?;
        Ok(match self.layout {
            SplitLayout::Compact => reader,
            SplitLayout::Wide => reader.with_decoder(|slot| {
                BooleanReport::from_bytes_with_layout(slot, SplitLayout::Wide)
            }),
        })
    }

    /// Allocate validation resources only if requested. Record and submit
    /// this after the original preview, without intervening buffer edits.
    pub fn validate(self) -> Result<BooleanValidation, SetupError> {
        let Self {
            defaults,
            layout: format,
            jobs,
            count,
            cap,
            options,
            points,
            triangles,
            origins,
            sizes: mesh_sizes,
            indexed,
            edits: provenance,
        } = self;
        let device = &defaults.device;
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
            .for_batch(&batch, &mesh_sizes, &triangles)?;
        let positions = batch.positions(&points)?;
        let check = batch.prepare_solid(&positions, Preparation::new(cap))?;
        let finish = Stage::Certify.kernel(&defaults)?.bind_rows(
            count,
            u64::from(jobs),
            [
                input("mesh", batch.mesh()),
                input("indexed", &indexed),
                input("build", build.reports()),
                input("solid", check.reports()),
                input("Boolean operation", &options),
            ],
            None,
            None,
        )?;
        Ok(BooleanValidation {
            prefix,
            build,
            check,
            output: BooleanOutput {
                layout: format,
                batch,
                positions,
                triangles,
                origins,
                edits: provenance,
                finish,
            },
        })
    }
}

impl Construction {
    fn encode(self, e: &mut wgpu::CommandEncoder) {
        self.select.encode(e);
        self.index.encode(e);
        if let Some(cleanup) = self.cleanup {
            cleanup.plan.encode(e);
            cleanup.repack.encode(e);
        }
    }
}

impl BooleanPreviewPass {
    fn checked(self) -> Result<BooleanPass, SetupError> {
        Ok(BooleanPass {
            construct: self.construct,
            validate: self.candidate.validate()?,
        })
    }

    /// Record only selection and indexing. No readback is required.
    pub fn encode(self, e: &mut wgpu::CommandEncoder) -> BooleanCandidate {
        self.construct.encode(e);
        self.candidate
    }
}

impl BooleanPass {
    /// Record selection through final validation without readback.
    pub fn encode(self, e: &mut wgpu::CommandEncoder) -> BooleanOutput {
        self.construct.encode(e);
        self.validate.encode(e)
    }
}

impl BooleanValidation {
    /// Record topology construction and all final solid checks.
    pub fn encode(self, e: &mut wgpu::CommandEncoder) -> BooleanOutput {
        let result = self.output;
        e.copy_buffer_to_buffer(&self.prefix, 0, result.batch.mesh(), 0, self.prefix.size());
        self.build.encode(e);
        result.positions.mark_written(e);
        self.check.encode(e);
        result.finish.encode(e);
        // A refusal may have retired all rows of its transient mesh.
        result.positions.mark_written(e);
        result
    }
}

impl BooleanOutput {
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
