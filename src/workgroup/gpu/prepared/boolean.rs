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
    prefix: wgpu::Buffer,
    select: ReportPass<BooleanReport>,
    index: ReportPass<BooleanReport>,
    cleanup: Option<CleanupPass>,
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
        let build = defaults
            .triangles
            .get_or_init(|| TriangleBuilder::new(device, DEFAULT_LANES))
            .as_ref()
            .map_err(Clone::clone)?
            .for_batch(&batch, &sizes, &triangles)?;
        let positions = batch.positions(&points)?;
        let check = batch.prepare_solid(&positions, Preparation::new(cap))?;
        let finish = Stage::Certify.kernel(defaults)?.bind_rows(
            count,
            u64::from(jobs),
            [
                input("mesh", batch.mesh()),
                input("indexed", indexed),
                input("build", build.reports()),
                input("solid", check.reports()),
                input("Boolean operation", &options),
            ],
            None,
            None,
        )?;
        Ok(BooleanPass {
            prefix,
            select,
            index,
            cleanup,
            build,
            check,
            output: BooleanOutput {
                layout: self.layout(),
                batch,
                positions,
                triangles,
                origins,
                edits,
                finish,
            },
        })
    }
}

impl BooleanPass {
    /// Record the selection through final validation without readback.
    pub fn encode(self, e: &mut wgpu::CommandEncoder) -> BooleanOutput {
        let result = self.output;
        e.copy_buffer_to_buffer(&self.prefix, 0, result.batch.mesh(), 0, self.prefix.size());
        self.select.encode(e);
        self.index.encode(e);
        if let Some(cleanup) = self.cleanup {
            cleanup.plan.encode(e);
            cleanup.repack.encode(e);
        }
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
