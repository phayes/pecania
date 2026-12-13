//! Oriented links on every boundary of each mesh.
use super::{
    BoundaryReport, DEFAULT_LANES, GpuBatch, Input, Operation, ReportKernel, ReportPass,
    ReportReadback, SetupError, require, storage, storage_limit,
};
use crate::workgroup::BoundaryLink;

/// Prepared query over validated topology. No geometry is required.
#[derive(Debug)]
#[must_use = "call encode to identify boundary loops"]
pub struct BoundaryPass {
    pass: ReportPass<BoundaryReport>,
    links: wgpu::Buffer,
}

impl BoundaryPass {
    /// Record the query using the current topology and live counts.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.pass.encode(encoder);
    }

    /// One [BoundaryLink] per live vertex starting at its mesh's
    /// vertex base. The loop IDs and successors are local to that mesh.
    pub fn links(&self) -> &wgpu::Buffer {
        &self.links
    }

    /// One [BoundaryReport] per mesh. An empty batch has no reports,
    /// even though the binding has a dummy slot. Changes to topology
    /// invalidate links.
    pub fn reports(&self) -> &wgpu::Buffer {
        self.pass.reports()
    }

    /// Prepare an optional copy of the reports.
    pub fn prepare_readback(&self) -> Result<ReportReadback<BoundaryReport>, SetupError> {
        self.pass.prepare_readback()
    }
}

impl GpuBatch {
    /// Label boundary loops and record the next vertex in triangle winding
    /// order. A loop starts at its lowest vertex ID. Uses two 8-byte rows
    /// per vertex of capacity, one for output and one for temporary storage.
    /// Reuse after edits to the same allocation. Discard after relocation.
    pub fn boundary_loops(&self) -> Result<BoundaryPass, SetupError> {
        let defaults = &self.scratch.defaults;
        let device = &defaults.device;
        let limit = storage_limit(&device.limits());
        let size = u64::from(self.layout.sizes().rows.vertices.max(1)) * BoundaryLink::BYTES as u64;
        require("boundary links", size, limit)?;
        require(
            "report bytes",
            self.layout.meshes().len().max(1) as u64 * BoundaryReport::BYTES as u64,
            limit,
        )?;
        let kernel = defaults
            .boundaries
            .get_or_init(|| ReportKernel::new(device, Operation::Boundaries, DEFAULT_LANES))
            .as_ref()
            .map_err(Clone::clone)?;
        let links = storage(device, "boundary links", size);
        let pass = kernel.bind_reports(
            self.layout(),
            [
                self.topology(),
                Input::bound("boundary links", &links, size),
                Input {
                    name: "boundary scratch",
                    buffer: None,
                    bytes: size,
                },
            ],
            None,
        )?;
        Ok(BoundaryPass { pass, links })
    }
}
