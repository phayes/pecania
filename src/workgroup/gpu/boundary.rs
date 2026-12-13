//! Oriented links on every boundary of each mesh.
use super::{BoundaryReport, GpuBatch, Operation, ReportPass, ReportReadback, SetupError};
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
        let (pass, links) = self.vertex_query(
            Operation::Boundaries,
            &self.scratch.defaults.boundaries,
            "boundary links",
            BoundaryLink::BYTES,
        )?;
        Ok(BoundaryPass { pass, links })
    }
}
