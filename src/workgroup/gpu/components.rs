//! GPU labeling of connected vertex components.
use super::{ComponentReport, GpuBatch, Operation, ReportPass, ReportReadback, SetupError};

/// Prepared component query on validated topology.
#[derive(Debug)]
#[must_use = "call encode to label the connected components"]
pub struct ComponentPass {
    pass: ReportPass<ComponentReport>,
    labels: wgpu::Buffer,
}

impl ComponentPass {
    /// Record the query using the current topology and live counts.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.pass.encode(encoder);
    }

    /// One u32 per live vertex starting at its mesh's vertex base.
    /// Each label is the smallest local vertex ID in that component.
    /// Use only rows with a current, successful report.
    pub fn labels(&self) -> &wgpu::Buffer {
        &self.labels
    }

    /// One [ComponentReport] per mesh. Ignore the dummy slot for
    /// an empty batch. Topology edits invalidate labels.
    pub fn reports(&self) -> &wgpu::Buffer {
        self.pass.reports()
    }

    /// Prepare an optional copy of the reports.
    pub fn prepare_readback(&self) -> Result<ReportReadback<ComponentReport>, SetupError> {
        self.pass.prepare_readback()
    }
}

impl GpuBatch {
    /// Label vertices connected by paths of edges. Each isolated vertex
    /// forms its own component. Uses two 4-byte words per vertex slot,
    /// one for output and one for temporary storage. Rerun after edits
    /// within the same allocation. Prepare a new pass after relocation.
    pub fn connected_components(&self) -> Result<ComponentPass, SetupError> {
        let (pass, labels) = self.vertex_query(
            Operation::Components,
            &self.scratch.defaults.components,
            "component labels",
            size_of::<u32>(),
        )?;
        Ok(ComponentPass { pass, labels })
    }
}
