//! GPU labeling of connected vertices and barrier-delimited face regions.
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

use super::{DEFAULT_LANES, Input, ReportKernel, require, storage, storage_limit};
use crate::workgroup::RegionReport;

/// Face labels across unmarked interior edges.
#[derive(Debug)]
#[must_use = "call encode after writing barriers"]
pub struct RegionPass {
    pass: ReportPass<RegionReport>,
    labels: wgpu::Buffer,
}

impl RegionPass {
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.pass.encode(encoder);
    }
    /// One u32 per live face at face_base, the lowest local face ID
    /// reachable without crossing a barrier.
    pub fn labels(&self) -> &wgpu::Buffer {
        &self.labels
    }
    pub fn reports(&self) -> &wgpu::Buffer {
        self.pass.reports()
    }
    pub fn prepare_readback(&self) -> Result<ReportReadback<RegionReport>, SetupError> {
        self.pass.prepare_readback()
    }
}

impl GpuBatch {
    /// Label each connected patch of faces on validated topology.
    /// Supply one u32 per edge slot. Nonzero marks block traversal.
    /// Re-encode after editing topology or barriers. Prepare a new
    /// pass after replacing either allocation.
    pub fn face_regions(&self, barriers: &wgpu::Buffer) -> Result<RegionPass, SetupError> {
        let defaults = &self.scratch.defaults;
        let device = &defaults.device;
        let limit = storage_limit(&device.limits());
        let rows = self.layout.sizes().rows;
        let bytes = u64::from(rows.faces.max(1)) * 4;
        require("face labels", bytes, limit)?;
        require(
            "region reports",
            self.layout.meshes().len().max(1) as u64 * RegionReport::BYTES as u64,
            limit,
        )?;
        let kernel = defaults
            .regions
            .get_or_init(|| ReportKernel::new(device, Operation::Regions, DEFAULT_LANES))
            .as_ref()
            .map_err(Clone::clone)?;
        let labels = storage(device, "face labels", bytes);
        let pass = kernel.bind_reports(
            self.layout(),
            [
                self.topology(),
                Input::bound("edge barriers", barriers, u64::from(rows.edges.max(1)) * 4),
                Input::bound("face labels", &labels, bytes),
                Input {
                    name: "face label scratch",
                    buffer: None,
                    bytes,
                },
            ],
            None,
        )?;
        Ok(RegionPass { pass, labels })
    }
}
