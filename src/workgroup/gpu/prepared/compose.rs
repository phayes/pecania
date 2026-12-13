//! Evaluate only the combined field, keeping source meshes as triangles.
use super::{
    PreparedSolid, ReportPass, ReportReadback, SetupError, Stage, input, params, require, storage,
    storage_limit,
};
use crate::workgroup::{
    BlendJob, BlendReport, Extractor, FieldJob, SampleGrid,
    gpu::{FieldPass, Runtime, binding},
};

#[derive(Debug)]
#[must_use = "encode the field composition before extraction"]
pub struct BlendPass(ComposedFields);

/// Combined samples for further field operations or extraction.
#[derive(Debug)]
pub struct ComposedFields {
    runtime: Runtime,
    grids: Vec<SampleGrid>,
    samples: wgpu::Buffer,
    pass: ReportPass<BlendReport>,
}
impl Runtime {
    /// All sampled operands use offsets into `samples`. All solid operands
    /// index one batch of immutable captures on this device. Omit unused
    /// bindings. A requested but missing operand invalidates its own job.
    pub fn compose(
        &self,
        jobs: &[BlendJob],
        samples: Option<&wgpu::Buffer>,
        solids: Option<&PreparedSolid>,
    ) -> Result<BlendPass, SetupError> {
        let device = &self.0.device;
        let limits = device.limits();
        let n = jobs.len() as u64;
        let limit = storage_limit(&limits);
        require(
            "blend jobs",
            n,
            u64::from(limits.max_compute_workgroups_per_dimension),
        )?;
        require(
            "blend descriptors",
            n.max(1) * BlendJob::BYTES as u64,
            limit,
        )?;
        if let Some(b) = samples {
            binding("input samples", b, 4, &limits)?;
        }
        let stride = jobs
            .iter()
            .filter_map(|j| j.domain.samples())
            .max()
            .unwrap_or(1);
        let bytes = 4 * u64::from(stride) * n.max(1);
        require("combined samples", bytes, limit)?;
        let mut words = jobs
            .iter()
            .enumerate()
            .map(|(i, j)| j.words(i as u32, stride))
            .collect::<Vec<_>>();
        if words.is_empty() {
            words.push([0; 68]);
        }
        let grids = jobs
            .iter()
            .enumerate()
            .map(|(i, j)| j.output_grid(i as u32, stride))
            .collect();
        let rows = params(device, words.as_flattened());
        fn optional<'a>(
            name: &'static str,
            buffer: Option<&'a wgpu::Buffer>,
            bytes: u64,
        ) -> super::Input<'a> {
            super::Input {
                name,
                buffer,
                bytes,
            }
        }
        let surface = solids.map(PreparedSolid::surface);
        let combined = storage(device, "combined samples", bytes);
        let pass = Stage::Compose.kernel(&self.0)?.bind_rows(
            n as u32,
            n,
            [
                input("field operands", &rows),
                optional("caller samples", samples, 4),
                optional("descriptors", surface.map(|s| s.descriptors()), 64),
                optional("triangles", surface.map(|s| s.triangles()), 64),
                optional("nodes", surface.map(|s| s.nodes()), 64),
                optional("solid checks", solids.map(PreparedSolid::reports), 32),
                input("combined samples", &combined),
            ],
            None,
            None,
        )?;
        Ok(BlendPass(ComposedFields {
            runtime: self.clone(),
            grids,
            samples: combined,
            pass,
        }))
    }
}
impl BlendPass {
    pub fn encode(self, e: &mut wgpu::CommandEncoder) -> ComposedFields {
        self.0.pass.encode(e);
        self.0
    }
}
impl ComposedFields {
    pub fn grids(&self) -> &[SampleGrid] {
        &self.grids
    }
    /// Only slots with a Ready report have usable values.
    pub fn samples(&self) -> &wgpu::Buffer {
        &self.samples
    }
    pub fn reports(&self) -> &wgpu::Buffer {
        self.pass.reports()
    }
    pub fn prepare_readback(&self) -> Result<ReportReadback<BlendReport>, SetupError> {
        self.pass.prepare_readback()
    }
    /// Failed slots propagate through an invalid sample. Always consume
    /// both reports to distinguish input errors from extraction refusals.
    pub fn extract(&self, method: Extractor, capacity: u32) -> Result<FieldPass, SetupError> {
        let jobs = self
            .grids
            .iter()
            .copied()
            .map(|g| FieldJob::new(g, method))
            .collect::<Vec<_>>();
        self.runtime.extract(self.samples(), &jobs, capacity)
    }
}
