//! Prepared cotangent and vertex curvature measurements.
use super::{
    CurvatureReport, DEFAULT_LANES, GpuBatch, Input, Operation, Positions, ReportKernel,
    ReportPass, ReportReadback, SetupError, bytes, require, smooth::params, storage, storage_limit,
};
use crate::workgroup::{CotangentWeight, VertexCurvature};
use std::sync::Arc;

/// Reusable measurement on one position field. Rerun after source
/// changes. Only consume live rows with a matching successful report.
#[derive(Debug)]
#[must_use = "call encode to measure edge weights and vertex curvature"]
pub struct CurvaturePass {
    _source: Arc<wgpu::Buffer>,
    weights: wgpu::Buffer,
    vertices: wgpu::Buffer,
    pass: ReportPass<CurvatureReport>,
}

impl CurvaturePass {
    /// Record one dispatch. Publish source positions first.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.pass.encode(encoder);
    }

    /// One signed [CotangentWeight] per edge, indexed from the mesh's edge base.
    pub fn weights(&self) -> &wgpu::Buffer {
        &self.weights
    }

    /// One [VertexCurvature] per vertex, indexed from the mesh's vertex base.
    pub fn vertices(&self) -> &wgpu::Buffer {
        &self.vertices
    }

    /// Latest result and position stamp for each mesh.
    pub fn reports(&self) -> &wgpu::Buffer {
        self.pass.reports()
    }

    /// Prepare an optional CPU copy of the per-mesh reports.
    pub fn prepare_readback(&self) -> Result<ReportReadback<CurvatureReport>, SetupError> {
        self.pass.prepare_readback()
    }
}

impl GpuBatch {
    /// Measure signed cotangent weights and estimate curvature at interior
    /// vertices. Boundary vertices report integrated turn. Uses one group
    /// per validated mesh and the first three components of each position.
    ///
    /// Supply finite coordinates with finite edge differences. A triangle
    /// is unusable if its largest absolute edge component is outside
    /// [2⁻³⁰, 2³⁰] or its shortest altitude is at most 1/4096 of its longest
    /// edge. This marks its incident weights and vertices undefined.
    /// Other rows remain usable. Read [CurvatureReport] before consuming.
    pub fn curvature(&self, source: &Positions) -> Result<CurvaturePass, SetupError> {
        self.curvature_with_limit(source, u32::MAX)
    }

    /// Like [Self::curvature] with a maximum number of edges per fan.
    /// An incomplete walk invalidates all measurements for that mesh.
    pub fn curvature_with_limit(
        &self,
        source: &Positions,
        limit: u32,
    ) -> Result<CurvaturePass, SetupError> {
        source.check(self)?;
        let defaults = &self.scratch.defaults;
        let device = &defaults.device;
        let rows = self.layout.sizes().rows;
        let face_bytes = bytes(rows.faces) * 4;
        let edge_bytes = u64::from(rows.edges.max(1)) * CotangentWeight::BYTES as u64;
        let vertex_bytes = u64::from(rows.vertices.max(1)) * VertexCurvature::BYTES as u64;
        let max = storage_limit(&device.limits());
        require("corner cotangents", face_bytes, max)?;
        require("cotangent weights", edge_bytes, max)?;
        require("vertex curvature", vertex_bytes, max)?;
        require(
            "report bytes",
            self.layout.meshes().len().max(1) as u64 * CurvatureReport::BYTES as u64,
            max,
        )?;
        let kernel = defaults
            .curvature
            .get_or_init(|| ReportKernel::new(device, Operation::Curvature, DEFAULT_LANES))
            .as_ref()
            .map_err(Clone::clone)?;
        let params = params(device, &[limit]);
        let weights = storage(device, "cotangent weights", edge_bytes);
        let vertices = storage(device, "vertex curvature", vertex_bytes);
        let pass = kernel.bind_reports(
            self.layout(),
            [
                self.topology(),
                Input::bound("positions", source.values(), self.vertex_bytes()),
                Input::bound("source reports", source.reports(), source.reports().size()),
                Input::bound("limit", &params, 4),
                Input {
                    name: "corner cotangents",
                    buffer: None,
                    bytes: face_bytes,
                },
                Input::bound("cotangent weights", &weights, edge_bytes),
                Input::bound("vertex curvature", &vertices, vertex_bytes),
            ],
            None,
        )?;
        Ok(CurvaturePass {
            _source: source.values.clone(),
            weights,
            vertices,
            pass,
        })
    }
}
