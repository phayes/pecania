//! Surface analysis and topology-bound motion constraints.
use super::{
    AnalysisReport, DEFAULT_LANES, GpuBatch, Input, Operation, Positions, ReportKernel, ReportPass,
    ReportReadback, SetupError, bytes, require, smooth::params, storage, storage_limit,
};
use crate::workgroup::FaceQuality;
use std::sync::Arc;

/// Classify boundaries, sharp edges and faces with undefined normals.
#[derive(Clone, Copy, Debug)]
pub struct Analysis<'a> {
    degrees: f32,
    limit: u32,
    locks: Option<&'a wgpu::Buffer>,
}

impl<'a> Analysis<'a> {
    /// Pin both endpoints if incident oriented face normals differ by more
    /// than this angle in degrees. Compare in f32 cosine space. A threshold
    /// of 180 disables crease detection.
    pub fn crease_angle_degrees(degrees: f32) -> Self {
        Self {
            degrees,
            limit: u32::MAX,
            locks: None,
        }
    }

    /// Merge nonzero u32 locks into the classification at execution.
    /// Re-run the analysis to pick up subsequent changes.
    pub fn lock(mut self, locks: &'a wgpu::Buffer) -> Self {
        self.locks = Some(locks);
        self
    }

    /// Bound each vertex walk in edges. Incomplete walks fail the mesh.
    pub fn with_walk_limit(mut self, limit: u32) -> Self {
        self.limit = limit;
        self
    }
}

/// Reusable measurements for one position field. Face rows and marks
/// share a single report per mesh. Only successful rows are consumable.
#[derive(Debug)]
#[must_use = "call encode to measure the current surface"]
pub struct AnalysisPass {
    pub(super) mesh: wgpu::Buffer,
    _source: Arc<wgpu::Buffer>,
    faces: wgpu::Buffer,
    marks: wgpu::Buffer,
    pass: ReportPass<AnalysisReport>,
}

impl AnalysisPass {
    /// Refresh the measurements and frozen motion constraints. Publish
    /// positions first. A failed rerun invalidates the previous locks
    /// on that mesh until a subsequent analysis succeeds.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.pass.encode(encoder);
    }

    /// One [FaceQuality] per live face, starting at the mesh's face base.
    /// Recompute after any geometry or topology change.
    pub fn faces(&self) -> &wgpu::Buffer {
        &self.faces
    }

    /// One [crate::workgroup::VertexFeatures] per live vertex.
    /// Use [super::Smoothing::freeze_features] to check the reports
    /// automatically before applying these as locks.
    pub fn marks(&self) -> &wgpu::Buffer {
        &self.marks
    }

    /// Latest status and source stamp for each mesh.
    pub fn reports(&self) -> &wgpu::Buffer {
        self.pass.reports()
    }

    /// Prepare an optional copy of all the mesh reports.
    pub fn prepare_readback(&self) -> Result<ReportReadback<AnalysisReport>, SetupError> {
        self.pass.prepare_readback()
    }
}

impl GpuBatch {
    /// Analyze a validated surface. Supply finite coordinates within
    /// Nibe's triangle quality bounds. Each nonzero coordinate difference
    /// on an edge must have magnitude between 2^-31 and 2^30.
    ///
    /// Every mesh gets one group. A vertex touching a boundary, crease
    /// or face whose computed normal is zero gets a motion lock. Caller
    /// locks are included, even on isolated vertices. All other vertices
    /// are free. Sets no topology protections.
    pub fn analyze(
        &self,
        source: &Positions,
        options: Analysis<'_>,
    ) -> Result<AnalysisPass, SetupError> {
        source.check(self)?;
        if !(0.0..=180.0).contains(&options.degrees) {
            return Err(SetupError::InvalidAngle);
        }
        // sin(90 - angle) gives exactly zero at a right angle.
        let cosine = (90.0 - f64::from(options.degrees)).to_radians().sin() as f32;
        let defaults = &self.scratch.defaults;
        let device = &defaults.device;
        let rows = self.layout.sizes().rows;
        let face_bytes = u64::from(rows.faces.max(1)) * FaceQuality::BYTES as u64;
        let mark_bytes = bytes(rows.vertices);
        let limits = device.limits();
        let limit = storage_limit(&limits);
        require("face measurements", face_bytes, limit)?;
        require("feature marks", mark_bytes, limit)?;
        require(
            "report bytes",
            self.layout.meshes().len().max(1) as u64 * AnalysisReport::BYTES as u64,
            limit,
        )?;
        // Fail before allocating potentially large face and vertex outputs.
        if let Some(locks) = options.locks {
            if [self.mesh(), source.values(), source.reports()].contains(&locks) {
                return Err(SetupError::AliasedBuffers);
            }
            super::binding("motion locks", locks, mark_bytes, &limits)?;
        }
        let kernel = defaults
            .analyze
            .get_or_init(|| ReportKernel::new(device, Operation::Analyze, DEFAULT_LANES))
            .as_ref()
            .map_err(Clone::clone)?;
        let params = params(device, &[cosine.to_bits(), options.limit]);
        let faces = storage(device, "face measurements", face_bytes);
        let marks = storage(device, "feature marks", mark_bytes);
        let pass = kernel.bind_reports(
            self.layout(),
            [
                self.topology(),
                Input::bound("positions", source.values(), self.vertex_bytes()),
                Input::bound("source reports", source.reports(), source.reports().size()),
                Input {
                    name: "motion locks",
                    buffer: options.locks,
                    bytes: mark_bytes,
                },
                Input::bound("analysis parameters", &params, 8),
                Input::bound("face measurements", &faces, face_bytes),
                Input::bound("feature marks", &marks, mark_bytes),
            ],
            None,
        )?;
        Ok(AnalysisPass {
            mesh: self.mesh().clone(),
            _source: source.values.clone(),
            faces,
            marks,
            pass,
        })
    }
}
