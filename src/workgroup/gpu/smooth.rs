//! Jacobi smoothing and vertex normals.
use super::{
    AnalysisPass, DEFAULT_LANES, GpuBatch, Input, Kernel, PositionPass, Positions, ReportPass,
    ReportReadback, SetupError, VertexReport, binding, bytes, params, storage,
};
use std::sync::Arc;
/// One simultaneous step. Boundaries, isolated vertices and explicit
/// locks stay fixed. This rule does not prevent triangle inversions.
#[derive(Clone, Copy, Debug)]
pub struct Smoothing<'a> {
    kind: Rule,
    factor: f32,
    locks: Option<MotionLocks<'a>>,
    pub(super) limit: u32,
}

// Discriminants match smooth::Rule in the WESL API.
#[derive(Clone, Copy, Debug)]
#[repr(u32)]
enum Rule {
    Laplacian = 1,
    Tangential = 2,
}

#[derive(Clone, Copy, Debug)]
enum MotionLocks<'a> {
    Raw(&'a wgpu::Buffer),
    Frozen(&'a AnalysisPass),
}

impl<'a> Smoothing<'a> {
    pub(super) fn words(self) -> [u32; 2] {
        [self.kind as u32, self.factor.to_bits()]
    }

    pub(super) fn check(
        self,
        batch: &GpuBatch,
        source: &Positions,
        destination: &Positions,
    ) -> Result<(Option<&'a wgpu::Buffer>, Option<&'a wgpu::Buffer>), SetupError> {
        source.check(batch)?;
        destination.check(batch)?;
        if source.values() == destination.values() {
            return Err(SetupError::AliasedBuffers);
        }
        if !(0.0..=1.0).contains(&self.factor) {
            return Err(SetupError::InvalidFactor);
        }
        match self.locks {
            Some(MotionLocks::Frozen(features)) => {
                if features.mesh != *batch.mesh() {
                    return Err(SetupError::WrongBatch);
                }
                Ok((Some(features.marks()), Some(features.reports())))
            }
            Some(MotionLocks::Raw(flags)) => {
                if [
                    batch.mesh(),
                    source.values(),
                    source.reports(),
                    destination.values(),
                    destination.reports(),
                ]
                .contains(&flags)
                {
                    return Err(SetupError::AliasedBuffers);
                }
                binding(
                    "motion locks",
                    flags,
                    bytes(batch.layout.sizes().rows.vertices),
                    &batch.scratch.defaults.device.limits(),
                )?;
                Ok((Some(flags), None))
            }
            None => Ok((None, None)),
        }
    }

    /// Move a fraction in [0, 1] of the way to the unweighted neighbor mean.
    pub fn laplacian(factor: f32) -> Self {
        Self {
            kind: Rule::Laplacian,
            factor,
            locks: None,
            limit: u32::MAX,
        }
    }

    /// Project the displacement toward the neighbor mean into the current
    /// tangent plane, then apply a factor in [0, 1]. Recompute the oriented
    /// area sum during each walk. A free vertex with no usable normal
    /// fails the mesh when evaluated. Pin such vertices to skip them.
    /// On curved surfaces this can still move points off the surface.
    pub fn tangential(factor: f32) -> Self {
        Self {
            kind: Rule::Tangential,
            ..Self::laplacian(factor)
        }
    }

    /// Keep vertices with nonzero flags in place. One u32 per vertex slot.
    /// These movement locks are separate from protection against topology edits.
    pub fn lock(mut self, locks: &'a wgpu::Buffer) -> Self {
        self.locks = Some(MotionLocks::Raw(locks));
        self
    }

    /// Pin all classified features, including caller locks supplied to
    /// the analysis. Replaces any previous lock choice. The mask stays
    /// fixed across steps until the analysis runs again. A topology
    /// change or failed analysis makes this step refuse the affected mesh.
    pub fn freeze_features(mut self, analysis: &'a AnalysisPass) -> Self {
        self.locks = Some(MotionLocks::Frozen(analysis));
        self
    }

    /// Reject a mesh if any required walk exceeds this many edges.
    /// The default allows up to the live edge count.
    pub fn with_walk_limit(mut self, limit: u32) -> Self {
        self.limit = limit;
        self
    }
}

/// Area-weighted normals and the stamp of the positions they describe.
#[derive(Debug)]
#[must_use = "call encode to refresh normals"]
pub struct NormalsPass {
    _source: Arc<wgpu::Buffer>,
    pass: ReportPass<VertexReport>,
    values: wgpu::Buffer,
}

impl NormalsPass {
    /// Recompute all live normals, including normals at fixed vertices.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.pass.encode(encoder);
    }

    /// Vertex-indexed vec4f rows with unit or zero xyz and zero w.
    /// Ignore spare rows, failed meshes and stale results.
    pub fn values(&self) -> &wgpu::Buffer {
        &self.values
    }

    /// Compare each slot with the current [Positions::reports] using
    /// [VertexReport::normals_match] or the WESL function of the same name.
    pub fn reports(&self) -> &wgpu::Buffer {
        self.pass.reports()
    }

    /// Prepare an optional copy of the latest normal reports.
    pub fn prepare_readback(&self) -> Result<ReportReadback<VertexReport>, SetupError> {
        self.pass.prepare_readback()
    }
}

impl GpuBatch {
    /// Prepare one step from an immutable snapshot into a separate field.
    /// Both fields must belong to this batch. A failed mesh cannot feed a
    /// later step or normal query. The caller owns submission and may reuse
    /// both directions without intermediate readback.
    ///
    /// ```no_run
    /// use pecania::{wgpu, workgroup::gpu::{GpuBatch, SetupError, Smoothing}};
    /// fn record(batch: &GpuBatch, a: &wgpu::Buffer, b: &wgpu::Buffer,
    ///           locks: &wgpu::Buffer, encoder: &mut wgpu::CommandEncoder)
    ///           -> Result<(), SetupError> {
    ///     let a = batch.positions(a)?;
    ///     let b = batch.positions(b)?;
    ///     let rule = Smoothing::laplacian(0.5).lock(locks);
    ///     let first = batch.smooth(&a, &b, rule)?;
    ///     let second = batch.smooth(&b, &a, rule)?;
    ///     let normals = batch.vertex_normals(&a)?;
    ///     a.mark_written(encoder);
    ///     first.encode(encoder);
    ///     second.encode(encoder);
    ///     normals.encode(encoder);
    ///     Ok(())
    /// }
    /// ```
    pub fn smooth(
        &self,
        source: &Positions,
        destination: &Positions,
        rule: Smoothing<'_>,
    ) -> Result<PositionPass, SetupError> {
        let (locks, frozen) = rule.check(self, source, destination)?;
        let defaults = &self.scratch.defaults;
        let op = if frozen.is_some() {
            Kernel::Frozen
        } else {
            Kernel::Smooth
        };
        let kernel = defaults.pipeline(op, DEFAULT_LANES)?;
        let [kind, factor] = rule.words();
        let params = params(&defaults.device, &[kind, factor, rule.limit]);
        let inputs = [
            self.topology(),
            Input::bound("positions", source.values(), self.vertex_bytes()),
            Input::bound("source reports", source.reports(), source.reports().size()),
            Input::bound("destination", destination.values(), self.vertex_bytes()),
            Input::bound("params", &params, 12),
            Input {
                name: "motion locks",
                buffer: locks,
                bytes: bytes(self.layout.sizes().rows.vertices),
            },
        ];
        let out = Some(destination.reports());
        let pass = if let Some(reports) = frozen {
            let [mesh, src, stamp, dst, params, marks] = inputs;
            kernel.bind_reports(
                self.layout(),
                [
                    mesh,
                    src,
                    stamp,
                    dst,
                    params,
                    marks,
                    Input::bound("analysis reports", reports, reports.size()),
                ],
                out,
            )?
        } else {
            kernel.bind_reports(self.layout(), inputs, out)?
        };
        Ok(PositionPass {
            pass,
            _source: Some(source.values.clone()),
            destination: destination.values.clone(),
        })
    }

    /// Prepare an area-weighted vertex normal query. Degenerate,
    /// cancelling and isolated fans produce zero. The topology and
    /// the source positions are unchanged.
    pub fn vertex_normals(&self, source: &Positions) -> Result<NormalsPass, SetupError> {
        self.vertex_normals_with_limit(source, u32::MAX)
    }

    /// Like [Self::vertex_normals] with a maximum walk length in edges.
    pub fn vertex_normals_with_limit(
        &self,
        source: &Positions,
        limit: u32,
    ) -> Result<NormalsPass, SetupError> {
        source.check(self)?;
        let defaults = &self.scratch.defaults;
        let kernel = defaults.pipeline(Kernel::Normals, DEFAULT_LANES)?;
        let params = params(&defaults.device, &[limit]);
        let values = storage(&defaults.device, "vertex normals", self.vertex_bytes());
        let pass = kernel.bind_reports(
            self.layout(),
            [
                self.topology(),
                Input::bound("positions", source.values(), self.vertex_bytes()),
                Input::bound("source reports", source.reports(), source.reports().size()),
                Input::bound("normals", &values, self.vertex_bytes()),
                Input::bound("limit", &params, 4),
            ],
            None,
        )?;
        Ok(NormalsPass {
            pass,
            values,
            _source: source.values.clone(),
        })
    }
}
