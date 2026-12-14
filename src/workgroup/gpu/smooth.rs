//! Prepared position and normal passes. Field reports follow their data
//! across writes, including writes by a different prepared pass.
use super::{
    AnalysisPass, DEFAULT_LANES, GpuBatch, Input, Operation, ReportKernel, ReportPass,
    ReportReadback, SetupError, VertexReport, binding, bytes, groups, require, storage,
    storage_limit,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use wgpu::util::DeviceExt;

/// One position buffer and its live version records. Attach each buffer
/// exactly once using [GpuBatch::positions]. Reuse that handle for every
/// read and write. Multiple independent wrappers or unmarked external
/// writes can make stale normals appear current.
#[derive(Debug)]
pub struct Positions {
    mesh: wgpu::Buffer,
    pub(super) values: Arc<wgpu::Buffer>,
    publish: ReportPass<VertexReport>,
}

impl Positions {
    /// Record a trusted publication of all meshes after an upload, an
    /// external overwrite or a topology change. All live rows must be
    /// valid. Never use this to promote a failed smoothing result.
    /// [GpuBatch::smooth] already publishes its own result.
    pub fn mark_written(&self, encoder: &mut wgpu::CommandEncoder) {
        self.publish.encode(encoder);
    }

    /// Original vec4f storage. Only use rows covered by a ready report.
    pub fn values(&self) -> &wgpu::Buffer {
        &self.values
    }

    /// Latest report per mesh. All writers to this field share these slots.
    pub fn reports(&self) -> &wgpu::Buffer {
        self.publish.reports()
    }

    /// Prepare an optional copy of the current field reports.
    pub fn prepare_readback(&self) -> Result<ReportReadback<VertexReport>, SetupError> {
        self.publish.prepare_readback()
    }

    pub(super) fn check(&self, batch: &GpuBatch) -> Result<(), SetupError> {
        if self.mesh != *batch.mesh() {
            return Err(SetupError::WrongBatch);
        }
        Ok(())
    }
}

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

/// A prepared position update. Reports belong to the destination
/// field. A range publication preserves reports outside its range.
#[derive(Debug)]
#[must_use = "call encode to publish positions"]
pub struct PositionPass {
    pass: ReportPass<VertexReport>,
    // Keep attachments live as long as a prepared pass could access them.
    _source: Option<Arc<wgpu::Buffer>>,
    destination: Arc<wgpu::Buffer>,
}

impl PositionPass {
    /// Record the update on the caller's encoder.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.pass.encode(encoder);
    }

    /// Position rows paired with [Self::reports].
    pub fn values(&self) -> &wgpu::Buffer {
        &self.destination
    }

    /// Latest reports for the whole destination field.
    pub fn reports(&self) -> &wgpu::Buffer {
        self.pass.reports()
    }

    /// Prepare an optional copy of all the destination reports.
    pub fn prepare_readback(&self) -> Result<ReportReadback<VertexReport>, SetupError> {
        self.pass.prepare_readback()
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

pub(super) fn params(device: &wgpu::Device, words: &[u32]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("vertex parameters"),
        contents: bytemuck::cast_slice(words),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

impl GpuBatch {
    pub(super) fn vertex_bytes(&self) -> u64 {
        bytes(self.layout.sizes().rows.vertices) * 4
    }

    pub(super) fn topology(&self) -> Input<'_> {
        Input::bound("mesh", self.mesh(), bytes(self.layout.sizes().mesh_words))
    }

    /// Attach an application-owned STORAGE buffer of vec4f positions
    /// (at least one row, sized for vertex capacity). Use distinct buffers
    /// for all roles. Each handle starts unpublished. Call
    /// [Positions::mark_written] after providing external positions.
    ///
    /// Use finite coordinates with enough headroom for all sums,
    /// differences, cross products and squared lengths to stay finite.
    /// The fourth component is copied through each step.
    pub fn positions(&self, values: &wgpu::Buffer) -> Result<Positions, SetupError> {
        let defaults = &self.scratch.defaults;
        let device = &defaults.device;
        let limits = device.limits();
        if values == self.mesh() || values == self.claims() || values == self.edits() {
            return Err(SetupError::AliasedBuffers);
        }
        binding("positions", values, self.vertex_bytes(), &limits)?;
        let count = groups(self.layout(), &limits)?.max(1);
        require(
            "report bytes",
            u64::from(count) * VertexReport::BYTES as u64,
            storage_limit(&limits),
        )?;
        // Share this check across batches on one Runtime. Weak handles
        // let the caller release a field without retaining its GPU storage.
        let values = Arc::new(values.clone());
        {
            let mut fields = defaults.fields.lock().unwrap();
            fields.retain(|f| f.strong_count() != 0);
            if fields
                .iter()
                .filter_map(std::sync::Weak::upgrade)
                .any(|other| other == values)
            {
                return Err(SetupError::AliasedBuffers);
            }
            fields.push(Arc::downgrade(&values));
        }

        // Counters advance on the GPU, once per successful write and mesh.
        // The host only issues a distinct identity when attaching a buffer.
        static NEXT_ID: AtomicU32 = AtomicU32::new(1 << 31);
        let id = NEXT_ID
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| SetupError::FieldIdsExhausted)?;
        let initial = vec![[0u32, 0, 0, id, 0, 0]; count as usize];
        let reports = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("position reports"),
            contents: bytemuck::cast_slice(&initial),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let publish = self.publication(&values, &reports, 0..self.layout.meshes().len() as u32)?;
        Ok(Positions {
            mesh: self.mesh().clone(),
            values,
            publish,
        })
    }

    fn publication(
        &self,
        values: &wgpu::Buffer,
        reports: &wgpu::Buffer,
        range: std::ops::Range<u32>,
    ) -> Result<ReportPass<VertexReport>, SetupError> {
        if range.start > range.end || range.end as usize > self.layout.meshes().len() {
            return Err(SetupError::InvalidMeshRange);
        }
        let defaults = &self.scratch.defaults;
        let kernel = defaults
            .publish
            .get_or_init(|| ReportKernel::new(&defaults.device, Operation::Publish, 1))
            .as_ref()
            .map_err(Clone::clone)?;
        let meshes = params(&defaults.device, &[range.start, range.end]);
        kernel.bind_reports(
            self.layout(),
            [
                self.topology(),
                Input::bound("positions", values, self.vertex_bytes()),
                Input::bound("mesh range", &meshes, 8),
            ],
            Some(reports),
        )
    }

    /// Prepare [Positions::mark_written] for a contiguous range of mesh
    /// indices. Use after replacing all live rows of just those meshes.
    /// Other meshes keep their status and generation, including failures.
    pub fn publish_positions(
        &self,
        field: &Positions,
        meshes: std::ops::Range<u32>,
    ) -> Result<PositionPass, SetupError> {
        field.check(self)?;
        let pass = self.publication(field.values(), field.reports(), meshes)?;
        Ok(PositionPass {
            pass,
            _source: None,
            destination: field.values.clone(),
        })
    }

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
        let (cache, op) = if frozen.is_some() {
            (&defaults.frozen, Operation::Frozen)
        } else {
            (&defaults.smooth, Operation::Smooth)
        };
        let kernel = cache
            .get_or_init(|| ReportKernel::new(&defaults.device, op, DEFAULT_LANES))
            .as_ref()
            .map_err(Clone::clone)?;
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
        let kernel = defaults
            .normals
            .get_or_init(|| ReportKernel::new(&defaults.device, Operation::Normals, DEFAULT_LANES))
            .as_ref()
            .map_err(Clone::clone)?;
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
