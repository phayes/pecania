//! Position storage and publication. Field reports follow their data
//! across writes, including writes by a different prepared pass.
use super::{
    GpuBatch, Input, Kernel, ReportPass, ReportReadback, SetupError, VertexReport, binding, groups,
    params, require, storage_limit,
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

/// A prepared position update. Reports belong to the destination
/// field. A range publication preserves reports outside its range.
#[derive(Debug)]
#[must_use = "call encode to publish positions"]
pub struct PositionPass {
    pub(super) pass: ReportPass<VertexReport>,
    // Keep attachments live as long as a prepared pass could access them.
    pub(super) _source: Option<Arc<wgpu::Buffer>>,
    pub(super) destination: Arc<wgpu::Buffer>,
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

impl GpuBatch {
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
        let kernel = defaults.pipeline(Kernel::Publish, 1)?;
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
}
