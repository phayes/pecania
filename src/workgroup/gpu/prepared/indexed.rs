//! Convert indexed triangle buffers into a prepared snapshot.
use super::{
    BatchLayout, Imported, IndexedMesh, Input, Preparation, PreparedGeometry, ReportPass,
    SetupError, Stage, input, params,
};
use crate::workgroup::{
    BooleanReport, Checks, Counts, MeshCheckReport, VertexReport,
    gpu::{BatchScratch, BuildPass, GpuBatch, Positions},
};

/// Build adjacency, capture the indexed mesh and prepare its spatial
/// index. Keep all source buffers immutable until execution completes.
#[derive(Debug)]
#[must_use = "record after the last writer of the indexed buffers"]
pub struct IndexedPreparation<'a, S> {
    pub(super) source: &'a IndexedMesh<S>,
    pub(super) start: IndexedStart,
    pub(super) batch: GpuBatch,
    pub(super) positions: Positions,
    pub(super) geometry: PreparedGeometry,
}

#[derive(Debug)]
pub(super) struct IndexedStart {
    prefix: wgpu::Buffer,
    pub(super) build: BuildPass,
    checks: Option<ReportPass<MeshCheckReport>>,
    publish: ReportPass<VertexReport>,
    pub(super) peers: Option<ReportPass<crate::workgroup::PreparedReport>>,
}

impl IndexedStart {
    pub(super) fn encode(&self, e: &mut wgpu::CommandEncoder, batch: &GpuBatch) {
        e.copy_buffer_to_buffer(&self.prefix, 0, batch.mesh(), 0, self.prefix.size());
        self.build.encode(e);
        if let Some(pass) = &self.checks {
            pass.encode(e);
        }
        self.publish.encode(e);
    }
}

impl IndexedMesh<Imported> {
    /// Build adjacency and a spatial index over resident indexed arrays.
    /// See [PreparedGeometry] for the unchecked Boolean preconditions.
    pub fn prepare_geometry(&self) -> Result<IndexedPreparation<'_, Imported>, SetupError> {
        self.prepare_geometry_with_checks(Checks::empty())
    }

    /// Require individual diagnostic checks as a condition of capture.
    pub fn prepare_geometry_with_checks(
        &self,
        checks: Checks,
    ) -> Result<IndexedPreparation<'_, Imported>, SetupError> {
        self.capture_indexed(self.source.vertices, None, checks)
    }
}

impl<S> IndexedMesh<S> {
    pub(super) fn capture_indexed(
        &self,
        vertices: u32,
        prior: Option<&wgpu::Buffer>,
        required: Checks,
    ) -> Result<IndexedPreparation<'_, S>, SetupError> {
        let defaults = &self.defaults;
        let device = &defaults.device;
        let cap = self.cap;
        let count = self.count;
        let limits = device.limits();
        let sizes = Counts {
            faces: cap,
            vertices,
            edges: 3 * cap,
        };
        let layout =
            BatchLayout::empty(&vec![sizes; count as usize]).map_err(SetupError::Layout)?;
        let (claims, edits) = BatchScratch::requirements(&[&layout], &limits)?;
        let (batch, prefix) =
            BatchScratch::allocate(defaults.clone(), claims, edits).with_prefix(layout);
        let build = defaults
            .builder()?
            .for_batch(&batch, &self.sizes, &self.triangles)?;
        let positions = batch.positions(&self.points)?;
        let checks = (required != Checks::empty())
            .then(|| self.diagnose(required, vertices, prior))
            .transpose()?;
        let settings = params(
            device,
            &[
                u32::from(prior.is_some()),
                cap,
                required.bits(),
                self.generation,
            ],
        );
        let n = u64::from(count.max(1));
        let publish = Stage::PublishIndexed.kernel(defaults)?.bind_reports(
            batch.layout(),
            [
                input("indexed mesh", batch.mesh()),
                input("build", build.reports()),
                input("points", &self.points),
                Input {
                    name: "construction",
                    buffer: prior,
                    bytes: BooleanReport::BYTES as u64 * if prior.is_some() { n } else { 1 },
                },
                Input {
                    name: "required checks",
                    buffer: checks.as_ref().map(ReportPass::reports),
                    bytes: MeshCheckReport::BYTES as u64 * if checks.is_some() { n } else { 1 },
                },
                input("source options", &settings),
            ],
            Some(positions.reports()),
        )?;
        let geometry = batch.prepare_geometry(&positions, Preparation::new(cap))?;
        Ok(IndexedPreparation {
            source: self,
            start: IndexedStart {
                prefix,
                build,
                checks,
                publish,
                peers: None,
            },
            batch,
            positions,
            geometry,
        })
    }
}

impl<S> IndexedPreparation<'_, S> {
    /// Builder diagnostics. Clone the buffer handle before consuming the plan.
    pub fn build_reports(&self) -> &wgpu::Buffer {
        self.start.build.reports()
    }
    /// Optional reports of the individual checks requested on indexed data.
    pub fn checks(&self) -> Option<&ReportPass<MeshCheckReport>> {
        self.start.checks.as_ref()
    }
    /// Build once. To require a certificate, call [PreparedGeometry::validate_solid]
    /// on the returned snapshot and record that separate validation pass.
    pub fn encode(mut self, e: &mut wgpu::CommandEncoder) -> PreparedGeometry {
        self.start.encode(e, &self.batch);
        if let Some(guard) = self.start.peers.take() {
            self.geometry.pair_slots(guard);
        }
        self.geometry.encode_capture(e);
        self.geometry
    }
}
