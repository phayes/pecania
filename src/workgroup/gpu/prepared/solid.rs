use super::{GpuBatch, Preparation, PreparedSurface, ReportPass, SetupError, Stage, input, params};
use crate::workgroup::{
    ContactReport, InspectionReport, SolidReport, ValidationRules,
    gpu::{Positions, ReportReadback},
};
use std::sync::{Arc, OnceLock};
use wgpu::util::DeviceExt;

#[derive(Debug)]
struct Capture {
    batch: GpuBatch,
    surface: PreparedSurface,
}

/// Reusable Boolean input. Capture never runs a solid check. Without
/// [Self::validate_solid], supply a closed, consistently wound manifold
/// with no self-intersection and correctly oriented shells and cavities.
/// Violating these assumptions can silently select the wrong region,
/// even with independent fragment verification.
#[derive(Debug)]
#[must_use = "encode the capture before recording queries"]
pub struct PreparedGeometry {
    capture: Arc<Capture>,
    evidence: Evidence,
}

#[derive(Debug)]
enum Evidence {
    Caller(OnceLock<wgpu::Buffer>),
    Required(wgpu::Buffer),
}

/// Topology, contact and nesting checks over a specific capture. Use
/// this handle for subsequent operations to require passing reports.
#[derive(Debug)]
#[must_use = "encode the validation after capture"]
pub struct PreparedSolid {
    geometry: PreparedGeometry,
    inspection: ReportPass<InspectionReport>,
    contacts: ReportPass<ContactReport>,
    check: ReportPass<SolidReport>,
}

impl std::ops::Deref for PreparedSolid {
    type Target = PreparedGeometry;
    fn deref(&self) -> &Self::Target {
        &self.geometry
    }
}

impl GpuBatch {
    /// Prepare face IDs, features and a spatial index over current
    /// connectivity. Record [PreparedGeometry::encode_capture] after
    /// publishing positions. See [PreparedGeometry] for preconditions.
    pub fn prepare_geometry(
        &self,
        source: &Positions,
        plan: Preparation,
    ) -> Result<PreparedGeometry, SetupError> {
        let surface = self.prepare_surface(source, plan.with_features().with_index())?;
        // Retain the original topology binding for optional inspection.
        // No inspection scratch, contact or orientation passes yet.
        let batch = GpuBatch {
            layout: self.layout.clone(),
            mesh: self.mesh.clone(),
            scratch: self.scratch.clone(),
        };
        Ok(PreparedGeometry {
            capture: Arc::new(Capture { batch, surface }),
            evidence: Evidence::Caller(OnceLock::new()),
        })
    }
}

impl PreparedGeometry {
    /// Capture or replace this snapshot, invalidating every earlier
    /// validation report and pair over the same descriptor allocation.
    pub fn encode_capture(&self, encoder: &mut wgpu::CommandEncoder) {
        self.surface().encode(encoder);
    }
    pub fn surface(&self) -> &PreparedSurface {
        &self.capture.surface
    }

    /// Pair input binding for WESL. Contains either explicit caller
    /// assumptions or actual solid reports. An assumption is never a
    /// certificate and cannot authorize sign queries or contact reuse.
    pub fn pair_evidence(&self) -> &wgpu::Buffer {
        match &self.evidence {
            Evidence::Required(reports) => reports,
            Evidence::Caller(binding) => binding.get_or_init(|| {
                let surface = self.surface();
                // Matches pair::assume_solid. In particular, zeroed or
                // stale validation rows cannot turn into assumptions.
                let rows = vec![
                    [0x4153534du32, 0, 0, 0, 0, 0, u32::MAX, u32::MAX];
                    surface.begin.len().max(1) as usize
                ];
                surface
                    .defaults
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("caller assumes solid inputs"),
                        contents: bytemuck::cast_slice(&rows),
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    })
            }),
        }
    }

    /// Explicitly require a solid. Keep the original topology unchanged
    /// until validation has executed. Use the returned handle (including
    /// for packing) to block failed, omitted and incomplete checks. The
    /// original unchecked handle keeps its original preconditions.
    pub fn validate_solid(&self) -> Result<PreparedSolid, SetupError> {
        self.validate_solid_with_budget(8192, 262144)
    }

    /// Per-lane limits apply separately to self-contact and orientation.
    /// The validation width is 64, 128 or 256 lanes. No partial solid
    /// is published when either pass runs out of work.
    pub fn validate_solid_with_budget(
        &self,
        tests: u32,
        visits: u32,
    ) -> Result<PreparedSolid, SetupError> {
        let surface = self.surface();
        let batch = &self.capture.batch;
        let inspection = batch.inspect_topology_with_rules(ValidationRules::simplicial())?;
        let contacts = surface.self_contacts_with_budget(tests, visits)?;
        let budget = params(&surface.defaults.device, &[tests, visits]);
        let check = Stage::Solid
            .validation_kernel(&surface.defaults, surface.validation_lanes)?
            .bind_reports(
                batch.layout(),
                [
                    input("descriptors", surface.descriptors()),
                    input("triangles", surface.triangles()),
                    input("BVH nodes", surface.nodes()),
                    input("topology inspection", inspection.reports()),
                    input("self contacts", contacts.reports()),
                    input("orientation budget", &budget),
                ],
                None,
            )?;
        Ok(PreparedSolid {
            geometry: PreparedGeometry {
                capture: self.capture.clone(),
                evidence: Evidence::Required(check.reports().clone()),
            },
            inspection,
            contacts,
            check,
        })
    }
}

impl PreparedSolid {
    /// Check the current snapshot. This does not recapture it. Record
    /// after encode_capture and before the first checked consumer.
    pub fn encode_validation(&self, encoder: &mut wgpu::CommandEncoder) {
        self.inspection.encode(encoder);
        self.contacts.encode(encoder);
        self.check.encode(encoder);
    }
    /// Unsigned queries are still available on successful open snapshots.
    /// Calling `encode_capture` invalidates the previous certificate.
    pub fn surface(&self) -> &PreparedSurface {
        self.geometry.surface()
    }
    pub fn topology(&self) -> &wgpu::Buffer {
        self.inspection.reports()
    }
    pub fn contacts(&self) -> &wgpu::Buffer {
        self.contacts.reports()
    }
    pub fn reports(&self) -> &wgpu::Buffer {
        self.check.reports()
    }
    pub fn prepare_readback(&self) -> Result<ReportReadback<SolidReport>, SetupError> {
        self.check.prepare_readback()
    }

    /// One [DistanceJob](crate::workgroup::DistanceJob) per row.
    /// Up to 8,192 exact tests and 262,144 node visits for sign per point.
    pub fn signed_distance(
        &self,
        jobs: &wgpu::Buffer,
        count: u32,
    ) -> Result<ReportPass<crate::workgroup::DistanceHit>, SetupError> {
        self.signed_distance_with_budget(jobs, count, 8192, 262144)
    }

    /// Limit the sign walk across all axes per job. Magnitude uses the
    /// independent prepared nearest-point query.
    pub fn signed_distance_with_budget(
        &self,
        jobs: &wgpu::Buffer,
        count: u32,
        tests: u32,
        visits: u32,
    ) -> Result<ReportPass<crate::workgroup::DistanceHit>, SetupError> {
        let s = self.surface();
        let limits = params(&s.defaults.device, &[count, tests, visits]);
        Stage::Distance.kernel(&s.defaults)?.bind_rows(
            count,
            u64::from(count.div_ceil(super::DEFAULT_LANES)),
            [
                input("descriptors", s.descriptors()),
                input("triangles", s.triangles()),
                input("BVH nodes", s.nodes()),
                input("solid reports", self.reports()),
                super::Input::bound(
                    "distance jobs",
                    jobs,
                    u64::from(count.max(1)) * crate::workgroup::DistanceJob::BYTES as u64,
                ),
                input("distance limits", &limits),
            ],
            None,
            None,
        )
    }
}
