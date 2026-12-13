use super::{GpuBatch, Preparation, PreparedSurface, ReportPass, SetupError, Stage, input, params};
use crate::workgroup::{
    ContactReport, InspectionReport, SolidReport, ValidationRules,
    gpu::{Positions, ReportReadback},
};

/// Topology, capture, self-intersections and orientation in queue order.
#[derive(Debug)]
#[must_use = "encode before using a solid certificate"]
pub struct PreparedSolid {
    surface: PreparedSurface,
    inspection: ReportPass<InspectionReport>,
    contacts: ReportPass<ContactReport>,
    check: ReportPass<SolidReport>,
}

impl GpuBatch {
    /// Check a validated batch. Enables face IDs and an index. Uses the
    /// default per-lane contact budget for each of the two geometric checks.
    pub fn prepare_solid(
        &self,
        source: &Positions,
        plan: Preparation,
    ) -> Result<PreparedSolid, SetupError> {
        self.prepare_solid_with_budget(source, plan, 8192, 262144)
    }
    /// Per-lane test and node visit budgets apply separately to the
    /// contact and orientation passes. The runtime chooses 64, 128 or
    /// 256 lanes for the batch, so the effective total budget can vary.
    /// No partial solid on exhaustion.
    pub fn prepare_solid_with_budget(
        &self,
        source: &Positions,
        plan: Preparation,
        tests: u32,
        visits: u32,
    ) -> Result<PreparedSolid, SetupError> {
        let surface = self.prepare_surface(source, plan.with_features().with_index())?;
        let inspection = self.inspect_topology_with_rules(ValidationRules::simplicial())?;
        let contacts = surface.self_contacts_with_budget(tests, visits)?;
        let budget = params(&surface.defaults.device, &[tests, visits]);
        let check = Stage::Solid
            .validation_kernel(&surface.defaults, surface.validation_lanes)?
            .bind_reports(
                self.layout(),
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
            surface,
            inspection,
            contacts,
            check,
        })
    }
}

impl PreparedSolid {
    /// Capture and validate the same mesh. Do not interleave writers.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.inspection.encode(encoder);
        self.surface.encode(encoder);
        self.contacts.encode(encoder);
        self.check.encode(encoder);
    }
    /// Unsigned queries are still available on successful open snapshots.
    /// Recapturing through this handle invalidates the previous certificate.
    pub fn surface(&self) -> &PreparedSurface {
        &self.surface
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
        let s = &self.surface;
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
