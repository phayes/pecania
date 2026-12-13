use super::{
    Input, PreparedSolid, ReportPass, ReportReadback, SetupError, Stage, input, params, require,
    storage, storage_limit,
};
use crate::workgroup::{PairJob, PairReport};

/// Original face IDs and exact intersection geometry for a batch of
/// ordered solid pairs. Retain both source snapshots and this handle
/// while consuming the buffers. Do not modify the buffers externally.
#[derive(Debug)]
#[must_use = "encode before consuming face pairs or intersection records"]
pub struct Intersections {
    candidates: ReportPass<PairReport>,
    exact: ReportPass<PairReport>,
    pairs: wgpu::Buffer,
    cuts: wgpu::Buffer,
}

impl PreparedSolid {
    /// Compare pairs of slots in this batch in their common frame.
    /// Capacity counts box candidates per job. Use zero to size a retry.
    pub fn intersections(
        &self,
        jobs: &wgpu::Buffer,
        count: u32,
        capacity: u32,
    ) -> Result<Intersections, SetupError> {
        self.intersections_with_budget(jobs, count, capacity, 262144)
    }

    /// Allow this many BVH visits per lane in each of count and replay.
    /// The effective limit is also bounded by u32::MAX / workgroup size.
    pub fn intersections_with_budget(
        &self,
        jobs: &wgpu::Buffer,
        count: u32,
        capacity: u32,
        visits: u32,
    ) -> Result<Intersections, SetupError> {
        let s = self.surface();
        let defaults = &s.defaults;
        let device = &defaults.device;
        let limits = device.limits();
        let limit = storage_limit(&limits);
        let n = u64::from(count);
        let slots = n * u64::from(capacity);
        let bytes = u64::from(count.max(1)) * PairJob::BYTES as u64;
        super::super::binding("pair jobs", jobs, bytes, &limits)?;
        require(
            "dispatch groups",
            n,
            u64::from(limits.max_compute_workgroups_per_dimension),
        )?;
        require("pair reports", n.max(1) * PairReport::BYTES as u64, limit)?;
        require(
            "triangle cut slots",
            slots.max(1),
            (limit / Intersections::CUT_BYTES).min(u64::from(u32::MAX)),
        )?;
        let pairs = storage(device, "face pairs", slots.max(1) * 8);
        let cuts = storage(
            device,
            "triangle cuts",
            slots.max(1) * Intersections::CUT_BYTES,
        );
        let budget = params(device, &[capacity, visits]);
        let descs = input("descriptors", s.descriptors());
        let triangles = input("triangles", s.triangles());
        let candidates = Stage::Candidates.kernel(defaults)?.bind_rows(
            count,
            n,
            [
                descs,
                triangles,
                input("BVH nodes", s.nodes()),
                input("solid reports", self.reports()),
                Input::bound("pair jobs", jobs, bytes),
                input("pair limits", &budget),
                input("face pairs", &pairs),
            ],
            None,
            None,
        )?;
        let exact = Stage::Cuts.kernel(defaults)?.bind_rows(
            count,
            n,
            [
                descs,
                triangles,
                input("candidate reports", candidates.reports()),
                input("face pairs", &pairs),
                input("pair limits", &budget),
                input(
                    "source features",
                    s.features()
                        .ok_or(SetupError::MissingPreparedCapabilities)?,
                ),
                input("triangle cuts", &cuts),
            ],
            None,
            None,
        )?;
        Ok(Intersections {
            candidates,
            exact,
            pairs,
            cuts,
        })
    }
}

impl Intersections {
    /// Storage stride of a WESL TriangleCut.
    pub const CUT_BYTES: u64 = 496;
    pub fn encode(&self, e: &mut wgpu::CommandEncoder) {
        self.candidates.encode(e);
        self.exact.encode(e);
    }
    pub fn reports(&self) -> &wgpu::Buffer {
        self.exact.reports()
    }
    pub fn prepare_readback(&self) -> Result<ReportReadback<PairReport>, SetupError> {
        self.exact.prepare_readback()
    }
    /// Pairs of u32 local face IDs, A then B, indexed by report.base + i.
    pub fn faces(&self) -> &wgpu::Buffer {
        &self.pairs
    }
    /// WESL TriangleCut rows in the same order. Check the report before use.
    pub fn cuts(&self) -> &wgpu::Buffer {
        &self.cuts
    }
}
