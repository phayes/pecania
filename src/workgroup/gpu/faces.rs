use super::{
    BatchLayout, FaceReport, GpuBatch, Input, Operation, ReportKernel, ReportPass, SetupError,
    bytes, groups, storage_limit,
};
use crate::workgroup::FaceGeometry;

/// Compute face centroids, areas and normals on validated meshes.
///
/// Each position is a vec4f with xyz coordinates and an unused fourth
/// component. Use finite inputs within the numeric range of Nibe's
/// triangle functions. Subtractions, centroids and area vectors must
/// stay finite, with area vector lengths below about 1.8e19. Normals
/// become zero below a squared area-vector length of 2^-102.
///
/// Use a separate application revision for position changes. This pass
/// reads topology without changing it. Use the output in later passes.
#[derive(Debug)]
pub struct FaceQuery {
    direct: ReportKernel,
    striped: Option<ReportKernel>,
    lanes: u32,
    extra: u32,
}

/// Reusable geometry dispatch. Each [FaceReport] describes a live
/// prefix in the separate, caller-owned geometry buffer.
pub type FacePass = ReportPass<FaceReport>;

impl FaceQuery {
    /// Linked `pecania::kernels::faces` shader. Entries `by_mesh` and `by_job`.
    pub const WGSL: &'static str = include_str!(concat!(env!("OUT_DIR"), "/flat_faces.wgsl"));

    /// Build pipelines for this device and linear workgroup size.
    /// One group per mesh suffices on devices with four storage bindings.
    pub fn new(device: &wgpu::Device, lanes: u32) -> Result<Self, SetupError> {
        let direct = ReportKernel::new(device, Operation::Faces, lanes)?;
        let limits = device.limits();
        let striped = if limits.max_storage_buffers_per_shader_stage >= 5
            && limits.max_bindings_per_bind_group >= 5
            && limits.max_non_sampler_bindings >= 5
        {
            Some(ReportKernel::new(device, Operation::FaceJobs, lanes)?)
        } else {
            None
        };
        Ok(Self {
            direct,
            striped,
            lanes,
            extra: 256,
        })
    }

    /// Limit additional workgroups across the batch. The default is 256.
    /// Zero forces one group per mesh with no schedule buffer. This can
    /// help when most reserved face rows are unused. Live counts can
    /// change across executions without rebuilding a pass.
    #[must_use]
    pub fn with_extra_groups(mut self, extra: u32) -> Self {
        self.extra = extra;
        self
    }

    /// Use the batch topology with caller-owned position and geometry
    /// buffers. See [Self::prepare] for their required sizes.
    pub fn for_batch(
        &self,
        batch: &GpuBatch,
        positions: &wgpu::Buffer,
        geometry: &wgpu::Buffer,
    ) -> Result<FacePass, SetupError> {
        self.prepare(batch.layout(), batch.mesh(), positions, geometry)
    }

    /// Bind distinct whole storage buffers. Supply one 16-byte vec4f per
    /// vertex of capacity and one 32-byte [FaceGeometry] per face of
    /// capacity, each with at least one row. Include the padding in the
    /// layout. Use [FaceGeometry::buffer_bytes] for the output size.
    pub fn prepare(
        &self,
        layout: &BatchLayout,
        mesh: &wgpu::Buffer,
        positions: &wgpu::Buffer,
        geometry: &wgpu::Buffer,
    ) -> Result<FacePass, SetupError> {
        self.bind(layout, mesh, positions, geometry, None)
    }

    /// As [Self::prepare], with a separate report buffer supplied by the caller.
    /// On a setup error or empty batch no output is written. Only consume
    /// slots below the returned pass's length after executing it.
    pub fn prepare_into(
        &self,
        layout: &BatchLayout,
        mesh: &wgpu::Buffer,
        positions: &wgpu::Buffer,
        geometry: &wgpu::Buffer,
        reports: &wgpu::Buffer,
    ) -> Result<FacePass, SetupError> {
        self.bind(layout, mesh, positions, geometry, Some(reports))
    }

    fn bind(
        &self,
        layout: &BatchLayout,
        mesh: &wgpu::Buffer,
        positions: &wgpu::Buffer,
        geometry: &wgpu::Buffer,
        reports: Option<&wgpu::Buffer>,
    ) -> Result<FacePass, SetupError> {
        let limits = self.direct.device.limits();
        let count = groups(layout, &limits)?;
        let inputs = [
            Input::bound("mesh", mesh, bytes(layout.sizes().mesh_words)),
            Input::bound(
                "positions",
                positions,
                16 * u64::from(layout.sizes().rows.vertices.max(1)),
            ),
            Input::bound("geometry", geometry, FaceGeometry::buffer_bytes(layout)),
        ];
        if let Some(kernel) = &self.striped {
            let budget = job_budget(
                self.extra,
                count,
                limits.max_compute_workgroups_per_dimension,
                storage_limit(&limits),
            );
            if let Some(jobs) = schedule(layout, self.lanes, budget) {
                return kernel.bind_scheduled(layout, inputs, reports, Some(&jobs));
            }
        }
        self.direct.bind_reports(layout, inputs, reports)
    }
}

fn job_budget(extra: u32, count: u32, max_groups: u32, max_bytes: u64) -> u32 {
    let max_jobs = u64::from(max_groups).min(max_bytes / size_of::<[u32; 3]>() as u64) as u32;
    extra.min(max_jobs.saturating_sub(count))
}

// Divide the *total* capacity by the budget, including no padding
// between mesh ranges. Each mesh gets max(1, ceil(capacity / target))
// groups. Extra groups per mesh <= capacity / target, so in aggregate
// the result fits the budget. No live counts feed the plan.
fn schedule(layout: &BatchLayout, lanes: u32, budget: u32) -> Option<Vec<[u32; 3]>> {
    if budget == 0 {
        return None;
    }
    let meshes = layout.meshes();
    let total: u64 = meshes.iter().map(|d| u64::from(d.face_capacity)).sum();
    let target = total.div_ceil(u64::from(budget)).max(u64::from(lanes));
    if meshes.iter().all(|d| u64::from(d.face_capacity) <= target) {
        return None;
    }
    let jobs: Vec<_> = meshes
        .iter()
        .enumerate()
        .flat_map(|(m, d)| {
            let parts = u64::from(d.face_capacity).div_ceil(target).max(1) as u32;
            (0..parts).map(move |part| [m as u32, part, parts])
        })
        .collect();
    debug_assert!(jobs.len() - meshes.len() <= budget as usize);
    Some(jobs)
}

#[test]
fn schedules_fall_back_when_bindings_or_groups_are_full() {
    assert_eq!(job_budget(50, 10, 10, 10000), 0);
    assert_eq!(job_budget(50, 10, 50, 119), 0);
    assert_eq!(job_budget(50, 10, 50, 131), 0);
    assert_eq!(job_budget(50, 10, 50, 132), 1);
    assert_eq!(job_budget(u32::MAX, 1, u32::MAX, u64::MAX), u32::MAX - 1);
    let layout = BatchLayout::empty(
        &[crate::workgroup::Counts {
            faces: 256,
            ..Default::default()
        }; 4],
    )
    .unwrap();
    assert!(schedule(&layout, 64, 4).is_none());
    assert_eq!(schedule(&layout, 64, 8).unwrap().len(), 8);
    assert!(schedule(&BatchLayout::empty(&[]).unwrap(), 1, 256).is_none());
}

#[test]
fn schedules_cover_every_live_prefix_within_budget() {
    use crate::workgroup::Counts;
    let counts = [0, 1, 3, 9, 65, 255, 256, 257, 1024, 8192, 32768].map(|faces| Counts {
        faces,
        ..Counts::default()
    });
    let layout = BatchLayout::empty(&counts).unwrap();
    for lanes in [1, 3, 64, 128, 256] {
        for budget in [0, 1, 2, 16, 256, 3000, u32::MAX] {
            let Some(jobs) = schedule(&layout, lanes, budget) else {
                assert!(budget <= 1);
                continue;
            };
            assert!(jobs.len() - counts.len() <= budget as usize);
            let mut jobs = jobs.as_slice();
            for (m, c) in counts.iter().enumerate() {
                let n = jobs[0][2];
                assert!(n > 0 && n <= c.faces.div_ceil(lanes).max(1));
                for part in 0..n {
                    assert_eq!(jobs[part as usize], [m as u32, part, n]);
                }
                jobs = &jobs[n as usize..];
                let mut visits = vec![0u32; c.faces as usize];
                for start in 0..lanes * n {
                    for f in (start..c.faces).step_by((lanes * n) as usize) {
                        visits[f as usize] += 1;
                    }
                }
                assert!(visits.iter().all(|&n| n == 1));
            }
            assert!(jobs.is_empty());
        }
    }
}
