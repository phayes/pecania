//! Extract immutable samples into fresh GPU topology. See docs/field_extraction.md.
use super::{
    BatchLayout, DEFAULT_LANES, Input, Preparation, PreparedSolid, ReportPass, ReportReadback,
    SetupError, Stage, input, params, require, storage, storage_limit,
};
use crate::workgroup::{
    Counts, FieldJob, FieldReport,
    gpu::{BatchScratch, BuildPass, GpuBatch, Positions, Runtime, TriangleBuilder, binding},
};

/// A one-shot extraction and solid check.
#[derive(Debug)]
#[must_use = "call encode to build and check the surfaces"]
pub struct FieldPass {
    prefix: wgpu::Buffer,
    extract: Vec<ReportPass<FieldReport>>,
    build: BuildPass,
    check: PreparedSolid,
    output: FieldOutput,
}

/// Read only slots whose report is valid. Refused slots have zero live counts.
#[derive(Debug)]
pub struct FieldOutput {
    batch: GpuBatch,
    positions: Positions,
    triangles: wgpu::Buffer,
    finish: ReportPass<FieldReport>,
}

impl Runtime {
    /// Each job samples its own region of the caller's immutable f32 buffer.
    /// Jobs may share values. Capacity reserves that many vertices and faces
    /// per output, with a minimum of one. Retry by making a new pass.
    /// Use [Self::extract_device] for a single grid above 262,144 nodes.
    pub fn extract(
        &self,
        values: &wgpu::Buffer,
        jobs: &[FieldJob],
        capacity: u32,
    ) -> Result<FieldPass, SetupError> {
        self.extract_with_budget(values, jobs, capacity, 8192, 262144)
    }
    /// Override the per-lane triangle-test and BVH-visit budgets on
    /// each final solid check. Use a new pass to retry exhausted work.
    /// Each limit is finite, in 0..=u32::MAX. Zero allows no work of
    /// that kind. Budget checks happen before counting another step.
    /// Does not alter the sampling, construction or acceptance tests.
    pub fn extract_with_budget(
        &self,
        values: &wgpu::Buffer,
        jobs: &[FieldJob],
        capacity: u32,
        tests: u32,
        visits: u32,
    ) -> Result<FieldPass, SetupError> {
        self.field_pass(values, jobs, capacity, tests, visits, false)
    }

    /// Extract one large grid across many workgroups, then build and certify
    /// the mesh. Accepts up to 256³ samples and the usual 65,536 face limit.
    /// Records six extraction dispatches without intermediate CPU readback.
    /// For batches of small grids use [Self::extract].
    pub fn extract_device(
        &self,
        values: &wgpu::Buffer,
        job: FieldJob,
        capacity: u32,
    ) -> Result<FieldPass, SetupError> {
        self.extract_device_with_budget(values, job, capacity, 8192, 262144)
    }

    /// As [Self::extract_device], with the same per-lane final validation
    /// budgets and retry semantics as [Self::extract_with_budget].
    pub fn extract_device_with_budget(
        &self,
        values: &wgpu::Buffer,
        job: FieldJob,
        capacity: u32,
        tests: u32,
        visits: u32,
    ) -> Result<FieldPass, SetupError> {
        self.field_pass(values, &[job], capacity, tests, visits, true)
    }

    fn field_pass(
        &self,
        values: &wgpu::Buffer,
        jobs: &[FieldJob],
        capacity: u32,
        tests: u32,
        visits: u32,
        device_wide: bool,
    ) -> Result<FieldPass, SetupError> {
        let defaults = &self.0;
        let device = &defaults.device;
        let limits = device.limits();
        let n = jobs.len() as u64;
        require(
            "field jobs",
            n,
            u64::from(limits.max_compute_workgroups_per_dimension),
        )?;
        let cap = capacity.max(1);
        require(
            "field faces",
            u64::from(cap),
            u64::from(FieldJob::MAX_FACES),
        )?;
        let samples = jobs
            .iter()
            .filter_map(|j| {
                if device_wide {
                    j.grid.device_samples()
                } else {
                    j.grid.samples()
                }
            })
            .max()
            .unwrap_or(1);
        let slots = n.max(1) * u64::from(cap);
        let scratch = n.max(1) * u64::from(samples) * 8;
        let limit = storage_limit(&limits);
        require("field scratch", scratch, limit)?;
        require("field points", 16 * slots, limit)?;
        require("field descriptors", 64 * n.max(1), limit)?;
        binding("field samples", values, 4, &limits)?;
        let sizes = Counts {
            vertices: cap,
            faces: cap,
            edges: cap * 3,
        };
        let layout = BatchLayout::empty(&vec![sizes; jobs.len()]).map_err(SetupError::Layout)?;
        let (claims, edits) = BatchScratch::requirements(&[&layout], &limits)?;
        let (batch, prefix) =
            BatchScratch::allocate(defaults.clone(), claims, edits).with_prefix(layout);
        let points = storage(device, "field positions", 16 * slots);
        let triangles = storage(device, "field indices", 12 * slots);
        let counts = storage(device, "field mesh counts", 8 * n.max(1));
        let reports = storage(device, "field extraction", 64 * n.max(1));
        let extract = if device_wide {
            // The same reports and temporary storage span all phases.
            let tiles = samples.div_ceil(1024);
            let offsets = storage(device, "node offsets", scratch);
            let summaries = storage(device, "tile summaries", 64 * u64::from(tiles));
            let kernel = Stage::ExtractDevice.kernel(defaults)?;
            let mut passes = Vec::with_capacity(6);
            for (phase, groups) in [tiles, 1, tiles, 1, tiles, tiles].into_iter().enumerate() {
                let mut words = [0u32; 20];
                words[..16].copy_from_slice(&jobs[0].words(cap, samples));
                words[16] = phase as u32;
                let job = params(device, &words);
                passes.push(kernel.bind_rows(
                    1,
                    u64::from(groups),
                    [
                        input("grid and phase", &job),
                        input("samples", values),
                        input("node offsets", &offsets),
                        input("positions", &points),
                        input("indices", &triangles),
                        input("counts", &counts),
                        input("tile summaries", &summaries),
                    ],
                    Some(&reports),
                    None,
                )?);
            }
            passes
        } else {
            let mut rows = jobs
                .iter()
                .map(|job| job.words(cap, samples))
                .collect::<Vec<_>>();
            if rows.is_empty() {
                rows.push([0; 16]);
            }
            let grids = params(device, bytemuck::cast_slice(&rows));
            vec![Stage::Extract.kernel(defaults)?.bind_rows(
                n as u32,
                n,
                [
                    input("grids", &grids),
                    input("samples", values),
                    Input {
                        name: "node offsets",
                        buffer: None,
                        bytes: scratch,
                    },
                    input("positions", &points),
                    input("indices", &triangles),
                    input("counts", &counts),
                ],
                Some(&reports),
                None,
            )?]
        };
        let build = defaults
            .triangles
            .get_or_init(|| TriangleBuilder::new(device, DEFAULT_LANES))
            .as_ref()
            .map_err(Clone::clone)?
            .for_batch(&batch, &counts, &triangles)?;
        let positions = batch.positions(&points)?;
        let check = batch
            .prepare_geometry(&positions, Preparation::new(cap))?
            .validate_solid_with_budget(tests, visits)?;
        let finish = Stage::CheckField.kernel(defaults)?.bind_rows(
            n as u32,
            n,
            [
                input("mesh", batch.mesh()),
                input("extraction", &reports),
                input("build", build.reports()),
                input("solid", check.reports()),
                input("captures", check.surface().descriptors()),
            ],
            None,
            None,
        )?;
        Ok(FieldPass {
            prefix,
            extract,
            build,
            check,
            output: FieldOutput {
                batch,
                positions,
                triangles,
                finish,
            },
        })
    }
}
impl FieldPass {
    /// Extract, build and certify. No host readback between passes.
    pub fn encode(self, encoder: &mut wgpu::CommandEncoder) -> FieldOutput {
        let out = self.output;
        encoder.copy_buffer_to_buffer(&self.prefix, 0, out.batch.mesh(), 0, self.prefix.size());
        for phase in &self.extract {
            phase.encode(encoder);
        }
        self.build.encode(encoder);
        out.positions.mark_written(encoder);
        self.check.encode_capture(encoder);
        self.check.encode_validation(encoder);
        out.finish.encode(encoder);
        out.positions.mark_written(encoder);
        out
    }
}
impl FieldOutput {
    pub fn batch(&self) -> &GpuBatch {
        &self.batch
    }
    pub fn positions(&self) -> &Positions {
        &self.positions
    }
    /// Three mesh-local indices per live face in the layout's face range.
    pub fn triangles(&self) -> &wgpu::Buffer {
        &self.triangles
    }
    pub fn reports(&self) -> &wgpu::Buffer {
        self.finish.reports()
    }
    pub fn prepare_readback(&self) -> Result<ReportReadback<FieldReport>, SetupError> {
        self.finish.prepare_readback()
    }
}
