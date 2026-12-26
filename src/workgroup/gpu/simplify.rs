//! Reduce triangle counts in independent ranges of an index buffer. Every dispatch works across
//! the batch, so a single mesh can use many workgroups.
use super::{
    DevicePass, Input, Kernel, ReportReadback, Runtime, SetupError,
    device::{Record, grid, plan_limits},
    input, params, require, storage, storage_limit,
};
use crate::workgroup::{SimplificationJob, SimplificationReport};
use nibe_gpu::plan::{Element, Layout, ScanPlan};

// Maximum number of scalar components per vertex (SIMPLIFY_ATTRIBUTES).
const MAX_ATTRIBUTES: usize = 16;
// Per-job limit in index entries.
const MAX_INDICES: u64 = 1 << 22;
// Limit the size of the dispatch list, which includes every round even if jobs finish early.
const MAX_ROUNDS: u64 = 1024;
// Option bits shared with the shader's BatchJob.
const PERMISSIVE: u32 = 1;
const AVOID_CONTACTS: u32 = 2;
// Sizes in 32-bit words for BatchStep, the batch header, a job and a cost tally.
const STEP_WORDS: usize = 28;
const HEAD_WORDS: u64 = 4;
const JOB_WORDS: u64 = 24;
const TALLY_WORDS: u64 = 528;
// Repeat selection to find more compatible merges without recomputing costs.
const TRIES: u32 = 4;
// Rebuild the list of positions still in use every second round.
const LIST_EVERY: u32 = 2;
// Each sweep gives a position at most one move. Adjacent positions take separate turns.
const FIT_SWEEPS: u32 = 2;
const FIT_TURNS: u32 = 8;
// BATCH_FITTING lets finished jobs participate in the final fit.
const FITTING: u32 = u32::MAX;

const KERNELS: [Kernel; 9] = [
    Kernel::BatchPrepare,
    Kernel::BatchScan,
    Kernel::BatchFan,
    Kernel::BatchShape,
    Kernel::BatchPick,
    Kernel::BatchChoose,
    Kernel::BatchApply,
    Kernel::BatchPublish,
    Kernel::BatchFit,
];
// Use these indices to look up a kernel and its dispatch records.
const PREPARE: usize = 0;
const SCAN: usize = 1;
const FAN: usize = 2;
const SHAPE: usize = 3;
const PICK: usize = 4;
const CHOOSE: usize = 5;
const APPLY: usize = 6;
const PUBLISH: usize = 7;
const FIT: usize = 8;

/// Extra vertex data that influences which edges merge. For example, include surface normals to
/// reduce changes in shading. The pass only reads these values.
#[derive(Clone, Copy, Debug)]
pub struct VertexAttributes<'a> {
    /// A `STORAGE` buffer with `weights.len()` consecutive `f32` values per vertex. For normals,
    /// pack x, y and z without padding.
    pub values: &'a wgpu::Buffer,
    /// Supply up to 16 finite, nonnegative weights, one per component. Larger weights discourage
    /// changes to that component. Zero ignores it. Try `&[0.5, 0.5, 0.5]` for normals.
    ///
    /// At weight 1, changing a component by 1 over a given distance costs as much as moving the
    /// surface that distance. To limit rounding error, keep the difference between the largest
    /// and smallest weighted values of each component below about 100 per mesh.
    pub weights: &'a [f32],
}

impl VertexAttributes<'_> {
    pub(super) fn check(&self) -> Result<(), SetupError> {
        let valid = |weight: &f32| weight.is_finite() && *weight >= 0.;
        if self.weights.len() > MAX_ATTRIBUTES || !self.weights.iter().all(valid) {
            return Err(SetupError::InvalidAttributeWeights);
        }
        Ok(())
    }
}

/// Buffers shared by all jobs in a batch. Create each with `STORAGE` usage.
#[derive(Clone, Copy, Debug)]
pub struct SimplificationInput<'a> {
    /// Four `f32` values per vertex. The pass reads x, y and z and ignores the fourth value.
    pub positions: &'a wgpu::Buffer,
    /// Two `u32` values per vertex. The first identifies the position. Give vertices at the same
    /// point the same ID, even across a texture seam. Give different points distinct IDs.
    /// Reserve `u32::MAX`.
    ///
    /// The second value controls merges. Use 0 for normal handling, 1 to lock the position, 2 to
    /// protect its seams during permissive merges or 3 for both. Each job combines the flags of
    /// all vertices it uses at that position. A lock prevents movement, but the vertex can still
    /// disappear if all its triangles disappear.
    pub tags: &'a wgpu::Buffer,
    /// Three `u32` vertex indices per triangle. Each job overwrites the beginning of its range
    /// with the surviving triangles.
    pub indices: &'a wgpu::Buffer,
    /// Optional components to consider when estimating merge error.
    pub attributes: Option<VertexAttributes<'a>>,
    /// Optional output for a final adjustment that brings the simplified mesh closer to the
    /// original surface. Use `None` to keep the original positions.
    ///
    /// Pass `positions` itself to update it in place, or supply a buffer initialized with a copy
    /// of `positions`. Only moved vertices get new x, y and z values. The fourth component and
    /// all attributes stay unchanged.
    ///
    /// Lock vertices shared by jobs in every job that uses them. Otherwise multiple jobs can
    /// write different positions to the same entry.
    pub fitted_positions: Option<&'a wgpu::Buffer>,
}

/// A prepared batch that overwrites the input indices. Before repeating [`Self::encode`] on the
/// same input, restore the indices and any positions updated in place.
#[derive(Debug)]
#[must_use = "encode the pass to simplify the indices"]
pub struct SimplificationPass {
    device: wgpu::Device,
    passes: Vec<DevicePass>,
    // Each pair selects a kernel and one of its records in execution order.
    order: Vec<(usize, usize)>,
    counts: wgpu::Buffer,
    reports: wgpu::Buffer,
    jobs: u32,
}

impl Runtime {
    /// Prepares a pass that reduces triangle counts by merging the two ends of an edge. Use one
    /// job per mesh or independent region. Each dispatch covers all jobs. Only indices change
    /// unless you supply [`fitted_positions`](SimplificationInput::fitted_positions).
    ///
    /// Give each job a separate index range. Jobs may share vertices. To keep adjoining meshes
    /// aligned, lock the vertices on both sides of their common border. Positions used by more
    /// than 4,096 triangle corners stay fixed automatically.
    ///
    /// Set `max_rounds` to a value from 0 to 1,024. Start with 16. Removing three quarters of
    /// the triangles typically takes 8 to 12 rounds. Unused rounds still take time. Zero skips
    /// merges but still runs setup and any requested fitting. If a job runs out of rounds above
    /// its target, it reports `SimplificationStop::Budget` and the result is still usable.
    ///
    /// After execution, check [`SimplificationReport::usable`] for each job. Read three indices
    /// per reported triangle from the start of that job's range.
    ///
    /// Allow about 55 bytes of temporary storage per index for a typical mesh, plus about 6 KB
    /// per job. Attributes increase this cost. Split large batches if a buffer exceeds the
    /// device limit.
    ///
    /// # Errors
    ///
    /// Returns a `SetupError` if index ranges overlap or exceed the index buffer, a job has
    /// more than 2²² indices, `max_rounds` exceeds 1,024, or the attribute weights are invalid.
    /// The fitted output must be at least as large as `positions` and may share a buffer only
    /// with `positions`. Setup also checks buffer requirements and device limits.
    pub fn simplify(
        &self,
        source: SimplificationInput<'_>,
        jobs: &[SimplificationJob],
        max_rounds: u32,
    ) -> Result<SimplificationPass, SetupError> {
        self.simplify_with_lanes(source, jobs, max_rounds, self.simplification_lanes())
    }

    /// Returns the workgroup size to use when estimating dispatch sizes for [`Self::simplify`].
    pub(super) fn simplification_lanes(&self) -> u32 {
        self.0.lanes_up_to(256, &KERNELS)
    }

    fn simplify_with_lanes(
        &self,
        source: SimplificationInput<'_>,
        jobs: &[SimplificationJob],
        max_rounds: u32,
        lanes: u32,
    ) -> Result<SimplificationPass, SetupError> {
        let device = &self.0.device;
        let limits = device.limits();
        let limit = storage_limit(&limits);
        check_ranges(jobs, source.indices.size() / 4)?;
        require("rounds", max_rounds.into(), MAX_ROUNDS)?;

        // The kernel requires a binding even when there are no components to read.
        let attributes = source.attributes.filter(|a| !a.weights.is_empty());
        if let Some(attributes) = attributes {
            attributes.check()?;
        }
        let weights = attributes.map_or(&[][..], |a| a.weights);
        let placeholder = storage(device, "vertex attributes", 4);
        let values = attributes.map_or(&placeholder, |a| a.values);
        let fitted = source.fitted_positions;
        if let Some(fitted) = fitted.filter(|b| b.size() < source.positions.size()) {
            return Err(SetupError::TooShort {
                resource: "fitted positions",
                needed: source.positions.size(),
                available: fitted.size(),
            });
        }
        // Allow in-place fitting only for positions. Writing to any other input would corrupt it.
        let others = [
            Some(source.tags),
            Some(source.indices),
            attributes.map(|a| a.values),
        ];
        if fitted.is_some() && others.contains(&fitted) {
            return Err(SetupError::AliasedBuffers);
        }

        // Check the device limits while sizes still fit in 64 bits.
        let sizes = Sizes::of(jobs, weights.len() as u32);
        require("simplification corners", 4 * sizes.corner_words(), limit)?;
        require("simplification vertices", 4 * sizes.vertex_words(), limit)?;
        require("simplification counts", 4 * sizes.scan_workspace(), limit)?;
        let plans = Scans::new(sizes, lanes, &limits)?;
        let count_bytes = 4 * sizes.scan_workspace() + plans.workspace_bytes();
        require("simplification counts", count_bytes, limit)?;

        // Schedule every round up front so the CPU never has to read intermediate counts.
        let mut plan = Schedule::new(sizes, weights, lanes, &limits, &plans);
        plan.set_up();
        for round in 0..max_rounds {
            plan.merge(round);
        }
        if fitted.is_some() {
            plan.fit();
        }
        plan.publish();
        let rows = params(device, job_rows(jobs).as_flattened());
        let corners = storage(
            device,
            "simplification corners",
            (4 * sizes.corner_words()).max(4),
        );
        let vertices = storage(device, "simplification vertices", 4 * sizes.vertex_words());
        let counts = storage(device, "simplification counts", count_bytes);
        let report_bytes = (jobs.len().max(1) * SimplificationReport::BYTES) as u64;
        let reports = storage(device, "simplification reports", report_bytes);

        // Reuse each kernel's buffer bindings across rounds.
        let table = input("simplification jobs", &rows);
        let list = Input::bound("indices", source.indices, 4);
        let tables = [
            input("simplification corners", &corners),
            input("simplification vertices", &vertices),
            input("simplification counts", &counts),
        ];
        let [corners, vertices, tallies] = tables;
        let prepare = [
            table,
            Input::bound("positions", source.positions, 16),
            Input::bound("vertex tags", source.tags, 8),
            Input::bound("vertex attributes", values, 4),
            list,
            corners,
            vertices,
            tallies,
        ];
        let reports_input = input("simplification reports", &reports);
        let publish = [table, list, corners, vertices, tallies, reports_input];
        let mut passes = (0..FIT)
            .map(|kernel| {
                let (op, steps) = (KERNELS[kernel], &plan.steps[kernel][..]);
                match kernel {
                    PREPARE => DevicePass::from_records(&self.0, op, lanes, steps, prepare),
                    SCAN => DevicePass::from_records(&self.0, op, lanes, steps, [tallies]),
                    PUBLISH => DevicePass::from_records(&self.0, op, lanes, steps, publish),
                    _ => DevicePass::from_records(&self.0, op, lanes, steps, tables),
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        if let Some(fitted) = fitted {
            let points = Input::bound("fitted positions", fitted, 16);
            let fit = [corners, vertices, tallies, points];
            let (op, steps) = (KERNELS[FIT], &plan.steps[FIT][..]);
            passes.push(DevicePass::from_records(&self.0, op, lanes, steps, fit)?);
        }
        Ok(SimplificationPass {
            device: device.clone(),
            passes,
            order: plan.order,
            counts,
            reports,
            jobs: jobs.len() as u32,
        })
    }
}

/// Total reserved slots and job count for the batch, plus the component count per vertex.
#[derive(Clone, Copy, Debug)]
struct Sizes {
    corners: u64,
    vertices: u64,
    jobs: u64,
    attributes: u32,
}

impl Sizes {
    fn of(jobs: &[SimplificationJob], attributes: u32) -> Self {
        let slots =
            |size: fn(&SimplificationJob) -> u32| jobs.iter().map(|job| u64::from(size(job))).sum();
        Self {
            corners: slots(corner_slots),
            vertices: slots(vertex_slots),
            jobs: jobs.len() as u64,
            attributes,
        }
    }

    // Keep word counts consistent with the layout in `batch_tables.wesl`.
    fn corner_words(self) -> u64 {
        6 * self.corners
    }

    fn vertex_words(self) -> u64 {
        let shading = match self.attributes {
            0 => 0,
            some => 11 + 5 * u64::from(some),
        };
        (35 + shading) * self.vertices + 1
    }

    fn fans(self) -> u64 {
        HEAD_WORDS + (JOB_WORDS + 3 * TALLY_WORDS) * self.jobs + 4 * self.vertices
    }

    // The ranks follow the fan counts. Both arrays reserve a final entry for the total.
    fn ranks(self) -> u64 {
        self.fans() + self.vertices + 1
    }

    fn scan_workspace(self) -> u64 {
        self.ranks() + (self.corners / 3).max(2 * self.vertices) + 1
    }
}

/// Estimates an upper bound in bytes for one job's share of the largest temporary buffer.
pub(super) fn job_bytes(job: &SimplificationJob, attributes: u32) -> u64 {
    let sizes = Sizes::of(std::slice::from_ref(job), attributes);
    let counts = sizes.scan_workspace();
    // Allow for partial blocks and the smaller arrays of block sums at each scan level.
    let counts = counts + counts / 256 + 4;
    4 * counts.max(sizes.corner_words()).max(sizes.vertex_words())
}

/// Bounds the number of workgroups one job adds to a single dispatch. Sum these bounds
/// across jobs to check whether a batch fits the device's dispatch limit.
pub(super) fn job_workgroups(job: &SimplificationJob, lanes: u32) -> u64 {
    let sizes = Sizes::of(std::slice::from_ref(job), 0);
    let items = sizes.corners.max(2 * sizes.vertices + 1);
    items.max(3 * TALLY_WORDS).div_ceil(lanes.into())
}

fn corner_slots(job: &SimplificationJob) -> u32 {
    job.index_count.next_multiple_of(3)
}

fn vertex_slots(job: &SimplificationJob) -> u32 {
    job.vertices.min(job.index_count)
}

/// Packs job settings and cumulative slot offsets into `BatchJob` rows. Keep one dummy row for
/// an empty batch so the binding has a nonzero size.
fn job_rows(jobs: &[SimplificationJob]) -> Vec<[u32; 8]> {
    let (mut corners, mut vertices) = (0, 0);
    let mut rows = Vec::with_capacity(jobs.len().max(1));
    for job in jobs {
        let permissive = if job.permissive { PERMISSIVE } else { 0 };
        let apart = if job.avoid_contacts {
            AVOID_CONTACTS
        } else {
            0
        };
        rows.push([
            job.first_index,
            job.index_count,
            vertex_slots(job),
            job.goal,
            job.max_error.to_bits(),
            permissive | apart,
            corners,
            vertices,
        ]);
        corners += corner_slots(job);
        vertices += vertex_slots(job);
    }
    rows.resize(rows.len().max(1), [0; 8]);
    rows
}

/// Plans for converting counts into offsets for positions, adjacent triangles, merges near the
/// goal and output triangles. The scans take turns using the same workspace.
struct Scans {
    places: ScanPlan,
    fans: ScanPlan,
    trim: ScanPlan,
    kept: ScanPlan,
}

impl Scans {
    fn new(sizes: Sizes, lanes: u32, limits: &wgpu::Limits) -> Result<Self, SetupError> {
        let workspace = sizes.scan_workspace() as u32;
        let plan = |count: u64, data: u64| {
            let layout = Layout::Arena {
                data: data as u32,
                workspace,
            };
            let limits = plan_limits(limits, lanes);
            ScanPlan::new(count as u32, lanes, Element::U32, layout, limits)
                .map_err(SetupError::Plan)
        };
        Ok(Self {
            places: plan(2 * sizes.vertices + 1, sizes.ranks())?,
            fans: plan(sizes.vertices + 1, sizes.fans())?,
            trim: plan(sizes.vertices + 1, sizes.ranks())?,
            kept: plan(sizes.corners / 3 + 1, sizes.ranks())?,
        })
    }

    fn workspace_bytes(&self) -> u64 {
        [&self.places, &self.fans, &self.trim, &self.kept]
            .map(ScanPlan::workspace_bytes)
            .into_iter()
            .fold(0, u64::max)
    }
}

/// Stores dispatch parameters by kernel and records the order in which to run them.
struct Schedule<'a> {
    limits: &'a wgpu::Limits,
    scans: &'a Scans,
    lanes: u32,
    corners: u32,
    vertices: u32,
    jobs: u32,
    attributes: u32,
    base: [u32; STEP_WORDS],
    steps: [Vec<Record<STEP_WORDS>>; KERNELS.len()],
    order: Vec<(usize, usize)>,
}

// Select when `scan_batch_step` may skip a scan.
const SCAN_ALWAYS: u32 = 0;
const SCAN_ROUND: u32 = 1;
const SCAN_TRIM: u32 = 2;

// Each action number selects a constant in the corresponding shader module.
impl<'a> Schedule<'a> {
    fn new(
        sizes: Sizes,
        weights: &[f32],
        lanes: u32,
        limits: &'a wgpu::Limits,
        scans: &'a Scans,
    ) -> Self {
        let [corners, vertices, jobs] =
            [sizes.corners, sizes.vertices, sizes.jobs].map(|count| count as u32);
        let attributes = sizes.attributes;
        let [fans, ranks] = [sizes.fans(), sizes.ranks()].map(|first| first as u32);
        let mut base = [0; STEP_WORDS];
        base[6..12].copy_from_slice(&[corners, vertices, jobs, attributes, fans, ranks]);
        for (word, weight) in base[12..].iter_mut().zip(weights) {
            *word = weight.to_bits();
        }
        Self {
            limits,
            scans,
            lanes,
            corners,
            vertices,
            jobs,
            attributes,
            base,
            steps: Default::default(),
            order: Vec::new(),
        }
    }

    fn set_up(&mut self) {
        let (scans, c, n, jobs) = (self.scans, self.corners, self.vertices, self.jobs);

        // Assign each job its own vertex numbers and group vertices that share a position.
        self.run_all(PREPARE, 0, &[jobs, c, jobs, 2 * n, 2 * n + 1]);
        self.scan(&scans.places, SCAN_ALWAYS);
        self.run(PREPARE, 5, 2 * n);
        self.scan(&scans.fans, SCAN_ALWAYS);
        self.run_all(PREPARE, 6, &[(n + 1).max(jobs), 2 * n, n, n + 1, c]);

        // Measure the input once so later rounds estimate error against the original surface.
        self.list_fans(SCAN_ROUND);
        self.run_all(SHAPE, 0, &[n, n, n, n]);
        if self.attributes != 0 {
            self.run(SHAPE, 4, n);
        }
        self.run_all(SHAPE, 5, &[(n + 1).max(c / 3), jobs]);
    }

    fn merge(&mut self, round: u32) {
        let (scans, n, jobs) = (self.scans, self.vertices, self.jobs);
        self.base[5] = round;
        self.list_fans(SCAN_ROUND);
        if round.is_multiple_of(LIST_EVERY) {
            self.list_places(SCAN_ROUND);
        }

        // Each eligible position proposes a merge. Select compatible proposals and trim them to
        // the goal.
        self.run(PICK, 0, n);
        self.run_all(CHOOSE, 0, &[jobs, n]);
        for _ in 0..TRIES {
            self.run_all(CHOOSE, 2, &[n, n, n]);
        }
        self.run_all(CHOOSE, 5, &[n, n, jobs, n, jobs, n + 1]);
        self.scan(&scans.trim, SCAN_TRIM);
        self.run(CHOOSE, 11, n);

        let tallies = 3 * TALLY_WORDS as u32 * jobs;
        self.run_all(
            APPLY,
            0,
            &[(n + 1).max(tallies), n, n, self.corners / 3, jobs],
        );
    }

    fn fit(&mut self) {
        let n = self.vertices;
        self.base[5] = FITTING;
        self.list_fans(SCAN_ALWAYS);
        self.list_places(SCAN_ALWAYS);
        self.run(FIT, 0, n);
        for _ in 0..FIT_SWEEPS {
            self.run(FIT, 1, n);
            for _ in 0..FIT_TURNS {
                self.run_all(FIT, 2, &[n, n]);
            }
        }
        self.run(FIT, 4, n);
    }

    fn publish(&mut self) {
        let (scans, faces) = (self.scans, self.corners / 3);
        self.run(PUBLISH, 0, faces + 1);
        self.scan(&scans.kept, SCAN_ALWAYS);
        self.run_all(PUBLISH, 1, &[faces, self.jobs]);
    }

    fn list_fans(&mut self, action: u32) {
        let (scans, faces) = (self.scans, self.corners / 3);
        self.run(FAN, 0, faces);
        self.scan(&scans.fans, action);
        self.run(FAN, 1, faces);
    }

    // Pack positions with at least one triangle into a list for later dispatches.
    fn list_places(&mut self, action: u32) {
        let scans = self.scans;
        self.run(CHOOSE, 12, self.vertices + 1);
        self.scan(&scans.trim, action);
        self.run(CHOOSE, 13, self.vertices);
    }

    fn add(&mut self, kernel: usize, words: [u32; STEP_WORDS], groups: [u32; 3]) {
        self.order.push((kernel, self.steps[kernel].len()));
        self.steps[kernel].push((words, groups));
    }

    fn run(&mut self, kernel: usize, action: u32, items: u32) {
        let mut words = self.base;
        words[4] = action;
        self.add(kernel, words, grid(self.limits, self.lanes, items));
    }

    // Schedule successive action numbers with the corresponding lane counts in `items`.
    fn run_all(&mut self, kernel: usize, first: u32, items: &[u32]) {
        for (action, &items) in (first..).zip(items) {
            self.run(kernel, action, items);
        }
    }

    fn scan(&mut self, plan: &ScanPlan, action: u32) {
        for step in plan.dispatches() {
            let mut words = self.base;
            let record = &plan.parameters()[step.parameter_offset as usize..][..16];
            words[..4].copy_from_slice(&bytemuck::pod_read_unaligned::<[u32; 4]>(record));
            words[4] = action;
            self.add(SCAN, words, step.workgroups);
        }
    }
}

fn check_ranges(jobs: &[SimplificationJob], indices: u64) -> Result<(), SetupError> {
    for job in jobs {
        require("indices per job", job.index_count.into(), MAX_INDICES)?;
    }
    let mut ranges: Vec<_> = jobs
        .iter()
        .filter(|job| job.index_count != 0)
        .map(|job| {
            let first = u64::from(job.first_index);
            (first, first + u64::from(job.index_count))
        })
        .collect();
    ranges.sort_unstable();
    if ranges.windows(2).any(|pair| pair[1].0 < pair[0].1) {
        return Err(SetupError::OverlappingJobs);
    }
    let needed = ranges.last().map_or(0, |range| range.1);
    if needed > indices {
        return Err(SetupError::TooShort {
            resource: "indices",
            needed: 4 * needed,
            available: 4 * indices,
        });
    }
    Ok(())
}

impl SimplificationPass {
    /// Records setup, merge rounds, optional fitting and output writes. Wait for the commands to
    /// execute before reading the results.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.counts, 0, None);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        for &(kernel, step) in &self.order {
            self.passes[kernel].record_step(&mut pass, step);
        }
    }

    /// Returns the GPU buffer containing one [`SimplificationReport`] per job in input order.
    pub fn reports(&self) -> &wgpu::Buffer {
        &self.reports
    }

    /// Prepares a transfer of the reports to the CPU. Record the copy after [`Self::encode`].
    pub fn prepare_readback(&self) -> Result<ReportReadback<SimplificationReport>, SetupError> {
        ReportReadback::for_rows(&self.device, &self.reports, self.jobs)
    }
}

#[cfg(test)]
mod tests;
