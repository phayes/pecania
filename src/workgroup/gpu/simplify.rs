//! Simplify independent index ranges in parallel, with one workgroup per job in each round.
use super::{Input, Kernel, ReportPass, ReportReadback, Runtime, SetupError, input, params};
use crate::workgroup::{SimplificationJob, SimplificationReport};

// The shader's `SIMPLIFY_ATTRIBUTES`.
const MAX_ATTRIBUTES: usize = 16;
// Match the shader's `SimplifyJob` layout, with all weights after the nine fixed fields.
pub(super) type JobRow = [u32; 9 + MAX_ATTRIBUTES];
// The shader's `SIMPLIFY_PERMISSIVE`.
const PERMISSIVE: u32 = 1;
// The shader's `MAX_CORNERS`.
const MAX_INDICES: u64 = 1 << 22;
// These match `workspace_words` and `workspace_claims` in the shader.
const STATE_WORDS: u64 = 10;
const WORDS_PER_CORNER: u64 = 10;
const WORDS_PER_VERTEX: u64 = 23;
const WORDS_PER_SHADED_VERTEX: u64 = 11;
const WORDS_PER_ATTRIBUTE: u64 = 5;
const CLAIMS_PER_VERTEX: u64 = 2;

/// Vertex data to preserve during simplification. For example, provide normals to reduce
/// shading changes on coarse surfaces.
#[derive(Clone, Copy, Debug)]
pub struct VertexAttributes<'a> {
    /// Pack `weights.len()` consecutive f32 values per vertex in a `STORAGE` buffer. For
    /// normals, store x, y and z without padding.
    pub values: &'a wgpu::Buffer,
    /// Up to 16 finite, nonnegative weights, one per component. Zero ignores that component. At
    /// weight 1, changing a value by 1 across a distance costs as much as moving the surface
    /// that distance. Try `&[0.5, 0.5, 0.5]` for normals. Keep the range of each weighted
    /// component below about 100 within a surface to limit rounding error.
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

/// Input buffers for a batch of jobs. All need `STORAGE` usage.
#[derive(Clone, Copy, Debug)]
pub struct SimplificationInput<'a> {
    /// Four f32 per vertex. The fourth is ignored.
    pub positions: &'a wgpu::Buffer,
    /// Two u32 words per vertex. Give vertices the same first word exactly when they share a
    /// position, including across UV seams.
    ///
    /// Use the second word to hold a position fixed (1), protect its seams during permissive
    /// edits (2), do both (3), or apply neither rule (0). Flags apply to all vertices at that
    /// position used by the same job. A fixed vertex can still disappear if all its triangles
    /// collapse.
    pub tags: &'a wgpu::Buffer,
    /// Three u32 vertex indices per triangle. Each job writes its result at the start of its
    /// range.
    pub indices: &'a wgpu::Buffer,
    /// Values to preserve besides the shape, if any.
    pub attributes: Option<VertexAttributes<'a>>,
}

/// Prepared jobs that simplify the index buffer in place. Restore the original indices before
/// repeating the same pass with [`Self::encode`].
#[derive(Debug)]
#[must_use = "encode the pass to simplify the indices"]
pub struct SimplificationPass {
    start: ReportPass<SimplificationReport>,
    advance: ReportPass<SimplificationReport>,
    finish: ReportPass<SimplificationReport>,
    rounds: u32,
}

impl Runtime {
    /// Prepares a batch of jobs that reduce triangle counts by merging vertices along edges.
    /// Only the index buffer changes. Each round can merge many vertices. Jobs that finish
    /// before `max_rounds` skip the remaining rounds.
    ///
    /// Give jobs disjoint index ranges. Jobs can reference the same vertices. Lock every vertex
    /// on both sides of a shared border so the results still fit together. Check
    /// [`SimplificationReport::usable`] for each job before reading its output.
    pub fn simplify(
        &self,
        source: SimplificationInput<'_>,
        jobs: &[SimplificationJob],
        max_rounds: u32,
    ) -> Result<SimplificationPass, SetupError> {
        // Use more lanes per job for small batches. The cutoffs were measured on an M1 Max with
        // about 2,000 triangles per job.
        let wide = if jobs.len() <= 16 { 256 } else { 128 };
        let kernels = [
            Kernel::SimplifyStart,
            Kernel::SimplifyAdvance,
            Kernel::SimplifyFinish,
        ];
        let lanes = self.0.lanes_up_to(wide, &kernels);
        self.simplify_with_lanes(source, jobs, max_rounds, lanes)
    }

    fn simplify_with_lanes(
        &self,
        source: SimplificationInput<'_>,
        jobs: &[SimplificationJob],
        max_rounds: u32,
        lanes: u32,
    ) -> Result<SimplificationPass, SetupError> {
        let device = &self.0.device;
        let indices = source.indices.size() / 4;
        check_ranges(jobs, indices)?;

        let attributes = CheckedAttributes::new(device, source.attributes)?;
        let JobTable {
            mut rows,
            words,
            claims,
        } = JobTable::new(jobs, attributes.weights);
        let limit = super::storage_limit(&device.limits());
        let row_bytes = size_of_val(rows.as_slice()) as u64;
        super::require("simplification jobs", row_bytes, limit)?;
        super::require("simplification words", 4 * words, limit)?;
        super::require("simplification claims", 4 * claims, limit)?;
        // The job table must have a binding even for an empty batch.
        rows.resize(rows.len().max(1), [0; _]);

        let table = params(device, rows.as_flattened());
        let words = super::storage(device, "simplification words", 4 * words.max(1));
        let claims = super::storage(device, "simplification claims", 4 * claims.max(1));
        let workspace = Workspace {
            words: &words,
            claims: &claims,
        };
        let count = jobs.len() as u32;
        self.bind_jobs(
            source,
            &attributes,
            &table,
            count,
            workspace,
            max_rounds,
            lanes,
        )
    }

    /// Binds the first `count` jobs in `table`. Passes that run in sequence can reuse `workspace`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn bind_jobs(
        &self,
        source: SimplificationInput<'_>,
        attributes: &CheckedAttributes<'_>,
        table: &wgpu::Buffer,
        count: u32,
        workspace: Workspace<'_>,
        max_rounds: u32,
        lanes: u32,
    ) -> Result<SimplificationPass, SetupError> {
        let groups = u64::from(count);
        let kernel = |stage| self.0.pipeline(stage, lanes);
        let table = input("simplification jobs", table);
        let list = Input::bound("indices", source.indices, 4);
        let words = input("simplification words", workspace.words);
        let claims = input("simplification claims", workspace.claims);
        let start = kernel(Kernel::SimplifyStart)?.bind_rows(
            count,
            groups,
            [
                table,
                Input::bound("positions", source.positions, 16),
                Input::bound("vertex tags", source.tags, 8),
                Input::bound("vertex attributes", attributes.values(), 4),
                list,
                words,
                claims,
            ],
            None,
            None,
        )?;
        let advance = kernel(Kernel::SimplifyAdvance)?.bind_rows(
            count,
            groups,
            [table, words, claims],
            Some(start.reports()),
            None,
        )?;
        let finish = kernel(Kernel::SimplifyFinish)?.bind_rows(
            count,
            groups,
            [table, list, words],
            Some(start.reports()),
            None,
        )?;
        Ok(SimplificationPass {
            start,
            advance,
            finish,
            rounds: max_rounds,
        })
    }
}

/// Optional vertex attributes with validated component weights.
pub(super) struct CheckedAttributes<'a> {
    source: Option<&'a wgpu::Buffer>,
    // Bind this buffer when the job uses no attributes.
    placeholder: wgpu::Buffer,
    pub weights: &'a [f32],
}

impl<'a> CheckedAttributes<'a> {
    pub fn new(
        device: &wgpu::Device,
        attributes: Option<VertexAttributes<'a>>,
    ) -> Result<Self, SetupError> {
        let used = attributes.filter(|a| !a.weights.is_empty());
        if let Some(attributes) = used {
            attributes.check()?;
        }
        Ok(Self {
            source: used.map(|a| a.values),
            placeholder: super::storage(device, "vertex attributes", 4),
            weights: used.map_or(&[], |a| a.weights),
        })
    }

    pub fn values(&self) -> &wgpu::Buffer {
        self.source.unwrap_or(&self.placeholder)
    }
}

/// Temporary storage shared by the jobs in a pass.
#[derive(Clone, Copy)]
pub(super) struct Workspace<'a> {
    pub words: &'a wgpu::Buffer,
    pub claims: &'a wgpu::Buffer,
}

/// One shader record per job, with separate workspace ranges for each job.
pub(super) struct JobTable {
    pub rows: Vec<JobRow>,
    /// Total 32-bit words needed in `Workspace::words`.
    pub words: u64,
    /// Total atomic 32-bit words needed in `Workspace::claims`.
    pub claims: u64,
}

impl JobTable {
    pub fn new(jobs: &[SimplificationJob], weights: &[f32]) -> Self {
        let attributes = weights.len() as u32;
        let mut weight_bits = [0; MAX_ATTRIBUTES];
        for (bits, weight) in weight_bits.iter_mut().zip(weights) {
            *bits = weight.to_bits();
        }
        let (mut words, mut claims) = (0u64, 0u64);
        let mut rows = Vec::with_capacity(jobs.len().max(1));
        for job in jobs {
            let vertices = job.vertices.min(job.index_count);
            let mut row: JobRow = [0; _];
            let (fields, weights) = row.split_at_mut(9);
            fields.copy_from_slice(&[
                job.first_index,
                job.index_count,
                vertices,
                job.goal,
                job.max_error.to_bits(),
                words as u32,
                claims as u32,
                if job.permissive { PERMISSIVE } else { 0 },
                attributes,
            ]);
            weights.copy_from_slice(&weight_bits);
            rows.push(row);
            let (more_words, more_claims) = job_words(job, attributes);
            words += more_words;
            claims += more_claims;
        }
        Self {
            rows,
            words,
            claims,
        }
    }
}

/// Returns the ordinary and atomic storage word counts for one job.
pub(super) fn job_words(job: &SimplificationJob, attributes: u32) -> (u64, u64) {
    let vertices = u64::from(job.vertices.min(job.index_count));
    let corners = u64::from(job.index_count);
    let shading = match attributes {
        0 => 0,
        some => WORDS_PER_SHADED_VERTEX + WORDS_PER_ATTRIBUTE * u64::from(some),
    };
    (
        STATE_WORDS + WORDS_PER_CORNER * corners + (WORDS_PER_VERTEX + shading) * vertices,
        CLAIMS_PER_VERTEX * vertices,
    )
}

fn check_ranges(jobs: &[SimplificationJob], indices: u64) -> Result<(), SetupError> {
    for job in jobs {
        super::require("indices per job", job.index_count.into(), MAX_INDICES)?;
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
    /// Records setup, the requested rounds and the final write. Read indices only after
    /// execution.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.start.encode(encoder);
        for _ in 0..self.rounds {
            self.advance.encode(encoder);
        }
        self.finish.encode(encoder);
    }

    /// One [`SimplificationReport`] per job, in the order of the jobs.
    pub fn reports(&self) -> &wgpu::Buffer {
        self.start.reports()
    }

    /// Prepares a copy of the reports. Encode the copy after this pass.
    pub fn prepare_readback(&self) -> Result<ReportReadback<SimplificationReport>, SetupError> {
        self.finish.prepare_readback()
    }
}

// Simplify the same seam with and without a lock on one side. Changing the lane count must
// preserve rounding in each case.
#[test]
#[ignore = "requires a GPU adapter"]
fn every_lane_count_gives_the_same_bits() {
    use wgpu::{BufferUsages as Usage, util::DeviceExt};
    const SIDE: u32 = 24;
    let adapter = pollster::block_on(
        wgpu::Instance::default().request_adapter(&wgpu::RequestAdapterOptions::default()),
    )
    .unwrap();
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
    let buffer = |contents: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            usage: Usage::STORAGE | Usage::COPY_SRC,
            contents,
        })
    };

    // Both halves have their own vertices along the seam.
    let half = SIDE / 2 + 1;
    let (mut points, mut tags, mut list) = (Vec::new(), Vec::new(), Vec::new());
    for side in 0..2 {
        for y in 0..=SIDE {
            for x in 0..half {
                let column = side * (half - 1) + x;
                let height = ((column * 37 + y * 53 + column * y * 11) % 17) as f32 * 0.05;
                points.push([column as f32, y as f32, height, 0.]);
                tags.push([y * (SIDE + 1) + column, 0]);
                if x + 1 < half && y < SIDE {
                    let v = (side * (SIDE + 1) + y) * half + x;
                    list.extend([v, v + 1, v + half + 1, v, v + half + 1, v + half]);
                }
            }
        }
    }
    let (vertices, corners) = (points.len() as u32, list.len() as u32);
    let locked = tags
        .iter()
        .map(|&[id, _]| [id, u32::from(id % (SIDE + 1) > 18)]);
    let tags: Vec<_> = tags.iter().copied().chain(locked).collect();
    points.extend_from_within(..);
    list.extend(list.clone().iter().map(|v| v + vertices));
    let points = buffer(bytemuck::cast_slice(&points));
    let tags = buffer(bytemuck::cast_slice(&tags));
    let jobs = |permissive| {
        [0, corners].map(|first_index| SimplificationJob {
            first_index,
            index_count: corners,
            vertices,
            goal: corners / 12,
            max_error: f32::INFINITY,
            permissive,
        })
    };
    // Two values per vertex, one of which changes abruptly.
    let values: Vec<_> = (0..2 * vertices)
        .map(|v| [(v * 29 % 13) as f32 * 0.1, f32::from(v % 7 > 3)])
        .collect();
    let values = buffer(bytemuck::cast_slice(&values));

    let runtime = Runtime::new(&device);
    let run = |lanes, shaded: bool, permissive: bool| {
        let indices = buffer(bytemuck::cast_slice(&list));
        let source = SimplificationInput {
            positions: &points,
            tags: &tags,
            indices: &indices,
            attributes: shaded.then_some(VertexAttributes {
                values: &values,
                weights: &[0.5, 0.25],
            }),
        };
        let pass = runtime
            .simplify_with_lanes(source, &jobs(permissive), 24, lanes)
            .unwrap();
        let copy = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: indices.size() + pass.reports().size(),
            usage: Usage::COPY_DST | Usage::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        pass.encode(&mut encoder);
        encoder.copy_buffer_to_buffer(pass.reports(), 0, &copy, 0, pass.reports().size());
        let after = pass.reports().size();
        encoder.copy_buffer_to_buffer(&indices, 0, &copy, after, indices.size());
        queue.submit([encoder.finish()]).unwrap();
        copy.map_async(wgpu::MapMode::Read, .., |result| result.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        bytemuck::cast_slice::<u8, u32>(&copy.get_mapped_range(..).unwrap()).to_vec()
    };
    // Attributes and permission to break the seam each change the result.
    let mut results = Vec::new();
    for (shaded, permissive) in [(false, false), (true, false), (true, true)] {
        let one = run(1, shaded, permissive);
        for (job, report) in one[..8].chunks(4).enumerate() {
            let report = SimplificationReport::from_bytes(bytemuck::cast_slice(report)).unwrap();
            assert!(
                report.usable() && report.rounds > 1,
                "job {job}: {report:?}"
            );
            assert!(report.triangles < corners / 6, "job {job}: {report:?}");
        }
        for lanes in [3, 64, 128, 256] {
            let other = run(lanes, shaded, permissive);
            assert!(
                other == one,
                "{lanes} lanes, shaded {shaded}, permissive {permissive}"
            );
        }
        results.push(one);
    }
    assert!(results[0] != results[1] && results[1] != results[2]);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn attribute_weights_are_checked() {
    let (device, _) = super::testing::device();
    let values = super::storage(&device, "values", 4);
    let check = |weights: &[f32]| {
        VertexAttributes {
            values: &values,
            weights,
        }
        .check()
    };
    assert_eq!(check(&[0., 1., 1e30]), Ok(()));
    assert_eq!(check(&[1.; 16]), Ok(()));
    for bad in [&[1.; 17][..], &[-0.5], &[f32::NAN], &[f32::INFINITY]] {
        assert_eq!(check(bad), Err(SetupError::InvalidAttributeWeights));
    }
}

#[test]
fn overlapping_and_overlong_jobs_are_refused() {
    let job = |first_index, index_count| SimplificationJob {
        first_index,
        index_count,
        vertices: 4,
        goal: 0,
        max_error: 0.,
        permissive: false,
    };
    assert_eq!(check_ranges(&[job(6, 6), job(0, 6)], 12), Ok(()));
    assert_eq!(check_ranges(&[job(3, 0), job(0, 6)], 6), Ok(()));
    // Check the per-job limit of 2^22 indices.
    assert_eq!(check_ranges(&[job(0, 4_194_304)], 5_000_000), Ok(()));
    assert_eq!(
        check_ranges(&[job(0, 4_194_305)], 5_000_000),
        Err(SetupError::Limit {
            resource: "indices per job",
            needed: 4_194_305,
            limit: 4_194_304,
        })
    );
    assert_eq!(
        check_ranges(&[job(3, 6), job(0, 6)], 12),
        Err(SetupError::OverlappingJobs)
    );
    assert_eq!(
        check_ranges(&[job(6, 9)], 12),
        Err(SetupError::TooShort {
            resource: "indices",
            needed: 60,
            available: 48
        })
    );
}
