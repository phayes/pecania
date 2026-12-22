//! A batch of simplification jobs, one workgroup per job and round.
use super::{
    DEFAULT_LANES, Input, Kernel, ReportPass, ReportReadback, Runtime, SetupError, input, params,
};
use crate::workgroup::{SimplificationJob, SimplificationReport};

// One `SimplifyJob` in the shader.
pub(super) type JobRow = [u32; 8];
// The shader's `MAX_CORNERS`.
const MAX_INDICES: u64 = 1 << 22;
// These match `workspace_words` and `workspace_claims` in the shader.
const STATE_WORDS: u64 = 10;
const WORDS_PER_CORNER: u64 = 10;
const WORDS_PER_VERTEX: u64 = 23;
const CLAIMS_PER_VERTEX: u64 = 2;

/// The triangles to simplify. All three buffers need STORAGE usage.
#[derive(Clone, Copy, Debug)]
pub struct SimplificationInput<'a> {
    /// Four f32 per vertex. The fourth is ignored.
    pub positions: &'a wgpu::Buffer,
    /// Two u32 per vertex. The first names the position: give two vertices the
    /// same number exactly when their positions are equal, such as on both
    /// sides of a UV seam. The second is 1 to keep the vertex in place, or 0.
    /// A lock also holds the other vertices at that position in the same job.
    pub tags: &'a wgpu::Buffer,
    /// Three u32 per triangle. The simplified indices replace these.
    pub indices: &'a wgpu::Buffer,
}

/// Prepared simplification jobs. Each [`Self::encode`] starts from the indices
/// that are in the buffer at that time, so restore them before running again.
#[derive(Debug)]
#[must_use = "encode the pass to simplify the indices"]
pub struct SimplificationPass {
    start: ReportPass<SimplificationReport>,
    advance: ReportPass<SimplificationReport>,
    finish: ReportPass<SimplificationReport>,
    rounds: u32,
}

impl Runtime {
    /// Prepares jobs that reduce triangle counts by merging vertices along
    /// edges. The result uses a subset of the original vertices, so only the
    /// index list changes.
    ///
    /// A round removes many vertices at once. Halving a surface usually takes
    /// fewer than ten rounds. A job that finishes early does nothing in the
    /// rounds that remain.
    ///
    /// Jobs may share vertices, but not indices. Lock every vertex along a
    /// border between two jobs, on both sides, so that the results still fit
    /// together.
    pub fn simplify(
        &self,
        source: SimplificationInput<'_>,
        jobs: &[SimplificationJob],
        max_rounds: u32,
    ) -> Result<SimplificationPass, SetupError> {
        self.simplify_with_lanes(source, jobs, max_rounds, DEFAULT_LANES)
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

        // Give each job its own part of the temporary buffers.
        let (mut words, mut claims) = (0u64, 0u64);
        let mut rows: Vec<JobRow> = Vec::with_capacity(jobs.len().max(1));
        for job in jobs {
            let vertices = job.vertices.min(job.index_count);
            rows.push([
                job.first_index,
                job.index_count,
                vertices,
                job.goal,
                job.max_error.to_bits(),
                words as u32,
                claims as u32,
                0,
            ]);
            let (more_words, more_claims) = job_words(job);
            words += more_words;
            claims += more_claims;
        }
        let limit = super::storage_limit(&device.limits());
        super::require("simplification words", 4 * words, limit)?;
        super::require("simplification claims", 4 * claims, limit)?;
        // An empty batch still needs something to bind.
        rows.resize(rows.len().max(1), [0; 8]);

        let table = params(device, rows.as_flattened());
        let words = super::storage(device, "simplification words", 4 * words.max(1));
        let claims = super::storage(device, "simplification claims", 4 * claims.max(1));
        let count = jobs.len() as u32;
        let groups = u64::from(count);
        let kernel = |stage| self.0.pipeline(stage, lanes);
        let table = input("simplification jobs", &table);
        let list = Input::bound("indices", source.indices, 4);
        let words = input("simplification words", &words);
        let claims = input("simplification claims", &claims);
        let start = kernel(Kernel::SimplifyStart)?.bind_rows(
            count,
            groups,
            [
                table,
                Input::bound("positions", source.positions, 16),
                Input::bound("vertex tags", source.tags, 8),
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

/// The temporary words and atomic words that a job needs.
pub(super) fn job_words(job: &SimplificationJob) -> (u64, u64) {
    let vertices = u64::from(job.vertices.min(job.index_count));
    let corners = u64::from(job.index_count);
    (
        STATE_WORDS + WORDS_PER_CORNER * corners + WORDS_PER_VERTEX * vertices,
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
    /// Records every round. The indices are complete once the commands finish.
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

// A bumpy sheet with a seam down the middle, once free and once with one side
// locked. Rounding must not depend on how the work is split between lanes.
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
    let jobs = [0, corners].map(|first_index| SimplificationJob {
        first_index,
        index_count: corners,
        vertices,
        goal: corners / 12,
        max_error: f32::INFINITY,
    });

    let runtime = Runtime::new(&device);
    let run = |lanes| {
        let indices = buffer(bytemuck::cast_slice(&list));
        let source = SimplificationInput {
            positions: &points,
            tags: &tags,
            indices: &indices,
        };
        let pass = runtime
            .simplify_with_lanes(source, &jobs, 24, lanes)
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
    let one = run(1);
    for (job, report) in one[..8].chunks(4).enumerate() {
        let report = SimplificationReport::from_bytes(bytemuck::cast_slice(report)).unwrap();
        assert!(
            report.usable() && report.rounds > 1,
            "job {job}: {report:?}"
        );
        assert!(report.triangles < corners / 6, "job {job}: {report:?}");
    }
    for lanes in [3, 64, 128, 256] {
        assert!(run(lanes) == one, "{lanes} lanes");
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
    };
    assert_eq!(check_ranges(&[job(6, 6), job(0, 6)], 12), Ok(()));
    assert_eq!(check_ranges(&[job(3, 0), job(0, 6)], 6), Ok(()));
    // The most that fits is 2^22 indices.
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
