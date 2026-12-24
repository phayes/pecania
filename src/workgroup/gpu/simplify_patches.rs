//! Reduce the triangle count of one large mesh by simplifying nearby groups of triangles in parallel.
use super::{
    DevicePass, Input, Kernel, ReportReadback, Runtime, SetupError,
    device::{Record, grid, plan_limits, plan_words},
    input, require,
    simplify::{CheckedAttributes, JobTable, SimplificationInput, SimplificationPass, Workspace},
    storage, storage_limit,
};
use crate::workgroup::{SimplificationJob, SimplificationReport};
use nibe_gpu::plan::{SortKey, SortLayout, SortOptions, SortPlan};

/// Controls patch size and how many patches can run at once.
#[derive(Clone, Copy, Debug)]
struct Tuning {
    /// Maximum triangles per patch. Larger patches usually lock fewer vertices
    /// along boundaries but take longer. Only this setting changes the result.
    patch_faces: u32,
    /// Byte limit for the batch's `words` buffer. Later batches reuse it.
    workspace: u64,
    /// Maximum number of lanes per workgroup.
    lanes: u32,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            patch_faces: 1024,
            // A 128 MiB workspace fits about 330 full patches without vertex attributes.
            workspace: 128 << 20,
            lanes: 256,
        }
    }
}

// Keep these values in sync with the shader constants in `simplification::patches`.
const STATE_WORDS: u32 = 16;
const BORDER_RESET: u32 = 0;
const BORDER_CHECK: u32 = 1;
const BORDER_BEGIN: u32 = 2;
const BORDER_CLEAR: u32 = 3;
const BORDER_MARK: u32 = 4;
const BORDER_TAG: u32 = 5;
const PATCH_MEASURE: u32 = 0;
const PATCH_COMBINE: u32 = 1;
const PATCH_KEYS: u32 = 2;
const PATCH_INDICES: u32 = 3;
const PATCH_GATHER: u32 = 4;
const PATCH_WRITE: u32 = 5;
const PATCH_PACK: u32 = 6;
const PATCH_JOBS: u32 = 0;
const PATCH_TOTAL: u32 = 1;
const PATCH_FOLD: u32 = 2;
const PATCH_REPORT: u32 = 3;

/// A prepared operation that simplifies one index range in place.
/// Restore the original indices before repeating it with [`Self::encode`].
#[derive(Debug)]
#[must_use = "encode the pass to simplify the indices"]
pub struct PatchSimplification {
    device: wgpu::Device,
    steps: Vec<Step>,
    batches: Vec<SimplificationPass>,
    report: wgpu::Buffer,
}

#[derive(Debug)]
enum Step {
    Device(DevicePass),
    /// Run the simplifier for the batch at this index.
    Batch(usize),
}

impl Runtime {
    /// Prepares one mesh for parallel simplification. For meshes with about 5,000
    /// triangles or more, this can be faster than [`Self::simplify`].
    ///
    /// Each pass groups nearby triangles into patches of up to 1,024 triangles.
    /// Shared positions stay fixed so adjacent patches fit together. Boundaries
    /// shift between passes, but small meshes and very low goals can still leave
    /// more triangles than requested.
    ///
    /// Use the same inputs as for [`Self::simplify`], with these differences.
    ///
    /// - Each vertex index and the first word of each tag must be below the
    ///   vertex count of both `positions` and `tags`. The pass ignores `job.vertices`.
    /// - Each pass gets `max_rounds` rounds. A reduction uses at least two passes.
    ///   An already met goal still runs one pass and can reorder the triangles.
    /// - The reported error sums the largest patch error in each pass and is
    ///   usually higher than for a single job.
    ///
    /// Without attributes, budget about 400 bytes per triangle for the main
    /// workspace, rounded up to full patches and capped at 128 MiB. Attributes
    /// increase the space per patch. Separate buffers use about 24 bytes per
    /// triangle slot in a batch, 24 per input triangle and 20 per vertex.
    ///
    /// Check [`SimplificationReport::usable`] before reading the result. The
    /// first `3 * report.triangles` indices at `job.first_index` group nearby
    /// triangles together. Ignore the rest of the range. A resource failure
    /// can leave the indices partially updated.
    pub fn simplify_in_patches(
        &self,
        source: SimplificationInput<'_>,
        job: SimplificationJob,
        max_rounds: u32,
    ) -> Result<PatchSimplification, SetupError> {
        self.simplify_in_patches_with(source, job, max_rounds, Tuning::default())
    }

    fn simplify_in_patches_with(
        &self,
        source: SimplificationInput<'_>,
        job: SimplificationJob,
        max_rounds: u32,
        tuning: Tuning,
    ) -> Result<PatchSimplification, SetupError> {
        let patch_faces = tuning.patch_faces;
        let device = &self.0.device;
        let limits = device.limits();
        let limit = storage_limit(&limits);
        let end = 4 * (u64::from(job.first_index) + u64::from(job.index_count));
        Input::check(
            &[
                Input::bound("indices", source.indices, end.max(4)),
                Input::bound("positions", source.positions, 16),
                Input::bound("vertex tags", source.tags, 8),
            ],
            None,
            &limits,
        )?;
        let faces = job.index_count / 3;
        let patches = faces.div_ceil(patch_faces).max(1);
        let vertices = (source.positions.size() / 16).min(source.tags.size() / 8);
        let mark_bytes = 12 * vertices + 4;
        require("vertex marks", mark_bytes, limit)?;
        let vertices = vertices as u32;

        // Size each slot for a full patch so later batches can reuse the same buffers.
        let attributes = CheckedAttributes::new(device, source.attributes)?;
        let patch = SimplificationJob {
            index_count: 3 * patch_faces,
            vertices: 3 * patch_faces,
            ..job
        };
        let one = JobTable::new(&[patch], attributes.weights);
        let room = tuning.workspace.min(limit);
        let batch = u32::try_from(room / (4 * one.words))
            .unwrap_or(u32::MAX)
            .min(limits.max_compute_workgroups_per_dimension)
            .min(patches);
        require("simplification words", 4 * one.words, room)?;
        let table = JobTable::new(&vec![patch; batch as usize], attributes.weights);
        let words = storage(device, "simplification words", 4 * table.words);
        let claims = storage(device, "simplification claims", 4 * table.claims);
        let workspace = Workspace {
            words: &words,
            claims: &claims,
        };

        // The GPU sets each patch's index range after sorting the triangles.
        let pinned = storage(device, "patch tags", 8 * u64::from(vertices));
        let stages = [
            Kernel::SimplifyStart,
            Kernel::SimplifyAdvance,
            Kernel::SimplifyFinish,
        ];
        let wide = if batch <= 16 { 256 } else { 128 };
        let patch_lanes = self.0.lanes_up_to(wide.min(tuning.lanes), &stages);
        let row_bytes = size_of_val(table.rows.as_slice()) as u64;
        let mut batches = Vec::new();
        let mut tables = Vec::new();
        for first in (0..patches).step_by(batch as usize) {
            let count = batch.min(patches - first);
            let rows = super::params(device, table.rows.as_flattened());
            require("simplification jobs", row_bytes, limit)?;
            let source = SimplificationInput {
                tags: &pinned,
                ..source
            };
            let pass = self.bind_jobs(
                source,
                &attributes,
                &rows,
                count,
                workspace,
                max_rounds,
                patch_lanes,
            )?;
            batches.push(pass);
            tables.push((rows, first, count));
        }

        // After the header and patch counts, reserve one key and one index per triangle.
        // The boxes, sort workspace and temporary triangle copy reuse the remaining space.
        let kernels = [Kernel::PatchSort, Kernel::PatchBorders, Kernel::PatchJobs];
        let lanes = self.0.lanes_up_to(tuning.lanes, &kernels);
        let keys = STATE_WORDS + patches;
        let copy = keys + 2 * faces;
        let sort = |bits| {
            let options = SortOptions {
                keys: &[SortKey { offset: keys, bits }],
                layout: SortLayout::Arena {
                    indices: keys + faces,
                    workspace: copy,
                },
                limits: plan_limits(&limits, lanes),
                ..Default::default()
            };
            SortPlan::new(faces, lanes, options).map_err(SetupError::Plan)
        };
        let (by_position, by_removal) = (sort(32)?, sort(1)?);
        let state_bytes = by_position
            .index_binding_bytes()
            .max(4 * (u64::from(copy) + 3 * u64::from(faces)))
            .max(4 * (u64::from(copy) + 6 * u64::from(faces.div_ceil(lanes).max(1))));
        require("patch state", state_bytes, limit)?;
        let state = storage(device, "patch state", state_bytes);
        let marks = storage(device, "vertex marks", mark_bytes);
        let report = storage(device, "report", SimplificationReport::BYTES as u64);

        // Pack each uniform record in the field order of the shader's `PatchStep`.
        let base = |plan: &SortPlan| {
            let mut words = [0u32; 24];
            if let Some(step) = plan.dispatches().first() {
                words[..12].copy_from_slice(&plan_words(plan.parameters(), step));
            }
            words[16..19].copy_from_slice(&[job.index_count, job.first_index, patch_faces]);
            words[20..24].copy_from_slice(&[patches, job.goal, job.max_error.to_bits(), copy]);
            words
        };
        let (moving, packing) = (base(&by_position), base(&by_removal));
        let act = |mut words: [u32; 24], action, workgroups| -> Record<24> {
            words[15] = action;
            (words, workgroups)
        };
        let each = |items| grid(&limits, lanes, items);
        let once = [1; 3];

        let sort_pass = |steps: &[Record<24>]| {
            let inputs = [
                input("positions", source.positions),
                input("indices", source.indices),
                input("patch state", &state),
            ];
            DevicePass::from_records(&self.0, Kernel::PatchSort, lanes, steps, inputs)
        };
        let border_pass = |steps: &[Record<24>]| {
            let inputs = [
                input("simplification jobs", &tables[0].0),
                input("positions", source.positions),
                input("vertex tags", source.tags),
                input("vertex attributes", attributes.values()),
                input("indices", source.indices),
                input("vertex marks", &marks),
                input("patch tags", &pinned),
                input("patch state", &state),
            ];
            DevicePass::from_records(&self.0, Kernel::PatchBorders, lanes, steps, inputs)
        };
        let job_pass = |batch: usize, steps: &[Record<24>]| {
            let inputs = [
                input("patch state", &state),
                input("simplification jobs", &tables[batch].0),
                input("patch reports", batches[batch].reports()),
                input("report", &report),
            ];
            DevicePass::from_records(&self.0, Kernel::PatchJobs, lanes, steps, inputs)
        };
        // Both sorts move surviving triangles to the front of the index range.
        let arrange = |plan: &SortPlan, words: [u32; 24], key_action| {
            let mut steps = vec![act(words, key_action, each(faces))];
            for step in plan.dispatches() {
                let mut words = words;
                words[..12].copy_from_slice(&plan_words(plan.parameters(), step));
                steps.push(act(words, PATCH_INDICES, step.workgroups));
            }
            steps.push(act(words, PATCH_GATHER, each(faces)));
            steps.push(act(words, PATCH_WRITE, each(faces)));
            sort_pass(&steps)
        };

        let mut steps = vec![
            Step::Device(border_pass(&[
                act(moving, BORDER_RESET, each(vertices)),
                act(moving, BORDER_CHECK, each(faces)),
                act(moving, BORDER_BEGIN, each(patches)),
            ])?),
            Step::Device(sort_pass(&[
                act(moving, PATCH_MEASURE, each(faces)),
                act(moving, PATCH_COMBINE, once),
            ])?),
        ];
        for (pass, goal) in pass_goals(faces, job.goal).into_iter().enumerate() {
            let mut words = moving;
            words[12..15].copy_from_slice(&shift(pass));
            words[21] = goal;
            steps.push(Step::Device(arrange(&by_position, words, PATCH_KEYS)?));
            steps.push(Step::Device(border_pass(&[
                act(words, BORDER_CLEAR, each(vertices)),
                act(words, BORDER_MARK, each(faces)),
                act(words, BORDER_TAG, each(vertices)),
            ])?));
            for (i, &(_, first, count)) in tables.iter().enumerate() {
                words[19..21].copy_from_slice(&[first, count]);
                let share = job_pass(i, &[act(words, PATCH_JOBS, each(count))])?;
                let total = job_pass(i, &[act(words, PATCH_TOTAL, once)])?;
                steps.extend([Step::Device(share), Step::Batch(i), Step::Device(total)]);
            }
            steps.push(Step::Device(job_pass(0, &[act(words, PATCH_FOLD, once)])?));
        }
        steps.push(Step::Device(arrange(&by_removal, packing, PATCH_PACK)?));
        let finish = act(packing, PATCH_REPORT, once);
        steps.push(Step::Device(job_pass(0, &[finish])?));

        Ok(PatchSimplification {
            device: device.clone(),
            steps,
            batches,
            report,
        })
    }
}

/// Returns one triangle target per pass. Aim to keep the same fraction each time,
/// at least half before rounding. For a zero goal, plan for one triangle and
/// set the last target to zero.
fn pass_goals(faces: u32, goal: u32) -> Vec<u32> {
    if goal >= faces {
        return vec![goal];
    }
    let ratio = f64::from(goal.max(1)) / f64::from(faces);
    let passes = (-ratio.log2()).ceil().max(2.) as u32;
    (1..=passes)
        .map(|pass| {
            if pass == passes {
                return goal;
            }
            let share = ratio.powf(f64::from(pass) / f64::from(passes));
            (f64::from(faces) * share).ceil() as u32
        })
        .collect()
}

/// Returns three fractional grid offsets as float bits to vary patch boundaries between passes.
fn shift(pass: usize) -> [u32; 3] {
    [0.819_172_5, 0.671_043_6, 0.549_700_5].map(|step: f32| (pass as f32 * step).fract().to_bits())
}

impl PatchSimplification {
    /// Records all passes in `encoder`. Wait for execution to finish before
    /// reading the updated indices.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        for step in &self.steps {
            match step {
                Step::Device(pass) => pass.encode(encoder),
                Step::Batch(i) => self.batches[*i].encode(encoder),
            }
        }
    }

    /// Returns the GPU buffer holding one [`SimplificationReport`] for the entire mesh.
    pub fn reports(&self) -> &wgpu::Buffer {
        &self.report
    }

    /// Prepares to copy the report to the CPU. Record the copy after [`Self::encode`].
    pub fn prepare_readback(&self) -> Result<ReportReadback<SimplificationReport>, SetupError> {
        ReportReadback::for_rows(&self.device, &self.report, 1)
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{Gpu, device, device_with, read, upload};
    use super::*;
    use crate::workgroup::{SimplificationStop, gpu::VertexAttributes};
    use std::collections::{HashMap, HashSet};

    #[derive(Clone)]
    struct Mesh {
        points: Vec<[f32; 4]>,
        tags: Vec<[u32; 2]>,
        indices: Vec<u32>,
    }

    impl Mesh {
        /// Builds a closed, bumpy ring with `4 * across * across` triangles.
        /// A seam duplicates the first row of vertices but keeps their position IDs.
        fn ring(across: u32, seam: bool) -> Self {
            use std::f32::consts::TAU;
            let around = 2 * across;
            let rows = around + u32::from(seam);
            let mut points = Vec::new();
            let mut tags = Vec::new();
            for i in 0..rows {
                for j in 0..across {
                    let [a, b] =
                        [(i % around, around), (j, across)].map(|(k, n)| TAU * k as f32 / n as f32);
                    let tube = 0.4 + 0.02 * (7. * a).sin() * (4. * b).cos();
                    let out = 1. + tube * b.cos();
                    points.push([out * a.cos(), out * a.sin(), tube * b.sin(), 0.]);
                    tags.push([i % around * across + j, 0]);
                }
            }
            let at = |i: u32, j: u32| i % rows * across + j % across;
            let indices = (0..around * across)
                .flat_map(|q| {
                    let (i, j) = (q / across, q % across);
                    let [a, b, c, d] = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
                    [a, b, c, a, c, d]
                })
                .collect();
            Self {
                points,
                tags,
                indices,
            }
        }

        fn volume(&self, indices: &[u32]) -> f64 {
            let corner = |v: u32| self.points[v as usize].map(f64::from);
            indices
                .chunks(3)
                .map(|t| {
                    let [a, b, c] = [corner(t[0]), corner(t[1]), corner(t[2])];
                    (a[0] * (b[1] * c[2] - b[2] * c[1])
                        + a[1] * (b[2] * c[0] - b[0] * c[2])
                        + a[2] * (b[0] * c[1] - b[1] * c[0]))
                        / 6.
                })
                .sum()
        }

        /// Checks that triangles traverse each edge equally often in both directions, even at a seam.
        fn assert_closed(&self, indices: &[u32], context: &str) {
            let mut edges = HashMap::<[u32; 2], i32>::new();
            for t in indices.chunks(3) {
                let [a, b, c] = [0, 1, 2].map(|k| self.tags[t[k] as usize][0]);
                assert!(a != b && b != c && c != a, "collapsed triangle, {context}");
                for [from, to] in [[a, b], [b, c], [c, a]] {
                    *edges.entry([from.min(to), from.max(to)]).or_default() +=
                        if from < to { 1 } else { -1 };
                }
            }
            let open = edges.values().filter(|&&sides| sides != 0).count();
            assert_eq!(open, 0, "open edges, {context}");
        }

        fn faces(&self) -> u32 {
            self.indices.len() as u32 / 3
        }

        fn job(&self, goal: u32) -> SimplificationJob {
            SimplificationJob {
                first_index: 0,
                index_count: self.indices.len() as u32,
                vertices: self.points.len() as u32,
                goal,
                max_error: f32::INFINITY,
                permissive: false,
            }
        }

        fn run(
            &self,
            gpu: &Gpu,
            job: SimplificationJob,
            tuning: Tuning,
            attributes: Option<VertexAttributes<'_>>,
        ) -> (SimplificationReport, Vec<u32>) {
            self.run_rounds(gpu, job, 32, tuning, attributes)
        }

        fn run_rounds(
            &self,
            gpu: &Gpu,
            job: SimplificationJob,
            max_rounds: u32,
            tuning: Tuning,
            attributes: Option<VertexAttributes<'_>>,
        ) -> (SimplificationReport, Vec<u32>) {
            let indices = upload(gpu, &self.indices);
            let source = SimplificationInput {
                positions: &upload(gpu, &self.points),
                tags: &upload(gpu, &self.tags),
                indices: &indices,
                attributes,
            };
            let pass = Runtime::new(&gpu.0)
                .simplify_in_patches_with(source, job, max_rounds, tuning)
                .unwrap();
            let mut encoder = gpu.0.create_command_encoder(&Default::default());
            pass.encode(&mut encoder);
            let [report, indices] = read(gpu, encoder, [pass.reports(), &indices]);
            (
                SimplificationReport::from_bytes(&report).unwrap(),
                bytemuck::pod_collect_to_vec(&indices),
            )
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn patches_leave_no_cracks_and_keep_the_shape() {
        let gpu = device();
        for (across, seam, share) in [(60, false, 4), (60, true, 4), (71, false, 40)] {
            let mesh = Mesh::ring(across, seam);
            let goal = mesh.faces() / share;
            let (report, out) = mesh.run(&gpu, mesh.job(goal), Tuning::default(), None);
            let context = format!("{across} across, seam {seam}: {report:?}");
            assert_eq!(report.stop, SimplificationStop::Reached, "{context}");
            assert!(report.triangles <= goal, "{context}");
            assert!(report.triangles > goal * 9 / 10, "{context}");

            let kept = &out[..3 * report.triangles as usize];
            mesh.assert_closed(kept, &context);
            let (before, after) = (mesh.volume(&mesh.indices), mesh.volume(kept));
            let change = (after / before - 1.).abs();
            assert!(
                change < 0.01 * f64::from(share) / 4.,
                "volume {change}, {context}"
            );
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn batches_and_lane_counts_do_not_change_the_result() {
        let gpu = device();
        let mesh = Mesh::ring(40, true);
        let values: Vec<f32> = (0..mesh.points.len())
            .map(|v| (v % 7) as f32 * 0.1)
            .collect();
        let values = upload(&gpu, &values);
        let attributes = Some(VertexAttributes {
            values: &values,
            weights: &[0.02],
        });
        let tuning = |lanes, workspace| Tuning {
            patch_faces: 500,
            workspace,
            lanes,
        };
        let job = mesh.job(mesh.faces() / 3);
        let first = mesh.run(&gpu, job, tuning(256, u64::MAX), attributes);
        assert!(first.0.usable() && first.0.triangles < mesh.faces() / 2);
        let plain = mesh.run(&gpu, job, tuning(256, u64::MAX), None);
        assert!(plain != first, "attributes must matter");

        // The 1 MiB limit fits three patches per batch, forcing five batches for 13 patches.
        for (lanes, workspace) in [(64, u64::MAX), (128, u64::MAX), (256, 1 << 20)] {
            let other = mesh.run(&gpu, job, tuning(lanes, workspace), attributes);
            assert!(other == first, "{lanes} lanes, {workspace} bytes");
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn patches_respect_locks_ranges_and_the_error_limit() {
        let gpu = device();
        let mut mesh = Mesh::ring(40, false);
        let faces = mesh.faces();

        // Lock every 16th vertex and guard both ends of the index range against stray writes.
        let locked: Vec<u32> = (0..mesh.points.len() as u32).step_by(16).collect();
        for &v in &locked {
            mesh.tags[v as usize][1] = 1;
        }
        let original = mesh.indices.clone();
        let guard = [u32::MAX; 5];
        mesh.indices = [&guard[..], &original, &guard].concat();
        let job = SimplificationJob {
            first_index: 5,
            index_count: 3 * faces,
            ..mesh.job(faces / 4)
        };
        let (report, out) = mesh.run(&gpu, job, Tuning::default(), None);
        assert_eq!(report.stop, SimplificationStop::Reached);
        let (kept, rest) = out[5..].split_at(3 * report.triangles as usize);
        assert!(out[..5] == guard && rest[rest.len() - 5..] == guard);
        mesh.assert_closed(kept, "locked vertices");
        let used: HashSet<_> = kept.iter().collect();
        assert!(locked.iter().all(|v| used.contains(v)));

        // The error limit applies across all passes and should stop this mesh above its goal.
        let limited = SimplificationJob {
            max_error: 0.004,
            ..job
        };
        let (report, _) = mesh.run(&gpu, limited, Tuning::default(), None);
        assert_eq!(report.stop, SimplificationStop::Constrained);
        assert!(report.error > 0. && report.error <= 0.004, "{report:?}");
        assert!(report.triangles > faces / 4 && report.triangles < faces);

        // With one round per pass, the mesh shrinks but stays above the target.
        let (report, out) = mesh.run_rounds(&gpu, job, 1, Tuning::default(), None);
        assert_eq!(report.stop, SimplificationStop::Budget);
        assert_eq!(report.rounds, 2);
        assert!(report.triangles > faces / 4 && report.triangles < faces);
        mesh.assert_closed(&out[5..][..3 * report.triangles as usize], "few rounds");
    }

    // Limit each axis to eight workgroups to force the grid to span multiple rows.
    #[test]
    #[ignore = "requires a GPU adapter"]
    fn narrow_dispatches_do_not_change_the_result() {
        let limits = wgpu::Limits {
            max_compute_workgroups_per_dimension: 8,
            ..Default::default()
        };
        let mesh = Mesh::ring(60, true);
        let job = mesh.job(mesh.faces() / 4);
        let wide = mesh.run(&device(), job, Tuning::default(), None);
        let narrow = mesh.run(&device_with(limits), job, Tuning::default(), None);
        assert_eq!(wide.0.stop, SimplificationStop::Reached);
        assert!(wide == narrow);
    }

    // Only the triangle [5, 5, 5] uses the locked copy of the center vertex.
    // Removing that triangle must leave the center fixed in the next pass.
    #[test]
    #[ignore = "requires a GPU adapter"]
    fn a_position_stays_locked_after_its_locked_vertex_is_gone() {
        let gpu = device();
        let mut mesh = Mesh {
            points: vec![
                [0., 0., 0., 0.],
                [1., 0., 0., 0.],
                [0., 1., 0., 0.],
                [-1., 0., 0., 0.],
                [0., -1., 0., 0.],
                [0., 0., 0., 0.],
            ],
            tags: vec![[0, 0], [1, 1], [2, 1], [3, 1], [4, 1], [0, 1]],
            indices: vec![0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 1, 5, 5, 5],
        };
        let (locked, _) = mesh.run(&gpu, mesh.job(2), Tuning::default(), None);
        assert_eq!(locked.stop, SimplificationStop::Constrained);
        assert_eq!(locked.triangles, 4);

        // Unlocking the center lets it merge with a corner, leaving two triangles.
        mesh.tags[5][1] = 0;
        let (free, _) = mesh.run(&gpu, mesh.job(2), Tuning::default(), None);
        assert_eq!(free.stop, SimplificationStop::Reached);
        assert_eq!(free.triangles, 2);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn refused_and_trivial_meshes_keep_their_triangles() {
        let gpu = device();
        let mesh = Mesh::ring(24, false);
        let job = mesh.job(mesh.faces() / 4);
        let middle = mesh.indices.len() / 2;
        let refuse = |mesh: &Mesh, job, attributes, reason: &str| {
            let (report, out) = mesh.run(&gpu, job, Tuning::default(), attributes);
            assert_eq!(report.stop, SimplificationStop::BadInput, "{reason}");
            assert_eq!(report.triangles, 0, "{reason}");
            assert!(out == mesh.indices, "{reason} changed the indices");
        };
        let change = |edit: &dyn Fn(&mut Mesh)| {
            let mut mesh = mesh.clone();
            edit(&mut mesh);
            mesh
        };
        let vertices = mesh.points.len() as u32;
        let bad = change(&|m| m.indices[middle] = vertices);
        refuse(&bad, job, None, "index out of range");
        let bad = change(&|m| m.tags[9][0] = vertices);
        refuse(&bad, job, None, "position number out of range");
        let bad = change(&|m| m.points[9][1] = f32::NAN);
        refuse(&bad, job, None, "position not finite");
        for max_error in [-1., f32::NAN] {
            refuse(
                &mesh,
                SimplificationJob { max_error, ..job },
                None,
                "error limit",
            );
        }
        let index_count = job.index_count - 1;
        refuse(
            &mesh,
            SimplificationJob { index_count, ..job },
            None,
            "partial triangle",
        );
        let short = upload(&gpu, &[0f32; 8]);
        let attributes = Some(VertexAttributes {
            values: &short,
            weights: &[1.],
        });
        refuse(&mesh, job, attributes, "missing attributes");

        // Even when the goal is already met, the sort can reorder the original triangles.
        let (report, out) = mesh.run(&gpu, mesh.job(mesh.faces()), Tuning::default(), None);
        assert_eq!(report.stop, SimplificationStop::Reached);
        assert_eq!((report.triangles, report.error), (mesh.faces(), 0.));
        let sorted = |indices: &[u32]| {
            let mut faces: Vec<_> = indices.chunks(3).map(<[u32]>::to_vec).collect();
            faces.sort_unstable();
            faces
        };
        assert!(out != mesh.indices && sorted(&out) == sorted(&mesh.indices));

        let empty = SimplificationJob {
            index_count: 0,
            ..job
        };
        let (report, out) = mesh.run(&gpu, empty, Tuning::default(), None);
        assert_eq!(
            (report.stop, report.triangles),
            (SimplificationStop::Reached, 0)
        );
        assert!(out == mesh.indices);
    }

    #[test]
    fn each_pass_keeps_at_least_half() {
        assert_eq!(pass_goals(1000, 250), [500, 250]);
        assert_eq!(pass_goals(1000, 900), [949, 900]);
        assert_eq!(pass_goals(1000, 1000), [1000]);
        assert_eq!(pass_goals(0, 0), [0]);
        let goals = pass_goals(1_000_000, 0);
        assert_eq!((goals.len(), goals.last()), (20, Some(&0)));
        for (faces, goal) in [(1_000_000, 1000), (99_856, 24_964), (7, 1)] {
            let goals = pass_goals(faces, goal);
            assert_eq!(goals.last(), Some(&goal));
            let mut before = faces;
            for next in goals {
                assert!(2 * next >= before && next < before, "{before} to {next}");
                before = next;
            }
        }
    }

    // Moving the boundaries gives earlier border vertices a chance to simplify.
    #[test]
    fn cuts_move_between_any_two_passes() {
        let shifts: Vec<[f32; 3]> = (0..20)
            .map(|pass| shift(pass).map(f32::from_bits))
            .collect();
        for (i, a) in shifts.iter().enumerate() {
            assert!(a.iter().all(|x| (0. ..1.).contains(x)), "{a:?}");
            for b in &shifts[..i] {
                let apart = (0..3).any(|axis| (a[axis] - b[axis]).abs() > 0.1);
                assert!(apart, "{a:?} and {b:?}");
            }
        }
    }
}
