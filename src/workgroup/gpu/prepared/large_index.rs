//! Split a large mesh across workgroups to build or update its search tree.
use super::super::{
    Defaults, DevicePass, Input, Kernel, SetupError,
    device::{Record, grid, plan_limits},
    require,
};
use super::node_count;
use nibe_gpu::plan::{Dispatch, SortKey, SortLayout, SortOptions, SortPlan};

// The shader reads these values as `SORT_MEASURE` through `SORT_FINISH` in `spatial::prepare`.
const MEASURE: u32 = 0;
const COMBINE: u32 = 1;
const KEYS: u32 = 2;
const INDICES: u32 = 3;
const PLACE: u32 = 4;
const FINISH: u32 = 5;

// Keep the final level marker and the number of words per node in sync with `spatial::prepare`.
const FIT_FINISH: u32 = 64;
const NODE_WORDS: u32 = 16;

/// Identifies a mesh and the space reserved for its tree in the batch.
#[derive(Clone, Copy, Debug)]
pub(super) struct LargeMesh {
    pub mesh: u32,
    /// Starting row in the item, branch and node buffers.
    pub first: u32,
    /// Number of triangle slots reserved for this mesh. Must be at least two.
    pub capacity: u32,
}

/// Buffers shared by both ways of building a tree, with separate rows for each mesh.
#[derive(Clone, Copy)]
pub(super) struct TreeBuffers<'a> {
    pub items: Input<'a>,
    pub sorted: Input<'a>,
    pub branches: Input<'a>,
    pub nodes: Input<'a>,
    pub descriptors: Input<'a>,
}

/// Returns three passes to sort triangle boxes, build branches and fit boxes to them.
/// Run them in order after gathering. Subsequent batch passes skip these trees.
pub(super) fn build_large_indexes(
    defaults: &Defaults,
    meshes: &[LargeMesh],
    buffers: TreeBuffers<'_>,
) -> Result<[DevicePass; 3], SetupError> {
    let kernels = [Kernel::SortDevice, Kernel::PlanDevice, Kernel::FitDevice];
    let lanes = defaults.lanes_up_to(256, &kernels);
    let limits = defaults.device.limits();
    let TreeBuffers {
        items,
        sorted,
        branches,
        nodes,
        descriptors,
    } = buffers;

    let mut sort = Vec::new();
    let mut plan = Vec::new();
    let mut fit = Vec::new();
    for &mesh in meshes {
        let all = grid(&limits, lanes, mesh.capacity);
        sort.extend(sort_steps(&limits, lanes, mesh)?);
        plan.push(([mesh.mesh, 0, 0, 0], all));

        // When keys tie, the sorted position breaks the tie. Only the bits
        // needed to represent the largest position can produce levels below 32.
        let tied = u32::BITS - (mesh.capacity - 1).leading_zeros();
        let levels = (0..tied).chain(32..64);
        fit.extend(levels.map(|level| ([mesh.mesh, level, 0, 0], all)));
        fit.push(([mesh.mesh, FIT_FINISH, 0, 0], [1; 3]));
    }

    let [sort_kernel, plan_kernel, fit_kernel] = kernels;
    Ok([
        DevicePass::from_records(
            defaults,
            sort_kernel,
            lanes,
            &sort,
            [items, nodes, sorted, descriptors],
        )?,
        DevicePass::from_records(
            defaults,
            plan_kernel,
            lanes,
            &plan,
            [sorted, branches, descriptors],
        )?,
        DevicePass::from_records(
            defaults,
            fit_kernel,
            lanes,
            &fit,
            [sorted, branches, nodes, descriptors],
        )?,
    ])
}

/// Returns the dispatch parameters and grids for sorting one mesh.
/// The sort borrows only this mesh's rows in the node buffer.
fn sort_steps(
    limits: &wgpu::Limits,
    lanes: u32,
    LargeMesh {
        mesh,
        first,
        capacity,
    }: LargeMesh,
) -> Result<Vec<Record<16>>, SetupError> {
    // Offsets count words from the start of the buffer. Leave room after the
    // live count for each workgroup to write the six coordinates of its box.
    let indices = NODE_WORDS * first;
    let keys = indices + capacity;
    let count_at = keys + capacity;
    let workspace = count_at + 1 + 6 * capacity.div_ceil(lanes);
    let options = SortOptions {
        keys: &[SortKey {
            offset: keys,
            bits: 32,
        }],
        count_at: Some(count_at),
        layout: SortLayout::Arena { indices, workspace },
        limits: plan_limits(limits, lanes),
        ..Default::default()
    };
    let plan = SortPlan::new(capacity, lanes, options).map_err(SetupError::Plan)?;
    let end = 4 * u64::from(NODE_WORDS) * u64::from(first + node_count(capacity));
    require("tree sort workspace", plan.index_binding_bytes(), end)?;

    // Match `SortSurfaceStep` by appending the action and mesh index to the
    // 12 words that describe the sort dispatch.
    let record = |action: u32, step: &Dispatch| {
        let mut words = [0u32; 16];
        let bytes = &plan.parameters()[step.parameter_offset as usize..][..48];
        words[..12].copy_from_slice(&bytemuck::pod_collect_to_vec(bytes));
        words[12..14].copy_from_slice(&[action, mesh]);
        words
    };
    let dispatches = plan.dispatches();
    let start = dispatches.first().expect("a large mesh needs sorting");
    let all = grid(limits, lanes, capacity);
    let mut steps = vec![
        (record(MEASURE, start), all),
        (record(COMBINE, start), [1; 3]),
        (record(KEYS, start), all),
    ];
    steps.extend(
        dispatches
            .iter()
            .map(|step| (record(INDICES, step), step.workgroups)),
    );
    steps.push((record(PLACE, start), all));
    steps.push((record(FINISH, start), [1; 3]));
    Ok(steps)
}

#[cfg(test)]
mod tests {
    use super::super::super::{GpuBatch, Preparation, PreparedSurface, storage};
    use super::super::BuildPass;
    use crate::workgroup::{
        Counts, PreparedReport, QueryStatus,
        gpu::{
            Runtime,
            testing::{Gpu, device, read, upload},
        },
    };

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Shape {
        /// Bend the sheet more with each capture.
        Waves,
        /// Move one corner far away so many other triangles share a sort key.
        Crowded,
        /// Collapse scattered triangles so the usable face IDs have gaps.
        Gaps,
        /// Leave just one triangle with nonzero area.
        One,
        /// Move all vertices to one point so the tree is empty.
        Nothing,
    }
    use Shape::{Crowded, Gaps, Nothing, One, Waves};

    #[derive(Clone, Copy)]
    struct Sheet {
        side: u32,
        /// Extra face slots left unused in every capture.
        spare: u32,
        /// How to position the vertices for each of the three captures.
        shapes: [Shape; 3],
    }

    impl Sheet {
        fn counts(self) -> Counts {
            let n = self.side;
            Counts {
                vertices: (n + 1) * (n + 1),
                edges: 3 * n * n + 2 * n,
                faces: 2 * n * n + self.spare,
            }
        }

        fn point(self, vertex: u32, capture: usize) -> [f32; 4] {
            let last = (self.side + 1) * (self.side + 1) - 1;
            let shape = self.shapes[capture];
            let vertex = match shape {
                Gaps if vertex % 7 == 3 => vertex - 1,
                One if vertex > 1 => self.side + 1,
                Nothing => 0,
                _ => vertex,
            };
            let [x, y] = [vertex % (self.side + 1), vertex / (self.side + 1)].map(|i| i as f32);
            let bend = 1. + capture as f32;
            let z = (x * 0.7).sin() * bend + (y * 0.3).cos();
            match shape {
                Crowded if vertex == last => [4e3, 4e3, 0., 0.],
                _ => [x, y, z, 0.],
            }
        }

        /// Mixes distant faces so the input does not already group nearby triangles.
        fn faces(self) -> Vec<[u32; 3]> {
            let n = self.side;
            let quads = (0..n * n).map(|q| q % n + q / n * (n + 1));
            let faces: Vec<_> = quads
                .flat_map(|v| [[v, v + 1, v + n + 1], [v + 1, v + n + 2, v + n + 1]])
                .collect();
            let count = faces.len();
            let step = (count * 5 / 8..)
                .find(|&s| (2..=s.min(count)).all(|d| s % d != 0 || count % d != 0))
                .unwrap();
            // Keep the distant corner of `Crowded` in the last active face, before any spare slots.
            let shuffled = (1..=count).map(|i| faces[(i * step + count - 1) % count]);
            shuffled
                .chain(std::iter::repeat_n([0; 3], self.spare as usize))
                .collect()
        }
    }

    /// Compares reports and active tree nodes byte for byte between the two builds.
    /// Returns the reports for all three captures.
    fn compare(gpu: &Gpu, sheets: &[Sheet], limit: u32, large: u32) -> [Vec<PreparedReport>; 3] {
        let (device, queue) = gpu;
        let runtime = Runtime::new(device);
        let capacities: Vec<_> = sheets.iter().map(|s| s.counts()).collect();
        let mut encoder = device.create_command_encoder(&Default::default());
        let batch = GpuBatch::allocate_empty(device, &mut encoder, &capacities).unwrap();
        let sizes: Vec<_> = sheets
            .iter()
            .map(|s| [s.counts().vertices, s.counts().faces - s.spare])
            .collect();
        let faces: Vec<_> = sheets.iter().flat_map(|s| s.faces()).collect();
        runtime
            .0
            .builder()
            .unwrap()
            .for_batch(&batch, &upload(gpu, &sizes), &upload(gpu, &faces))
            .unwrap()
            .encode(&mut encoder);

        let vertices: u32 = capacities.iter().map(|c| c.vertices).sum();
        let values = storage(device, "positions", 16 * u64::from(vertices));
        let positions = batch.positions(&values).unwrap();
        let options = Preparation::new(limit).with_refit();
        let build = |from| {
            batch
                .prepare_surface_with(&positions, options, from)
                .unwrap()
        };
        let surfaces = [build(u32::MAX), build(large)];
        let split = |s: &PreparedSurface| {
            let is_split = |pass: &&BuildPass| matches!(pass, BuildPass::OneMesh(_));
            s.build.iter().filter(is_split).count()
        };
        assert_eq!(surfaces.each_ref().map(split), [0, 3]);

        [0, 1, 2].map(|capture| {
            let points: Vec<_> = sheets
                .iter()
                .flat_map(|s| (0..s.counts().vertices).map(|v| s.point(v, capture)))
                .collect();
            queue.write_buffer(&values, 0, bytemuck::cast_slice(&points));
            let next = device.create_command_encoder(&Default::default());
            let mut encoder = std::mem::replace(&mut encoder, next);
            positions.mark_written(&mut encoder);
            surfaces.iter().for_each(|s| s.encode(&mut encoder));
            let [a, b] = &surfaces;
            let [ordinary, split, ordinary_nodes, split_nodes] = read(
                gpu,
                encoder,
                [a.descriptors(), b.descriptors(), a.nodes(), b.nodes()],
            );

            let context = format!("capture {capture}");
            assert!(ordinary == split, "descriptors, {context}");
            let reports: Vec<_> = ordinary
                .chunks(PreparedReport::BYTES)
                .map(|row| PreparedReport::from_bytes(row).unwrap())
                .collect();
            for (mesh, report) in reports.iter().enumerate() {
                let Some((first, leaves)) = report.tree else {
                    continue;
                };
                let nodes = leaves - u32::from(leaves > 1);
                let live = 64 * first as usize..64 * (first + nodes) as usize;
                let mut rows = ordinary_nodes[live.clone()]
                    .chunks(64)
                    .zip(split_nodes[live].chunks(64));
                let bad = rows.position(|(a, b)| a != b);
                assert_eq!(bad, None, "first different node of mesh {mesh}, {context}");
            }
            reports
        })
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn many_workgroups_build_the_same_tree_as_one() {
        let gpu = device();
        let sheet = |side, spare, shapes| Sheet {
            side,
            spare,
            shapes,
        };

        // There are more boxes than lanes in the combining workgroup,
        // so some lanes must read several boxes.
        let [first, second, third] =
            compare(&gpu, &[sheet(190, 0, [Crowded, Waves, Gaps])], u32::MAX, 2);
        assert_eq!(first[0].tree, Some((0, 72_200)));
        assert!(!first[0].refitted && second[0].refitted && !third[0].refitted);
        assert!(third[0].tree.unwrap().1 < 72_200);

        // The two smallest sheets fall below the one-eighth threshold.
        // This batch exercises both ways of building a tree together.
        let mixed = [
            sheet(4, 0, [Waves, Waves, Crowded]),
            sheet(40, 700, [Crowded, Crowded, Waves]),
            sheet(5, 9, [Gaps, Gaps, One]),
            sheet(41, 0, [Gaps, Gaps, Gaps]),
            sheet(40, 1, [One, One, Nothing]),
            sheet(40, 0, [Nothing, Waves, One]),
        ];
        let [first, second, third] = compare(&gpu, &mixed, u32::MAX, 2);
        let leaves = |reports: &[PreparedReport]| -> Vec<_> {
            reports.iter().map(|r| r.tree.unwrap().1).collect()
        };
        assert_eq!(leaves(&first)[4..], [1, 0]);
        assert_eq!(leaves(&third)[4..], [0, 1]);
        assert_eq!(first[5].status, QueryStatus::Empty);
        let refitted =
            |reports: &[PreparedReport]| -> Vec<_> { reports.iter().map(|r| r.refitted).collect() };
        assert_eq!(refitted(&first), [false; 6]);
        assert_eq!(refitted(&second), [true, true, true, true, true, false]);
        assert_eq!(refitted(&third), [true, true, false, true, false, false]);

        // Check that exceeding the face limit affects only the oversized mesh.
        let sheets = [
            sheet(40, 0, [Waves; 3]),
            sheet(20, 0, [Waves, Crowded, Waves]),
        ];
        for reports in compare(&gpu, &sheets, 2_000, 2) {
            assert_eq!(reports[0].status, QueryStatus::Limit);
            assert_eq!(reports[1].status, QueryStatus::Hit);
        }
    }
}
