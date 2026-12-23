use super::{
    DEFAULT_LANES, DevicePass, Input, Kernel, ReportPass, ReportReadback, SetupError, input,
    params, storage, storage_limit,
};
use crate::workgroup::{
    WeldBy, WeldReport,
    gpu::{Runtime, binding},
};
use nibe_gpu::plan::{CompactOptions, CompactPlan, Dispatch, Limits};

/// Minimum row count for splitting a weld across workgroups.
const DEVICE_ROWS: u32 = 1024;

// These action IDs must match `WELD_CLEAR` through `WELD_FINISH` in `mesh::weld`.
const CLEAR: u32 = 0;
const INSERT: u32 = 1;
const OWNERS: u32 = 2;
const COMPACT: u32 = 3;
const FINISH: u32 = 4;

/// Stable weld for one vertex stream. Re-encoding replaces all outputs.
#[derive(Debug)]
#[must_use = "encode the weld before consuming the maps"]
pub struct WeldPass {
    work: Work,
    device: wgpu::Device,
    reports: wgpu::Buffer,
    unique: wgpu::Buffer,
    remap: wgpu::Buffer,
    source: wgpu::Buffer,
}

#[derive(Debug)]
enum Work {
    OneGroup(ReportPass<WeldReport>),
    ManyGroups(DevicePass),
}

impl Runtime {
    /// Prepares a pass that merges matching vertices in the first `count` rows.
    /// Each vertex keeps its first matching row. New indices follow input order.
    /// Provide 16 bytes per row in a storage buffer, with at least one row even
    /// when `count` is zero. The pass leaves the input unchanged. At 1,024 rows
    /// it switches to multiple workgroups and preserves the same ordering.
    ///
    /// Check for [crate::workgroup::WeldStatus::Welded] before using the outputs.
    /// If each triangle uses three consecutive rows, copy the remap to an index
    /// buffer for drawing. Check the mesh separately for collapsed triangles or
    /// disconnected parts that welding may have joined.
    pub fn weld(
        &self,
        rows: &wgpu::Buffer,
        count: u32,
        by: WeldBy,
    ) -> Result<WeldPass, SetupError> {
        self.weld_with(rows, count, by, count >= DEVICE_ROWS)
    }

    fn weld_with(
        &self,
        rows: &wgpu::Buffer,
        count: u32,
        by: WeldBy,
        many_groups: bool,
    ) -> Result<WeldPass, SetupError> {
        let device = &self.0.device;
        let n = u64::from(count.max(1));
        binding("weld rows", rows, 16 * n, &device.limits())?;
        let unique = storage(device, "unique vertices", 16 * n);
        let remap = storage(device, "old to new", 4 * n);
        let source = storage(device, "new to old", 4 * n);
        let outputs = [
            input("remap", &remap),
            input("source", &source),
            input("unique", &unique),
        ];

        let (work, reports) = if many_groups {
            let reports = storage(device, "weld report", WeldReport::BYTES as u64);
            let pass = self.weld_on_device(rows, count, by, outputs, &reports)?;
            (Work::ManyGroups(pass), reports)
        } else {
            let pass = self.weld_in_one_group(rows, count, by, outputs)?;
            let reports = pass.reports().clone();
            (Work::OneGroup(pass), reports)
        };
        Ok(WeldPass {
            work,
            device: device.clone(),
            reports,
            unique,
            remap,
            source,
        })
    }

    fn weld_in_one_group(
        &self,
        rows: &wgpu::Buffer,
        count: u32,
        by: WeldBy,
        [remap, source, unique]: [Input<'_>; 3],
    ) -> Result<ReportPass<WeldReport>, SetupError> {
        let job = params(&self.0.device, &[count, by as u32]);
        let table = Input {
            name: "weld table",
            buffer: None,
            bytes: 8 * u64::from(count.max(1)),
        };
        self.0.pipeline(Kernel::Weld, DEFAULT_LANES)?.bind_rows(
            1,
            1,
            [
                input("weld job", &job),
                input("vertices", rows),
                table,
                remap,
                source,
                unique,
            ],
            None,
            None,
        )
    }

    fn weld_on_device(
        &self,
        rows: &wgpu::Buffer,
        count: u32,
        by: WeldBy,
        [remap, source, unique]: [Input<'_>; 3],
        reports: &wgpu::Buffer,
    ) -> Result<DevicePass, SetupError> {
        let limits = self.0.device.limits();
        let lanes = self.0.lanes_up_to(256, &[Kernel::WeldDevice]);
        let max_groups = limits.max_compute_workgroups_per_dimension;
        let options = CompactOptions {
            limits: Limits {
                max_lanes: lanes,
                max_groups_per_dimension: max_groups,
                max_storage_binding_bytes: storage_limit(&limits),
            },
            ..Default::default()
        };
        let plan = CompactPlan::new(count, lanes, options).map_err(SetupError::Plan)?;

        // Use a second grid dimension when the workgroups exceed the device's x limit.
        let over = |items: u32| {
            let groups = items.div_ceil(lanes).max(1);
            let width = groups.min(max_groups);
            [width, groups.div_ceil(width), 1]
        };
        let last = plan.dispatches().last().expect("compaction has a dispatch");
        let mut steps = vec![
            (CLEAR, last.parameter_offset, over(2 * count + 1)),
            (INSERT, last.parameter_offset, over(count)),
            (OWNERS, last.parameter_offset, over(count)),
        ];
        steps.extend(
            plan.dispatches()
                .iter()
                .map(|step| (COMPACT, step.parameter_offset, step.workgroups)),
        );
        steps.push((FINISH, last.parameter_offset, over(count)));

        // Each `WeldStep` starts with the plan's 48 bytes, then the action and match mode.
        let record = Kernel::WeldDevice.uniform_bytes().expect("device kernel") as usize;
        let stride = limits
            .min_uniform_buffer_offset_alignment
            .max(record as u32);
        let mut parameters = vec![0u8; steps.len() * stride as usize];
        for (bytes, &(action, offset, _)) in parameters.chunks_mut(stride as usize).zip(&steps) {
            bytes[..48].copy_from_slice(&plan.parameters()[offset as usize..][..48]);
            bytes[48..56].copy_from_slice(bytemuck::cast_slice(&[action, by as u32]));
        }
        let dispatches: Vec<_> = (0..)
            .zip(&steps)
            .map(|(i, &(.., workgroups))| Dispatch {
                workgroups,
                parameter_offset: i * stride,
            })
            .collect();

        let scratch = |name, bytes| Input {
            name,
            buffer: None,
            bytes,
        };
        DevicePass::prepare(
            &self.0,
            Kernel::WeldDevice,
            lanes,
            &parameters,
            &dispatches,
            [
                input("vertices", rows),
                scratch("weld table", 8 * u64::from(count) + 4),
                remap,
                source,
                unique,
                scratch("weld workspace", plan.workspace_bytes()),
                input("weld report", reports),
            ],
        )
    }
}

impl WeldPass {
    /// Record the weld and replace the report and live output prefixes.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        match &self.work {
            Work::OneGroup(pass) => pass.encode(encoder),
            Work::ManyGroups(pass) => pass.encode(encoder),
        }
    }
    /// Original 16-byte representative rows, one per output vertex.
    pub fn unique(&self) -> &wgpu::Buffer {
        &self.unique
    }
    /// One dense u32 vertex ID per input row.
    pub fn remap(&self) -> &wgpu::Buffer {
        &self.remap
    }
    /// First input row index (u32) per output vertex.
    pub fn source(&self) -> &wgpu::Buffer {
        &self.source
    }
    /// One 16-byte [WeldReport] in storage with copy-source usage.
    pub fn reports(&self) -> &wgpu::Buffer {
        &self.reports
    }
    /// Prepare an asynchronous copy of the report. Encode the copy after the weld.
    pub fn prepare_readback(&self) -> Result<ReportReadback<WeldReport>, SetupError> {
        ReportReadback::for_rows(&self.device, &self.reports, 1)
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{Gpu, device, read, upload};
    use super::*;
    use crate::workgroup::WeldStatus;
    use std::collections::HashMap;

    const MODES: [WeldBy; 3] = [WeldBy::Position, WeldBy::PositionAndTag, WeldBy::Key];

    fn run(gpu: &Gpu, rows: &[[u32; 4]], by: WeldBy, many: bool) -> (WeldReport, [Vec<u32>; 3]) {
        let count = rows.len() as u32;
        let padded = if rows.is_empty() { &[[0; 4]] } else { rows };
        let pass = Runtime::new(&gpu.0)
            .weld_with(&upload(gpu, padded), count, by, many)
            .unwrap();
        // Reuse the buffers to check that a previous weld leaves no stale results.
        let mut encoder = gpu.0.create_command_encoder(&Default::default());
        pass.encode(&mut encoder);
        pass.encode(&mut encoder);
        let outputs = [pass.reports(), pass.remap(), pass.source(), pass.unique()];
        let [report, remap, source, unique] = read(gpu, encoder, outputs);
        let report = WeldReport::from_bytes(&report).unwrap();
        let live = report.vertices as usize;
        let words =
            |bytes: &[u8], len| bytemuck::pod_collect_to_vec::<u8, u32>(bytes)[..len].to_vec();
        let maps = [
            words(&remap, rows.len()),
            words(&source, live),
            words(&unique, 4 * live),
        ];
        (report, maps)
    }

    /// Computes the expected maps and unique rows on the CPU in input order.
    fn expected(rows: &[[u32; 4]], by: WeldBy) -> [Vec<u32>; 3] {
        let mut seen = HashMap::new();
        let [mut remap, mut source, mut unique] = [const { Vec::new() }; 3];
        for (i, &row) in rows.iter().enumerate() {
            let mut key = row;
            if by != WeldBy::Key {
                key = key.map(|word| if word == 1 << 31 { 0 } else { word });
                key[3] = if by == WeldBy::Position { 0 } else { row[3] };
            }
            let next = seen.len() as u32;
            let id = *seen.entry(key).or_insert_with(|| {
                source.push(i as u32);
                unique.extend(row);
                next
            });
            remap.push(id);
        }
        [remap, source, unique]
    }

    /// Scatters repeated grid points across the input. Varying the tags and
    /// the sign of zero lets the test distinguish all three matching modes.
    fn lattice(count: u32, side: u32) -> Vec<[u32; 4]> {
        (0..count)
            .map(|i| {
                let k = i.wrapping_mul(2_654_435_761) >> 7;
                let cell = [k % side, k / side % side, k / side / side % side];
                let [x, y, z] = cell.map(|c| match c {
                    0 if i % 3 == 0 => (-0f32).to_bits(),
                    c => (c as f32 * 0.25).to_bits(),
                });
                [x, y, z, ((i % 5).min(2) << 31) | (i % 2)]
            })
            .collect()
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn one_and_many_groups_match_a_cpu_weld() {
        let gpu = device();
        let sizes = [
            (0, 1),
            (1, 1),
            (257, 4),
            (4_096, 9),
            (70_001, 1),
            (150_000, 40),
        ];
        for (count, side) in sizes {
            let rows = lattice(count, side);
            for by in MODES {
                let answer = expected(&rows, by);
                for many in [false, true] {
                    let (report, maps) = run(&gpu, &rows, by, many);
                    let context = format!("{count} rows by {by:?}, many groups: {many}");
                    assert_eq!(report.status, WeldStatus::Welded, "{context}");
                    assert_eq!(report.rows, count, "{context}");
                    assert_eq!(report.vertices as usize, answer[1].len(), "{context}");
                    assert!(maps == answer, "{context}");
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn many_groups_refuse_the_first_bad_row() {
        let gpu = device();
        let mut rows = lattice(20_000, 20);
        rows[19_000][2] = f32::INFINITY.to_bits();
        rows[7_123][0] = f32::NAN.to_bits();
        for by in [WeldBy::Position, WeldBy::PositionAndTag] {
            let (report, _) = run(&gpu, &rows, by, true);
            assert_eq!(report.status, WeldStatus::NonFinite);
            assert_eq!((report.vertices, report.first_bad), (0, Some(7_123)));
        }

        // Raw keys compare bits, so NaN and infinity are valid here.
        let (report, maps) = run(&gpu, &rows, WeldBy::Key, true);
        assert_eq!(report.status, WeldStatus::Welded);
        assert!(maps == expected(&rows, WeldBy::Key));
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn many_groups_refuse_a_crowded_table() {
        // Choose distinct keys that all start in the same table slot.
        // The resulting collisions force the search past its probe limit.
        let rows: Vec<_> = (0..5_000u32)
            .map(|y| {
                let s = y.wrapping_mul(747796405).wrapping_add(2891336453);
                let v = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277803737);
                [((v >> 22) ^ v).wrapping_neg(), y, 0, 0]
            })
            .collect();
        let (report, _) = run(&device(), &rows, WeldBy::Key, true);
        assert_eq!(
            (report.status, report.vertices),
            (WeldStatus::ProbeLimit, 0)
        );
        assert!(report.first_bad.is_some_and(|row| row < 5_000));
    }
}
