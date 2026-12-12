//! Validate, measure, edit and consume two GPU-resident meshes.
//! Run with `cargo run --release --example workgroup`.
#[path = "support/workgroup.rs"]
mod support;
use mopmesh::{
    ElementKind, wgpu,
    workgroup::{
        AttributeBinding, Batch, CornerValues, Counts, ElementValues, FlipProgress, FlipReport,
        MeshInput, SummaryReport, TopologySummary, ValidationReport,
        gpu::{GpuBatch, ValidationPass, Validator},
    },
};
use support::{Kernel, Pass, storage};
use workgroup::config::WorkgroupConfig;

const LANES: u32 = 64;
const FACES: [[u32; 3]; 2] = [[0, 1, 2], [0, 2, 3]];
const XY: [[i32; 2]; 4] = [[0, 0], [2, 0], [3, 2], [0, 1]];
const MESHES: usize = 2;
type Summary = [u32; SummaryReport::WORDS];

fn ready(words: &Summary) -> TopologySummary {
    match SummaryReport::from_words(words) {
        Some(SummaryReport::Ready(s)) => s,
        other => panic!("expected a ready summary, got {other:?}"),
    }
}

// Match the u32-only Result in workgroup.wesl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct MeshResult {
    before: Summary,
    after: Summary,
    edit: [u32; FlipReport::WORDS],
    old_current: u32,
    new_current: u32,
    short_attributes: u32,
}
impl MeshResult {
    fn committed(&self) -> FlipProgress {
        match FlipReport::from_words(&self.edit) {
            Some(FlipReport::Committed(progress)) => progress,
            other => panic!("expected a completed edit, got {other:?}"),
        }
    }
}

const RESULT_WORDS: usize = size_of::<MeshResult>() / 4;

// The three columns have independent bases. A nonzero owner is the
// local diagonal ID plus one. Read only after a committed pass.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct Attributes {
    locks: [u32; 3],
    chart: u32,
    vertex_owner: u32,
    edge_owner: u32,
    face_owner: u32,
    old_ends: [u32; 2],
    sources: [u32; 3],
}

fn main() {
    let (device, queue) = support::device();
    let demo = Demo::new(&device, WorkgroupConfig::linear(LANES));
    let output = demo.run(&device, &queue);
    demo.verify(&output);
    demo.check_stale_edit(&device, &queue, &output);
    for (m, result) in output.results.iter().enumerate() {
        println!(
            "mesh {m}   flips {}   revision {} -> {}   previous summary {}",
            result.committed().flips,
            ready(&result.before).revision,
            ready(&result.after).revision,
            if result.old_current == 1 {
                "current"
            } else {
                "stale"
            }
        );
    }
}

struct Demo {
    topology: Batch,
    corners: Vec<[f32; 2]>,
    gpu: GpuBatch,
    uv: wgpu::Buffer,
    attributes: wgpu::Buffer,
    #[cfg(test)]
    positions: wgpu::Buffer,
    results: wgpu::Buffer,
    check: ValidationPass,
    before: Pass,
    edit: Pass,
    after: Pass,
    consume: Pass,
}

struct Output {
    results: Vec<MeshResult>,
    topology: Vec<u32>,
    corners: Vec<[f32; 2]>,
    attributes: Vec<Attributes>,
    reports: Vec<ValidationReport>,
}

impl Demo {
    fn new(device: &wgpu::Device, measure_config: WorkgroupConfig) -> Self {
        let plan = Batch::plan(&[MeshInput::new(4, &FACES); MESHES]).unwrap();
        let mut points = plan.layout().vertex_values([0; 2]).unwrap();
        let mut corners = plan.layout().corner_values([0.; 2]).unwrap();
        for m in 0..MESHES {
            let xy = XY.map(|[x, y]| [x + 10 * m as i32, y]);
            let uv = FACES.map(|face| face.map(|v| [v as f32, m as f32]));
            points.mesh_mut(m).unwrap().copy_from_slice(&xy);
            corners.mesh_mut(m).unwrap().copy_from_slice(&uv);
        }
        // A seam in mesh 1. Vertex 0 has a different UV in the second face.
        corners.set(1, 1, 0, [7., 1.]).unwrap();
        Self::prepare(
            device,
            measure_config,
            plan.build().unwrap(),
            points,
            corners,
        )
    }

    fn prepare(
        device: &wgpu::Device,
        measure_config: WorkgroupConfig,
        topology: Batch,
        points: ElementValues<[i32; 2]>,
        corners: CornerValues<[f32; 2]>,
    ) -> Self {
        let rows = topology.layout().sizes().rows;
        let length = rows.vertices.max(rows.edges).max(rows.faces);
        let lock_column = |kind| AttributeBinding {
            kind,
            len: length,
            stride: 1,
        };
        topology
            .layout()
            .check_attributes(&[
                lock_column(ElementKind::Vertex),
                lock_column(ElementKind::Edge),
                lock_column(ElementKind::Face),
                points.binding(),
                corners.binding(),
            ])
            .unwrap();
        let attributes = storage(
            device,
            "locks and change records",
            &vec![Attributes::default(); length as usize],
        );
        let gpu = topology.upload(device).unwrap();
        let positions = storage(
            device,
            "positions",
            points.as_slice_for(gpu.layout()).unwrap(),
        );
        let uv = storage(device, "UVs", corners.as_slice_for(gpu.layout()).unwrap());
        let count = topology.layout().meshes().len();
        let results = storage(device, "results", &vec![u32::MAX; count * RESULT_WORDS]);
        let check = Validator::new(device, LANES)
            .unwrap()
            .for_batch(&gpu)
            .unwrap();

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("workgroup"),
            source: wgpu::ShaderSource::Wgsl(support::shader("workgroup").into()),
        });
        let common = [(0, gpu.mesh()), (5, check.reports()), (6, &results)];
        let before =
            Kernel::new(device, &module, "measure_before", Some(measure_config)).bind(&common);
        let after =
            Kernel::new(device, &module, "measure_after", Some(measure_config)).bind(&common);
        let consume = Kernel::new(device, &module, "consume", None).bind(&common);
        let edit = Kernel::new(
            device,
            &module,
            "edit",
            Some(WorkgroupConfig::linear(LANES)),
        )
        .bind(&[
            (0, gpu.mesh()),
            (1, gpu.claims()),
            (2, gpu.edits()),
            (3, &positions),
            (4, &uv),
            (5, check.reports()),
            (6, &results),
            (7, &attributes),
        ]);
        Self {
            topology,
            corners: corners.into_vec(),
            gpu,
            uv,
            attributes,
            #[cfg(test)]
            positions,
            results,
            check,
            before,
            edit,
            after,
            consume,
        }
    }

    fn run(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Output {
        let mut encoder = device.create_command_encoder(&Default::default());
        let n = self.gpu.layout().meshes().len() as u32;
        self.check.encode(&mut encoder);
        self.before.encode(&mut encoder, n);
        self.edit.encode(&mut encoder, n);
        // Reuse the validation pass as an independent check of the edit.
        // This overwrites the validation reports after their last use.
        self.check.encode(&mut encoder);
        self.after.encode(&mut encoder, n);
        self.consume.encode(&mut encoder, n);
        self.read(device, queue, encoder)
    }

    // Negative control. Validation is fresh and the first measurement
    // is still bound. Only the changed mesh must reject a second edit.
    fn check_stale_edit(&self, device: &wgpu::Device, queue: &wgpu::Queue, first: &Output) {
        let mut encoder = device.create_command_encoder(&Default::default());
        self.edit.encode(&mut encoder, MESHES as u32);
        self.check.encode(&mut encoder);
        let second = self.read(device, queue, encoder);
        assert!(second.reports.iter().all(ValidationReport::valid));
        assert_eq!(
            FlipReport::from_words(&second.results[0].edit),
            Some(FlipReport::Stale)
        );
        assert_eq!(second.results[1].committed().flips, 0);
        assert_eq!(second.topology, first.topology);
        assert_eq!(second.corners, first.corners);
        assert_eq!(second.attributes, first.attributes);
    }

    fn read(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: wgpu::CommandEncoder,
    ) -> Output {
        let n = self.gpu.layout().meshes().len();
        let words = support::finish(
            device,
            queue,
            encoder,
            &[
                &self.results,
                self.gpu.mesh(),
                &self.uv,
                &self.attributes,
                self.check.reports(),
            ],
        );
        let mut reports = words.as_slice();
        Output {
            results: support::take(&mut reports, n),
            topology: support::take(&mut reports, self.topology.words().len()),
            corners: support::take(&mut reports, self.corners.len()),
            attributes: support::take(
                &mut reports,
                self.attributes.size() as usize / size_of::<Attributes>(),
            ),
            reports: reports
                .as_chunks::<{ ValidationReport::WORDS }>()
                .0
                .iter()
                .map(|row| ValidationReport::from_words(row).unwrap())
                .collect(),
        }
    }

    fn verify(&self, out: &Output) {
        assert!(out.reports.iter().all(ValidationReport::valid));
        let updated = Batch::from_words(out.topology.clone()).unwrap();
        for (m, desc) in updated.layout().meshes().iter().enumerate() {
            let changed = u32::from(m == 0);
            let r = out.results[m];
            assert_eq!(r.short_attributes, 0);
            let before = ready(&r.before);
            assert_eq!(
                before.counts,
                Counts {
                    vertices: 4,
                    edges: 5,
                    faces: 2
                }
            );
            assert_eq!((before.isolated_vertices, before.boundary_edges), (0, 4));
            assert_eq!(before.revision, 0);
            let mut expected_summary = before;
            expected_summary.revision = changed;
            assert_eq!(ready(&r.after), expected_summary);
            assert_eq!(
                [
                    r.committed().revision,
                    r.committed().flips,
                    r.old_current,
                    r.new_current
                ],
                [changed, changed, 1 - changed, 1]
            );
            assert_eq!(desc.revision, changed);
            // The new faces are [2,3,1] and [3,0,1]. Check every corner
            // through FE and EV independently of the application shader.
            let expected = if m == 0 {
                [[2, 3, 1], [3, 0, 1]]
            } else {
                FACES
            };
            let mesh = updated.mesh(m).unwrap();
            for (f, face) in expected.into_iter().enumerate() {
                assert_eq!(mesh.face_vertices(f as u32).unwrap(), face);
                for (c, v) in face.into_iter().enumerate() {
                    let slot = updated.layout().corner_row(m, f as u32, c as u32).unwrap();
                    let value = if m == 0 {
                        [v as f32, 0.]
                    } else {
                        self.corners[slot]
                    };
                    assert_eq!(out.corners[slot], value);
                }
            }
        }
        assert_eq!(
            updated.mesh(1).unwrap().edges(),
            self.topology.mesh(1).unwrap().edges()
        );
        // The changed diagonal owns both faces, all four vertices and
        // all five edges. Its previous endpoints were stored as 2 -> 0.
        let edge = self.topology.mesh(0).unwrap().edge_between(0, 2).unwrap();
        let row = updated.layout().edge_row(0, edge).unwrap();
        assert_eq!(out.attributes[row].old_ends, [2, 0]);
        for mesh in 0..MESHES {
            let owner = if mesh == 0 { edge + 1 } else { 0 };
            for v in 0..4 {
                let row = updated.layout().vertex_row(mesh, v).unwrap();
                assert_eq!(out.attributes[row].vertex_owner, owner);
            }
            for e in 0..5 {
                let row = updated.layout().edge_row(mesh, e).unwrap();
                assert_eq!(out.attributes[row].edge_owner, owner);
            }
            for f in 0..2 {
                let row = updated.layout().face_row(mesh, f).unwrap();
                assert_eq!(out.attributes[row].face_owner, owner);
                if owner != 0 {
                    for (i, &source) in out.attributes[row].sources.iter().enumerate() {
                        assert_eq!(out.corners[3 * row + i], self.corners[source as usize]);
                    }
                }
            }
        }
        #[cfg(test)]
        {
            // Independent byte-for-byte check of the last mesh's relations.
            let start = updated.layout().meshes()[1].ev as usize;
            assert_eq!(&out.topology[start..], &self.topology.words()[start..]);
        }
    }
}

#[cfg(test)]
#[path = "support/flip_transfer_tests.rs"]
mod transfer;

#[cfg(test)]
mod tests {
    use super::*;
    use mopmesh::workgroup::{HEADER_WORDS, INVALID, ValidationStatus};
    const CLAIM_BASE_WORD: usize = 13;

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn a_cocircular_tie_chooses_the_same_diagonal_after_renumbering() {
        let (device, queue) = support::device();
        let demo = Demo::new(&device, WorkgroupConfig::linear(LANES));
        for rotation in 0..4 {
            let mut points = [[0i32, 0], [2, 0], [2, 2], [0, 2]];
            points.rotate_left(rotation);
            queue.write_buffer(&demo.positions, 0, bytemuck::cast_slice(&points));
            queue.write_buffer(
                demo.gpu.mesh(),
                0,
                bytemuck::cast_slice(demo.topology.words()),
            );
            queue.write_buffer(&demo.uv, 0, bytemuck::cast_slice(&demo.corners));
            let out = demo.run(&device, &queue);
            assert_eq!(out.results[0].committed().flips, (rotation % 2) as u32);
            let desc = demo.topology.layout().meshes()[0];
            let diagonal = &out.topology[desc.ev as usize + 4..][..2];
            let mut ends = [points[diagonal[0] as usize], points[diagonal[1] as usize]];
            ends.sort_unstable();
            assert_eq!(ends, [[0, 0], [2, 2]]);
            let again = demo.run(&device, &queue);
            assert_eq!(again.results[0].committed().flips, 0);
            assert_eq!(again.topology, out.topology);
            assert_eq!(again.corners, out.corners);
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn excessive_coordinate_span_preserves_the_mesh() {
        let (device, queue) = support::device();
        let demo = Demo::new(&device, WorkgroupConfig::linear(LANES));
        let points = [[i32::MIN, 0], [0, 0], [0, 4], [i32::MIN, 2]];
        queue.write_buffer(&demo.positions, 0, bytemuck::cast_slice(&points));
        let out = demo.run(&device, &queue);
        assert_eq!(out.results[0].committed().flips, 0);
        assert_eq!(out.topology, demo.topology.words());
        assert_eq!(out.corners, demo.corners);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn corner_transfer_for_all_rotations_of_both_faces() {
        let (device, queue) = support::device();
        let demo = Demo::new(&device, WorkgroupConfig::linear(LANES));
        for i in 0..3 {
            for j in 0..3 {
                let mut rotated = FACES;
                rotated[0].rotate_left(i);
                rotated[1].rotate_left(j);
                let batch = Batch::build(&[MeshInput::new(4, &rotated); MESHES]).unwrap();
                assert_eq!(batch.layout(), demo.topology.layout());
                let second = batch.layout().meshes()[1];
                let base = 3 * second.face_base as usize;
                for seam in [None, Some(0), Some(2)] {
                    let mut uv = demo.corners.clone();
                    for (slot, &v) in rotated.as_flattened().iter().enumerate() {
                        uv[slot] = [v as f32, 0.];
                        let split = slot >= 3 && Some(v) == seam;
                        uv[base + slot] = [v as f32, if split { 1.5 } else { 1. }];
                    }
                    queue.write_buffer(demo.gpu.mesh(), 0, bytemuck::cast_slice(batch.words()));
                    queue.write_buffer(&demo.uv, 0, bytemuck::cast_slice(&uv));
                    let out = demo.run(&device, &queue);
                    assert!(out.reports.iter().all(ValidationReport::valid));
                    let updated = Batch::from_words(out.topology.clone()).unwrap();
                    transfer::compare(
                        &batch,
                        &updated,
                        &uv,
                        &vec![Attributes::default(); out.attributes.len()],
                        &out,
                    );
                    for (m, d) in updated.layout().meshes().iter().enumerate() {
                        let changed = m == 0 || seam.is_none();
                        let r = out.results[m].committed();
                        assert_eq!(r.flips, u32::from(changed));
                        assert_eq!(r.revision, d.revision);
                        assert_eq!(d.revision, u32::from(changed));
                        // Reconstruct the destination vertices from FE and EV.
                        let expected = if changed {
                            [[2, 3, 1], [3, 0, 1]]
                        } else {
                            rotated
                        };
                        for (i, &v) in expected.as_flattened().iter().enumerate() {
                            let packed = out.topology[d.fe as usize + i];
                            assert_eq!(out.topology[(d.ev + packed) as usize], v);
                            let slot = 3 * d.face_base as usize + i;
                            let value = if changed {
                                [v as f32, m as f32]
                            } else {
                                uv[slot]
                            };
                            assert_eq!(out.corners[slot], value);
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn each_lock_or_discontinuous_endpoint_preserves_only_its_mesh() {
        let (device, queue) = support::device();
        let demo = Demo::new(&device, WorkgroupConfig::linear(LANES));
        let d = demo.topology.layout().meshes()[1];
        let start = 3 * d.face_base as usize;
        let mut continuous = demo.corners.clone();
        continuous[start + 3] = continuous[start];
        let mut locks = vec![[0u32; 3]; demo.attributes.size() as usize / size_of::<Attributes>()];
        let run = |locks: &[[u32; 3]], corners: &[[f32; 2]]| {
            queue.write_buffer(
                demo.gpu.mesh(),
                0,
                bytemuck::cast_slice(demo.topology.words()),
            );
            queue.write_buffer(&demo.uv, 0, bytemuck::cast_slice(corners));
            let rows: Vec<_> = locks
                .iter()
                .map(|&locks| Attributes {
                    locks,
                    ..Default::default()
                })
                .collect();
            queue.write_buffer(&demo.attributes, 0, bytemuck::cast_slice(&rows));
            let out = demo.run(&device, &queue);
            assert!(out.reports.iter().all(ValidationReport::valid));
            Batch::from_words(out.topology.clone()).unwrap();
            assert_eq!(out.results[0].committed().flips, 1);
            assert_eq!(
                out.results[1].committed().revision,
                ready(&out.results[1].after).revision
            );
            out
        };
        let protected = |locks: &[[u32; 3]], corners: &[[f32; 2]]| {
            let out = run(locks, corners);
            assert_eq!(out.results[1].committed().flips, 0);
            assert_eq!(ready(&out.results[1].after).revision, 0);
            assert_eq!(&out.corners[start..], &corners[start..]);
            assert_eq!(
                &out.topology[d.ev as usize..],
                &demo.topology.words()[d.ev as usize..]
            );
        };
        // The diagonal is local edge 2, connecting vertices 2 and 0.
        // Both old ends and both prospective new ends must be unlocked.
        for (base, ids, column) in [
            (d.vertex_base, 0..4, 0),
            (d.edge_base, 2..3, 1),
            (d.face_base, 0..2, 2),
        ] {
            for id in ids {
                let i = (base + id) as usize;
                locks[i][column] = 1;
                protected(&locks, &continuous);
                locks[i][column] = 0;
            }
        }
        for (slot, component) in [(0, 0), (2, 0), (3, 1), (4, 1)] {
            let mut seam = continuous.clone();
            seam[start + slot][component] += 0.5;
            protected(&locks, &seam);
        }
        // The flip preserves the four outer edges. Their locks do not
        // veto the diagonal change.
        for e in [0, 1, 3, 4] {
            locks[(d.edge_base + e) as usize][1] = 1;
        }
        let out = run(&locks, &continuous);
        assert_eq!(out.results[1].committed().flips, 1);
        assert_eq!(
            &out.corners[start..],
            &[[2., 1.], [3., 1.], [1., 1.], [3., 1.], [0., 1.], [1., 1.]]
        );
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn edit_rejects_a_stale_summary_even_with_a_valid_report() {
        let (device, queue) = support::device();
        let demo = Demo::new(&device, WorkgroupConfig::linear(LANES));
        let snapshot = storage(
            &device,
            "first log",
            &vec![0u32; demo.attributes.size() as usize / 4],
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        let n = MESHES as u32;
        demo.check.encode(&mut encoder);
        demo.before.encode(&mut encoder, n);
        demo.edit.encode(&mut encoder, n);
        encoder.copy_buffer_to_buffer(&demo.attributes, 0, &snapshot, 0, snapshot.size());
        demo.check.encode(&mut encoder);
        // Intentionally omit the new measurement before a second edit.
        demo.edit.encode(&mut encoder, n);
        demo.after.encode(&mut encoder, n);
        demo.consume.encode(&mut encoder, n);
        let words = support::finish(
            &device,
            &queue,
            encoder,
            &[&demo.results, &snapshot, &demo.attributes],
        );
        let (reports, logs) = words.split_at(MESHES * RESULT_WORDS);
        let (first, second) = logs.split_at(logs.len() / 2);
        assert!(first.iter().any(|&x| x != 0));
        assert_eq!(first, second);
        let results: &[MeshResult] = bytemuck::cast_slice(reports);
        assert_eq!(ready(&results[0].after).revision, 1);
        assert_eq!(results[0].old_current, 0);
        assert_eq!(results[0].new_current, 1);
        assert_eq!(
            FlipReport::from_words(&results[0].edit),
            Some(FlipReport::Stale)
        );
        assert_eq!(results[1].committed().flips, 0);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn edit_scratch_refusal_is_distinct_from_failed_validation() {
        let (device, queue) = support::device();
        let demo = Demo::new(&device, WorkgroupConfig::linear(LANES));
        let first = demo.run(&device, &queue);
        demo.verify(&first);
        let mut words = demo.topology.words().to_vec();
        words[HEADER_WORDS + 14] = INVALID; // only the edit base is bad
        queue.write_buffer(demo.gpu.mesh(), 0, bytemuck::cast_slice(&words));
        queue.write_buffer(&demo.uv, 0, bytemuck::cast_slice(&demo.corners));
        let out = demo.run(&device, &queue);
        assert!(out.reports.iter().all(ValidationReport::valid));
        assert_eq!(
            FlipReport::from_words(&out.results[0].edit),
            Some(FlipReport::RefusedLayout)
        );
        assert_eq!(out.results[1].committed().flips, 0);
        assert_eq!(out.attributes, first.attributes);
        assert_eq!(out.corners, demo.corners);
        assert_eq!(out.topology, words);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn refuses_bad_inputs_after_success_on_the_same_buffers() {
        let (device, queue) = support::device();
        let demo = Demo::new(&device, WorkgroupConfig::linear(LANES));
        let first = demo.run(&device, &queue);
        demo.verify(&first);
        for (word, corrupt, expected) in [
            (HEADER_WORDS, 0, ValidationStatus::Refused),
            (
                HEADER_WORDS + CLAIM_BASE_WORD,
                INVALID,
                ValidationStatus::InsufficientScratch,
            ),
            (
                demo.topology.layout().meshes()[0].ev as usize,
                INVALID,
                ValidationStatus::InvalidTopology,
            ),
        ] {
            // Restore the original desirable diagonal but keep dirty
            // results and scratch. No bad mesh may be edited.
            let mut words = demo.topology.words().to_vec();
            words[word] = corrupt;
            queue.write_buffer(demo.gpu.mesh(), 0, bytemuck::cast_slice(&words));
            queue.write_buffer(&demo.uv, 0, bytemuck::cast_slice(&demo.corners));
            let out = demo.run(&device, &queue);
            assert_eq!(out.reports[0].status(), expected);
            assert!(out.reports[1].valid());
            assert_eq!(out.results[0], MeshResult::default());
            assert_eq!(out.results[1].new_current, 1);
            assert_eq!(out.attributes, first.attributes);
            assert_eq!(out.corners, demo.corners);
            assert_eq!(out.topology, words);
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn failed_reduction_cannot_authorize_an_edit() {
        let (device, queue) = support::device();
        let demo = Demo::new(
            &device,
            WorkgroupConfig::linear(LANES).with_scratch_words(LANES),
        );
        let out = demo.run(&device, &queue);
        assert!(out.reports.iter().all(ValidationReport::valid));
        assert_eq!(out.corners, demo.corners);
        assert_eq!(out.topology, demo.topology.words());
        for result in out.results {
            for summary in [result.before, result.after] {
                assert_eq!(
                    SummaryReport::from_words(&summary),
                    Some(SummaryReport::InsufficientScratch {
                        missing_words: LANES
                    })
                );
            }
            assert_eq!(result.edit, [0; FlipReport::WORDS]);
            assert_eq!(result.old_current | result.new_current, 0);
        }
    }
}
