//! Host-side dispatch, resource lifetime, growth and report readback.
#[path = "../examples/support/buffers.rs"]
mod buffers;
use pecania::wgpu::{self, BufferUsages as Usage, util::DeviceExt};
use pecania::workgroup::{
    BuildReport, Counts, DESC_WORDS, GridError, HEADER_WORDS, INVALID, LegalizationReport,
    SummaryReport, ValidationStatus,
    gpu::{GpuBatch, ReadbackError, SetupError, Summarizer, TriangleBuilder},
};
use std::{
    future::Future,
    pin::pin,
    task::{Context, Waker},
};

fn quads(device: &wgpu::Device, queue: &wgpu::Queue, n: usize) -> GpuBatch {
    let mut encoder = device.create_command_encoder(&Default::default());
    let caps = Counts {
        vertices: 4,
        edges: 5,
        faces: 2,
    };
    let gpu = GpuBatch::allocate_empty(device, &mut encoder, &vec![caps; n]).unwrap();
    if n == 0 {
        submit(device, queue, encoder);
        return gpu;
    }
    let buffer = |data: &[u32]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(data),
            usage: Usage::STORAGE,
        })
    };
    let counts = buffer(&[4, 2].repeat(n));
    let indices = buffer(&[0, 1, 2, 0, 2, 3].repeat(n));
    let build = TriangleBuilder::new(device, 64)
        .unwrap()
        .for_batch(&gpu, &counts, &indices)
        .unwrap();
    let mut copy = build.prepare_readback().unwrap();
    build.encode(&mut encoder);
    copy.encode(&mut encoder).unwrap();
    submit(device, queue, encoder);
    assert_eq!(
        copy.try_readback().unwrap().unwrap(),
        vec![
            BuildReport::Built {
                counts: caps,
                revision: 1
            };
            n
        ]
    );
    gpu
}

fn submit(device: &wgpu::Device, queue: &wgpu::Queue, encoder: wgpu::CommandEncoder) {
    let index = queue.submit([encoder.finish()]).expect("native submission");
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(index),
            timeout: Some(std::time::Duration::from_secs(30)),
        })
        .unwrap();
}

#[test]
#[ignore = "requires a GPU adapter"]
fn snapshots_survive_overwrite_and_keep_individual_refusals() {
    let (device, queue) = buffers::device().unwrap();
    let gpu = quads(&device, &queue, 2);
    let points = [[0i32, 0], [2, 0], [3, 2], [0, 1]].repeat(2);
    let xy = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        usage: Usage::STORAGE,
        contents: bytemuck::cast_slice(&points),
    });
    let summary = gpu.summarize().unwrap();
    let edit = gpu.legalize(&xy).unwrap();
    let validate = gpu.validate().unwrap();
    let mut before = summary.prepare_readback().unwrap();
    let mut after = summary.prepare_readback().unwrap();
    let mut changes = edit.prepare_readback().unwrap();
    let mut checks = validate.prepare_readback().unwrap();
    for round in 0..3 {
        let at = HEADER_WORDS + DESC_WORDS;
        let word = if round == 1 {
            INVALID
        } else {
            gpu.layout().meshes()[1].ev
        };
        queue.write_buffer(gpu.mesh(), (4 * at) as u64, &word.to_le_bytes());
        let mut encoder = device.create_command_encoder(&Default::default());
        summary.encode(&mut encoder);
        before.encode(&mut encoder).unwrap();
        edit.encode(&mut encoder);
        changes.encode(&mut encoder).unwrap();
        validate.encode(&mut encoder);
        checks.encode(&mut encoder).unwrap();
        summary.encode(&mut encoder);
        after.encode(&mut encoder).unwrap();
        submit(&device, &queue, encoder);
        let new = after.try_readback().unwrap().unwrap();
        let old = pollster::block_on(before.readback()).unwrap();
        let reports = changes.try_readback().unwrap().unwrap();
        let valid = pollster::block_on(checks.readback()).unwrap();
        for m in 0..2 {
            if m == 1 && round == 1 {
                assert_eq!(old[m], SummaryReport::Refused);
                assert_eq!(new[m], SummaryReport::Refused);
                assert_eq!(reports[m], LegalizationReport::Refused(GridError::Layout));
                assert_eq!(valid[m].status(), ValidationStatus::Refused);
            } else {
                assert!(
                    matches!(old[m], SummaryReport::Ready(s) if s.revision == 1 + u32::from(round > 0))
                );
                assert!(matches!(new[m], SummaryReport::Ready(s) if s.revision == 2));
                assert!(matches!(reports[m], LegalizationReport::Converged(r)
                    if r.revision == 2 && r.flips == u32::from(round == 0)));
                assert!(valid[m].valid());
            }
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn abandoned_recordings_dropped_futures_and_bad_slots_allow_reuse() {
    let (device, queue) = buffers::device().unwrap();
    let gpu = quads(&device, &queue, 2);
    let pass = gpu.summarize().unwrap();
    let mut copy = pass.prepare_readback().unwrap();
    assert!(matches!(
        copy.try_readback(),
        Err(ReadbackError::NotEncoded)
    ));
    for finish in [false, true] {
        let mut encoder = device.create_command_encoder(&Default::default());
        copy.encode(&mut encoder).unwrap();
        assert!(matches!(
            copy.encode(&mut encoder),
            Err(ReadbackError::Busy)
        ));
        assert_eq!(copy.try_readback().unwrap(), None);
        if finish {
            drop(encoder.finish());
        } else {
            drop(encoder);
        }
        assert!(matches!(copy.try_readback(), Err(ReadbackError::Canceled)));
    }

    let mut encoder = device.create_command_encoder(&Default::default());
    pass.encode(&mut encoder);
    encoder.clear_buffer(pass.reports(), SummaryReport::BYTES as u64, None);
    copy.encode(&mut encoder).unwrap();
    submit(&device, &queue, encoder);
    assert!(matches!(
        copy.try_readback(),
        Err(ReadbackError::InvalidReport { mesh: 1 })
    ));

    let mut encoder = device.create_command_encoder(&Default::default());
    pass.encode(&mut encoder);
    copy.encode(&mut encoder).unwrap();
    // Dropping another pending readback before submission is harmless.
    let mut discarded = pass.prepare_readback().unwrap();
    discarded.encode(&mut encoder).unwrap();
    drop(discarded);
    drop(pass);
    drop(gpu);
    {
        let mut pending = pin!(copy.readback());
        assert!(
            pending
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
    }
    submit(&device, &queue, encoder);
    assert_eq!(pollster::block_on(copy.readback()).unwrap().len(), 2);
    assert!(matches!(
        pollster::block_on(copy.readback()),
        Err(ReadbackError::NotEncoded)
    ));
}

#[test]
#[ignore = "requires a GPU adapter"]
fn copies_only_the_written_prefix_and_skips_empty_bindings() {
    let (device, queue) = buffers::device().unwrap();
    let query = Summarizer::new(&device, 64).unwrap();
    let storage = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: SummaryReport::BYTES as u64,
        usage: Usage::STORAGE,
        mapped_at_creation: false,
    });
    let gpu = quads(&device, &queue, 1);
    let pass = query
        .prepare_into(gpu.layout(), gpu.mesh(), &storage)
        .unwrap();
    assert!(matches!(
        pass.prepare_readback(),
        Err(SetupError::MissingCopyUsage {
            resource: "reports"
        })
    ));
    let empty = quads(&device, &queue, 0);
    let skip = query
        .prepare_into(empty.layout(), empty.mesh(), &storage)
        .unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    let mut copy = skip.prepare_readback().unwrap();
    skip.encode(&mut encoder);
    copy.encode(&mut encoder).unwrap();
    assert_eq!(copy.try_readback().unwrap(), Some(vec![]));
    copy.encode(&mut encoder).unwrap();
    assert!(pollster::block_on(copy.readback()).unwrap().is_empty());

    let output = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: &[0xff; 3 * SummaryReport::BYTES],
        usage: Usage::STORAGE | Usage::COPY_SRC,
    });
    let pass = query
        .prepare_into(gpu.layout(), gpu.mesh(), &output)
        .unwrap();
    let mut copy = pass.prepare_readback().unwrap();
    pass.encode(&mut encoder);
    copy.encode(&mut encoder).unwrap();
    let words = buffers::finish(&device, &queue, encoder, &[&output]).unwrap();
    assert_eq!(
        &words[SummaryReport::WORDS..],
        &[INVALID; 2 * SummaryReport::WORDS]
    );
    assert_eq!(
        copy.try_readback().unwrap().unwrap(),
        [SummaryReport::from_words(&words[..SummaryReport::WORDS]).unwrap()]
    );
}

#[test]
#[ignore = "requires a native GPU adapter"]
fn discard_the_pending_copy_on_a_failed_submission() {
    let (device, queue) = buffers::device().unwrap();
    let gpu = quads(&device, &queue, 1);
    let pass = gpu.summarize().unwrap();
    let mut copy = pass.prepare_readback().unwrap();
    let record = |copy: &mut pecania::workgroup::gpu::ReportReadback<SummaryReport>| {
        let mut encoder = device.create_command_encoder(&Default::default());
        pass.encode(&mut encoder);
        copy.encode(&mut encoder).unwrap();
        encoder
    };
    submit(&device, &queue, record(&mut copy));
    assert!(matches!(
        copy.try_readback().unwrap().unwrap()[0],
        SummaryReport::Ready(_)
    ));

    // Even a failed submission can trigger the deferred map. Never use
    // that mapping as proof of submission or consume a previous snapshot.
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut encoder = record(&mut copy);
    let other = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 4,
        usage: Usage::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.clear_buffer(&other, 0, None);
    let commands = encoder.finish();
    other.destroy();
    let failed = queue.submit([commands]);
    assert!(pollster::block_on(scope.pop()).is_some());
    assert!(failed.is_none());
    drop(copy);

    queue.write_buffer(gpu.mesh(), 0, &0u32.to_le_bytes());
    let mut copy = pass.prepare_readback().unwrap();
    submit(&device, &queue, record(&mut copy));
    assert_eq!(
        copy.try_readback().unwrap().unwrap(),
        [SummaryReport::Refused]
    );
}

#[test]
#[ignore = "requires a GPU adapter"]
fn growth_checks_aliases_then_moves_two_meshes_and_their_attributes() {
    use pecania::{
        ElementKind,
        workgroup::gpu::{AttributeCopy, GrowthError},
    };
    let (d, q) = buffers::device().unwrap();
    let batch = quads(&d, &q, 2);
    let array = |data: &[u32]| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            usage: Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
            contents: bytemuck::cast_slice(data),
        })
    };
    let source = array(&[1, 2, 3, 4, 5, 6, 7, 8]);
    let dest = array(&[99; 12]);
    let capacities = [Counts {
        vertices: 6,
        edges: 8,
        faces: 4,
    }; 2];
    let copy = AttributeCopy {
        kind: ElementKind::Vertex,
        row_bytes: 4,
        source: &source,
        destination: &dest,
    };
    assert!(matches!(
        batch.prepare_growth(
            &capacities,
            &[AttributeCopy {
                destination: &source,
                ..copy
            }]
        ),
        Err(GrowthError::Attribute {
            error: SetupError::AliasedBuffers,
            ..
        })
    ));
    assert!(matches!(
        batch.prepare_growth(&capacities, &[copy, copy]),
        Err(GrowthError::Attribute {
            error: SetupError::AliasedBuffers,
            ..
        })
    ));
    let mut e = d.create_command_encoder(&Default::default());
    let next = batch
        .prepare_growth(&capacities, &[copy])
        .unwrap()
        .encode(&mut e);
    let check = next.validate().unwrap();
    let mut result = check.prepare_readback().unwrap();
    check.encode(&mut e);
    result.encode(&mut e).unwrap();
    assert_eq!(
        buffers::finish(&d, &q, e, &[&dest]).unwrap(),
        [1, 2, 3, 4, 99, 99, 5, 6, 7, 8, 99, 99]
    );
    let reports = result.try_readback().unwrap().unwrap();
    assert_eq!(reports.len(), 2);
    assert!(
        reports
            .iter()
            .all(|r| r.status() == ValidationStatus::Valid)
    );
}

// This exercises wgpu resource lifetimes, staged fallback and the public
// one-shot and retained dispatch APIs. The triangle predicates run in Niffer.
#[test]
#[ignore = "requires 20 storage bindings per shader stage"]
fn boolean_workspace_preserves_earlier_outputs_and_supports_staged_fallback() {
    use BooleanStatus::{Capacity, Indexed, NoPair};
    use pecania::workgroup::{
        BooleanOp, BooleanOrigin, BooleanStatus, PairJob,
        gpu::{BooleanOptions, BooleanWorkspace, Preparation},
    };
    let (d, q) = buffers::device_with_limits(wgpu::Limits {
        max_storage_buffers_per_shader_stage: 20,
        ..Default::default()
    })
    .unwrap();
    let storage = |contents: &[u8]| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            usage: Usage::STORAGE,
            contents,
        })
    };
    // Transverse, coplanar, narrow, contained, disjoint and interior-loop
    // pairs from the original production dispatch regression.
    let bounds: [([f32; 3], [f32; 3]); 7] = [
        ([0.; 3], [2.; 3]),
        ([1., 0.5, 0.25], [3., 2.5, 2.25]),
        ([1., 0., 0.], [3., 2., 2.]),
        ([2. - 1. / 65536., 0.5, 0.25], [3., 2.5, 2.25]),
        ([0.25; 3], [1.; 3]),
        ([3.; 3], [4.; 3]),
        ([1.75, 0.125, 0.75], [2.25, 0.5, 1.]),
    ];
    let points = bounds.map(|(lo, hi)| {
        std::array::from_fn::<_, 8, _>(|i| {
            let [x, y, z] = [0, 1, 2].map(|j| if i & (1 << j) == 0 { lo[j] } else { hi[j] });
            [x, y, z, 1.]
        })
    });
    let faces = [
        0u32, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 4, 2, 2, 4, 6, 1, 3, 5, 5, 3, 7, 0, 1, 4, 1, 5,
        4, 2, 6, 3, 3, 6, 7,
    ];
    let jobs = [1, 2, 3, 4, 5, 6, 1]
        .into_iter()
        .enumerate()
        .map(|(i, b)| PairJob::new(0, b, if i == 6 { 2 } else { 1 }, 1).words())
        .collect::<Vec<_>>();
    let input = storage(bytemuck::cast_slice(&jobs));
    let mut e = d.create_command_encoder(&Default::default());
    let gpu = GpuBatch::allocate_empty(
        &d,
        &mut e,
        &[Counts {
            vertices: 8,
            edges: 18,
            faces: 12,
        }; 7],
    )
    .unwrap();
    let build = TriangleBuilder::new(&d, 64)
        .unwrap()
        .for_batch(
            &gpu,
            &storage(bytemuck::cast_slice(&[8u32, 12].repeat(7))),
            &storage(bytemuck::cast_slice(&faces.repeat(7))),
        )
        .unwrap();
    let mut built = build.prepare_readback().unwrap();
    build.encode(&mut e);
    built.encode(&mut e).unwrap();
    submit(&d, &q, e);
    assert!(
        built
            .try_readback()
            .unwrap()
            .unwrap()
            .iter()
            .all(|r| matches!(r, BuildReport::Built { .. }))
    );
    let positions = gpu
        .positions(&storage(bytemuck::cast_slice(&points)))
        .unwrap();
    let solid = gpu
        .prepare_geometry(&positions, Preparation::new(12))
        .unwrap()
        .validate_solid()
        .unwrap();
    let mut e = d.create_command_encoder(&Default::default());
    positions.mark_written(&mut e);
    solid.encode_capture(&mut e);
    solid.encode_validation(&mut e);
    assert!(matches!(
        solid.intersections(solid.reports(), 1, 256),
        Err(SetupError::AliasedBuffers)
    ));
    let cuts = || solid.intersections(&input, 7, 256).unwrap();
    let mut workspace = cuts().into_workspace();
    let fast = BooleanOptions::fast();
    let op = BooleanOp::Difference;
    let pair = cuts().encode_pair(&mut e, 24, fast).unwrap();
    let retained = pair.construct(op, 96).unwrap().encode(&mut e);
    let direct = workspace.encode_one(&mut e, 24, fast, op, 96).unwrap();
    assert!(direct.is_single_dispatch());
    let short = workspace.encode_one(&mut e, 24, fast, op, 1).unwrap();
    let verified = workspace
        .encode_one(&mut e, 24, BooleanOptions::default(), op, 96)
        .unwrap();
    assert!(!verified.is_single_dispatch());
    let mut copies = [&retained, &*direct, &*short, &*verified].map(|mesh| {
        let mut copy = mesh.prepare_readback().unwrap();
        copy.encode(&mut e).unwrap();
        copy
    });
    submit(&d, &q, e);
    let [reference, actual, small, staged] = copies
        .each_mut()
        .map(|r| r.try_readback().unwrap().unwrap());
    assert_eq!(actual, reference);
    assert!(
        actual[..6].iter().all(|r| r.status == Indexed),
        "{actual:?}"
    );
    assert_eq!(actual[6].status, NoPair);
    assert_eq!(small[0].status, Capacity);
    assert_eq!(staged[0].status, Indexed);
    assert_eq!(staged[6].status, NoPair);

    // Read the first output after both scratch reuse and a failed
    // construction. A matching report alone would miss overwritten donors.
    let words = buffers::finish(
        &d,
        &q,
        d.create_command_encoder(&Default::default()),
        &[
            direct.positions(),
            direct.triangles(),
            direct.origins(),
            direct.faces(),
        ],
    )
    .unwrap();
    let layout = direct.layout();
    let stride = layout.face_bytes() as usize / 4;
    let (xyz, words) = words.split_at(7 * 96 * 12);
    let (triangles, words) = words.split_at(7 * 96 * 3);
    let (origins, donors) = words.split_at(7 * 96);
    // Signed volumes of [0,2]^3 less the analytic overlap of each box.
    let expected = [
        8. - 1.5 * 1.75,
        4.,
        8. - 1.5 * 1.75 / 65536.,
        8. - 0.75_f64.powi(3),
        8.,
        8. - 0.25 * 0.375 * 0.25,
    ];
    for (slot, volume) in expected.into_iter().enumerate() {
        let report = &actual[slot];
        let rows = &donors[slot * 24 * stride..][..24 * stride];
        let mut six_volume = 0.;
        for i in 0..report.faces as usize {
            let face = slot * 96 + i;
            let origin = BooleanOrigin(origins[face]);
            let source = origin.source_face() as usize;
            assert!(source < 24);
            let operand = if source < 12 { 0 } else { slot + 1 };
            let parent = &faces[3 * (source % 12)..][..3];
            let corners = origin.corners(layout, rows).unwrap();
            let [a, b, c] = std::array::from_fn(|j| {
                let id = triangles[face * 3 + j] as usize;
                assert!(id < report.vertices as usize);
                let k = (slot * 96 * 3 + id) * 4;
                let corner = corners[j];
                assert_eq!(xyz[k..k + 3], corner.position.map(f32::to_bits));
                assert!((corner.weights.iter().sum::<f32>() - 1.).abs() < 2e-6);
                for axis in 0..3 {
                    let rebuilt = parent
                        .iter()
                        .zip(corner.weights)
                        .map(|(&index, w)| points[operand][index as usize][axis] * w)
                        .sum::<f32>();
                    assert!(
                        (rebuilt - corner.position[axis]).abs() < 2e-6,
                        "slot {slot}, face {i}, corner {j}, axis {axis}"
                    );
                }
                corner.position.map(f64::from)
            });
            six_volume += a[0] * (b[1] * c[2] - b[2] * c[1])
                + a[1] * (b[2] * c[0] - b[0] * c[2])
                + a[2] * (b[0] * c[1] - b[1] * c[0]);
        }
        assert!(
            (six_volume / 6. - volume).abs() < 2e-6,
            "slot {slot}, got {}",
            six_volume / 6.
        );
    }

    // Reverse the jobs so the first slot must report NoPair after holding
    // a valid mesh. Compare the new reports and live data with a fresh run.
    let reversed: Vec<_> = jobs.iter().rev().copied().collect();
    let batch = |jobs: &[[u32; 4]]| {
        let input = storage(bytemuck::cast_slice(jobs));
        let plan = solid.intersections(&input, jobs.len() as u32, 256);
        plan.unwrap().into_workspace()
    };
    let mut workspace = batch(&reversed);
    let mut e = d.create_command_encoder(&Default::default());
    let mut cut = |workspace: &mut BooleanWorkspace, op, faces| {
        let mesh = workspace.encode_geometry(&mut e, 24, fast, op, faces);
        mesh.unwrap()
    };
    let fresh = cut(&mut workspace, op, 96);
    let (large, tiny) = (direct.positions().clone(), short.positions().clone());
    workspace.recycle(short.into_mesh());
    workspace.recycle(direct.into_mesh());
    let reused = cut(&mut workspace, op, 96);
    assert_eq!(reused.positions(), &large);
    let other = cut(&mut workspace, op, 96);
    assert!(![&large, &tiny].contains(&other.positions()));

    // A call that finds no match drops the spares instead of keeping them forever.
    assert_ne!(cut(&mut workspace, op, 1).positions(), &tiny);
    let staged = cut(&mut workspace, op, 96);
    let dropped = staged.positions().clone();
    workspace.recycle(staged);
    let xor = cut(&mut workspace, BooleanOp::Xor, 96);
    assert_ne!(cut(&mut workspace, op, 96).positions(), &dropped);
    drop(xor);

    // Six jobs must get new buffers even though the face capacity matches. XOR
    // makes two meshes per job, so three jobs also fill six slots.
    let mut six = batch(&reversed[1..]);
    let extra = other.positions().clone();
    six.recycle(other);
    assert_ne!(cut(&mut six, op, 96).positions(), &extra);
    let xor = cut(&mut batch(&reversed[1..4]), BooleanOp::Xor, 96);
    assert_eq!(xor.len(), 6);
    let extra = xor.positions().clone();
    six.recycle(xor);
    assert_ne!(cut(&mut six, op, 96).positions(), &extra);

    let [fresh, reused] = [&fresh, &reused].map(|mesh| {
        let mut copy = mesh.prepare_readback().unwrap();
        copy.encode(&mut e).unwrap();
        (copy, [mesh.positions(), mesh.triangles(), mesh.origins()])
    });
    let words = buffers::finish(&d, &q, e, &[fresh.1, reused.1].concat()).unwrap();
    let [fresh, reused] = [fresh.0, reused.0].map(|mut copy| copy.try_readback().unwrap().unwrap());
    assert_eq!(reused, fresh);
    assert_eq!(reused[0].status, NoPair);
    assert!(reused[1..].iter().all(|r| r.status == Indexed));
    let (before, after) = words.split_at(words.len() / 2);
    for (slot, report) in reused.iter().enumerate() {
        let (vertices, faces) = (report.vertices as usize, report.faces as usize);
        let live = [
            (slot * 96 * 12, vertices * 4),
            (7 * 96 * 12 + slot * 96 * 3, faces * 3),
            (7 * 96 * 15 + slot * 96, faces),
        ];
        for (start, length) in live {
            assert_eq!(after[start..][..length], before[start..][..length]);
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn dual_contouring_certifies_a_fitted_box() {
    use pecania::workgroup::{
        Extractor, FieldJob, FieldReport, FieldStatus, SampleGrid, gpu::Runtime,
    };
    let (device, queue) = buffers::device().unwrap();
    let mut samples = [1.0f32; 27];
    samples[13] = -1.;
    let values = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        usage: Usage::STORAGE,
        contents: bytemuck::cast_slice(&samples),
    });
    let job = FieldJob::new(
        SampleGrid::dense([3; 3], [-2.; 3], 2.),
        Extractor::DualContouring,
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    let output = Runtime::new(&device)
        .extract(&values, &[job], 12)
        .unwrap()
        .encode(&mut encoder);
    let data = buffers::finish(
        &device,
        &queue,
        encoder,
        &[output.reports(), output.positions().values()],
    )
    .unwrap();
    let r = FieldReport::from_bytes(bytemuck::cast_slice(&data[..16])).unwrap();
    assert_eq!(r.method, Extractor::DualContouring);
    assert_eq!(r.status, FieldStatus::Valid);
    assert_eq!((r.vertices, r.faces, r.components), (8, 12, 1));
    for (i, point) in data[16..48].as_chunks::<4>().0.iter().enumerate() {
        for (axis, &bits) in point[..3].iter().enumerate() {
            let sign = if i & (1 << axis) == 0 { -1. } else { 1. };
            assert!((f32::from_bits(bits) - sign * 0.498146).abs() < 0.0002);
        }
    }
}

// Build a ring with 2 * segments * sides triangles. Round coordinates to
// multiples of 1/1024 so the exact triangle tests can represent them.
fn ring(segments: u32, sides: u32) -> (Vec<[f32; 4]>, Vec<[u32; 3]>) {
    let turn = |i: u32, n: u32| f64::from(i) / f64::from(n) * std::f64::consts::TAU;
    let mut points = Vec::new();
    let mut faces = Vec::new();
    for i in 0..segments {
        for j in 0..sides {
            let (a, b) = (turn(i, segments), turn(j, sides));
            let r = 40. + 16. * b.cos();
            let p = [r * a.cos(), r * a.sin(), 16. * b.sin()].map(|x| (x * 1024.).round() / 1024.);
            points.push([p[0] as f32, p[1] as f32, p[2] as f32, 0.]);
            let at = |i: u32, j: u32| (i % segments) * sides + j % sides;
            let [p, q, r, s] = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
            faces.extend([[p, q, r], [p, r, s]]);
        }
    }
    (points, faces)
}

#[test]
#[ignore = "requires a GPU adapter"]
fn output_check_finds_one_collision_in_a_full_size_shuffled_mesh() {
    use pecania::workgroup::{CheckResult, Checks, MeshCheckReport, gpu::Runtime};
    const FACES: u32 = 65_536;
    let (device, queue) = buffers::device().unwrap();
    let (mut points, mut faces) = ring(255, 128);
    let live = [points.len() as u32, faces.len() as u32];
    // Add a four-face pyramid that pierces the 65,280-face ring.
    let v = live[0];
    points.extend([
        [55., 0.25, 0.25, 0.],
        [57., 0.25, 0.25, 0.],
        [56., 1.25, 0.25, 0.],
        [56., 0.5, 1.25, 0.],
    ]);
    faces.extend([
        [v, v + 2, v + 1],
        [v, v + 1, v + 3],
        [v + 1, v + 2, v + 3],
        [v + 2, v, v + 3],
    ]);
    let capacity = points.len() as u32;
    let pierced = [capacity, faces.len() as u32];

    // Scatter neighboring faces in the input. The step of 40,507 shares no
    // factor with 65,280, so the shuffle visits each ring face once.
    let n = live[1] as usize;
    let mut order: Vec<_> = (0..n).map(|i| i * 40_507 % n).collect();
    order.extend(n..faces.len());
    let mut slot: Vec<_> = order.iter().map(|&i| faces[i]).collect();
    slot.resize(FACES as usize, [INVALID; 3]);

    let buffer = |data: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: data,
            usage: Usage::STORAGE,
        })
    };
    let runtime = Runtime::new(&device);

    // Two slots favor 256 lanes per mesh and seven favor 128, subject to device limits.
    for slots in [2, 7] {
        let positions = buffer(bytemuck::cast_slice(&points.repeat(slots)));
        let indices = buffer(bytemuck::cast_slice(&slot.repeat(slots)));
        // Only the last slot includes the pyramid in its live counts.
        let mut sizes = vec![live; slots];
        sizes[slots - 1] = pierced;
        let counts = buffer(bytemuck::cast_slice(&sizes));
        let mesh = runtime
            .indexed_mesh(&positions, &indices, &counts, slots as u32, capacity, FACES)
            .unwrap();
        let pass = mesh.validate(Checks::ALL).unwrap();
        let mut encoder = device.create_command_encoder(&Default::default());
        pass.encode(&mut encoder);
        let words = buffers::finish(&device, &queue, encoder, &[pass.reports()]).unwrap();
        let rows: Vec<_> = bytemuck::cast_slice::<_, u8>(&words)
            .as_chunks::<{ MeshCheckReport::BYTES }>()
            .0
            .iter()
            .map(|row| MeshCheckReport::from_bytes(row).unwrap())
            .collect();

        assert_eq!(rows.len(), slots);
        for row in &rows[..slots - 1] {
            assert_eq!(row.passed(), Checks::ALL, "{row:?}");
        }
        let hit = &rows[slots - 1];
        assert_eq!(hit.failed, Checks::SELF_INTERSECTION, "{hit:?}");
        assert_eq!(hit.result(Checks::ORIENTATION), CheckResult::Unresolved);
        assert_eq!(hit.issues, MeshCheckReport::PREREQUISITE);
        // An exact scan finds nine intersecting pairs. The first pairs ring
        // face zero with the first face of the pyramid.
        assert_eq!(hit.violations(Checks::SELF_INTERSECTION), Some(9));
        assert_eq!(hit.witness(Checks::SELF_INTERSECTION), Some(0));
        assert_eq!(hit.other_face, Some(live[1]));
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn output_check_finishes_when_two_long_faces_overlap_thousands_of_boxes() {
    use pecania::workgroup::{Checks, MeshCheckReport, gpu::Runtime};
    const FACES: usize = 4_353;
    let (device, queue) = buffers::device().unwrap();

    // Both long triangles miss all 4,350 small triangles even though their
    // bounding boxes cover the entire row.
    let row = |i: usize| {
        let x = 2. * i as f32;
        [[x, 10., 0., 0.], [x + 1., 10., 0., 0.], [x, 11., 0., 0.]]
    };
    let long = |y: f32| {
        [
            [0., 100. + y, 0., 0.],
            [10_000., y, 0., 0.],
            [10_000., 1. + y, 0., 0.],
        ]
    };
    let mut triangles: Vec<_> = (0..FACES - 3).map(row).collect();
    // Spacing the two faces 256 places apart assigns both to the same lane
    // at widths of 64, 128 and 256.
    triangles.insert(4_095, long(0.));
    triangles.insert(4_351, long(2.));
    // Stretch the bounds to the largest supported coordinate, 2^30, so
    // all other box centers receive the same sort key.
    let far = (1u32 << 30) as f32;
    triangles.push([
        [far - 128., far - 128., 0., 0.],
        [far, far - 128., 0., 0.],
        [far - 128., far, 0., 0.],
    ]);
    assert_eq!(triangles.len(), FACES);

    let points = triangles.concat();
    let faces: Vec<_> = (0..FACES as u32)
        .map(|i| [3 * i, 3 * i + 1, 3 * i + 2])
        .collect();
    let buffer = |data: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: data,
            usage: Usage::STORAGE,
        })
    };
    let sizes = [points.len() as u32, FACES as u32];
    let positions = buffer(bytemuck::cast_slice(&points));
    let indices = buffer(bytemuck::cast_slice(&faces));
    let counts = buffer(bytemuck::cast_slice(&sizes));
    let runtime = Runtime::new(&device);
    let mesh = runtime
        .indexed_mesh(&positions, &indices, &counts, 1, sizes[0], sizes[1])
        .unwrap();
    let pass = mesh.validate(Checks::SELF_INTERSECTION).unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    pass.encode(&mut encoder);
    let words = buffers::finish(&device, &queue, encoder, &[pass.reports()]).unwrap();
    let report = MeshCheckReport::from_bytes(bytemuck::cast_slice(&words)).unwrap();
    assert_eq!(report.passed(), Checks::SELF_INTERSECTION, "{report:?}");
}

#[test]
#[ignore = "requires a GPU adapter"]
fn weld_triangle_soup_in_source_order() {
    use pecania::workgroup::{WeldBy, WeldReport, WeldStatus, gpu::Runtime};
    let (device, queue) = buffers::device().unwrap();
    let points: [[f32; 4]; 6] = [
        [0., 0., 0., 3.],
        [1., 0., 0., 1.],
        [1., 1., 0., 1.],
        [-0., 0., 0., 7.],
        [1., 1., 0., 1.],
        [0., 1., 0., 1.],
    ];
    let rows = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        usage: Usage::STORAGE,
        contents: bytemuck::cast_slice(&points),
    });
    let runtime = Runtime::new(&device);
    let mut encoder = device.create_command_encoder(&Default::default());
    let pass = runtime.weld(&rows, 6, WeldBy::Position).unwrap();
    pass.encode(&mut encoder);
    let data = buffers::finish(
        &device,
        &queue,
        encoder,
        &[pass.reports(), pass.remap(), pass.source(), pass.unique()],
    )
    .unwrap();
    let r = WeldReport::from_bytes(bytemuck::cast_slice(&data[..4])).unwrap();
    assert_eq!((r.status, r.vertices, r.rows), (WeldStatus::Welded, 4, 6));
    assert_eq!(&data[4..10], &[0, 1, 2, 0, 2, 3]);
    assert_eq!(&data[10..14], &[0, 1, 2, 5]);
    assert_eq!(&data[16..20], &[0, 0, 0, 3f32.to_bits()]);
    assert_eq!(&data[28..32], &[0, 1f32.to_bits(), 0, 1f32.to_bits()]);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn weld_compares_full_keys_and_refuses_probe_exhaustion() {
    use pecania::workgroup::{WeldBy, WeldReport, WeldStatus, gpu::Runtime};
    // Nibe combines x and y as pcg(x + pcg(y)). Cancel that sum to
    // force one initial slot for 257 distinct records, even after resizing.
    let keys = (0..257u32)
        .map(|y| {
            let s = y.wrapping_mul(747796405).wrapping_add(2891336453);
            let v = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277803737);
            [((v >> 22) ^ v).wrapping_neg(), y, 0, 0]
        })
        .collect::<Vec<_>>();
    let (device, queue) = buffers::device().unwrap();
    let rows = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        usage: Usage::STORAGE,
        contents: bytemuck::cast_slice(&keys),
    });
    let runtime = Runtime::new(&device);
    let mut encoder = device.create_command_encoder(&Default::default());
    let small = runtime.weld(&rows, 64, WeldBy::Key).unwrap();
    let large = runtime.weld(&rows, 257, WeldBy::Key).unwrap();
    small.encode(&mut encoder);
    large.encode(&mut encoder);
    let data = buffers::finish(
        &device,
        &queue,
        encoder,
        &[small.reports(), large.reports(), small.remap()],
    )
    .unwrap();
    let ok = WeldReport::from_bytes(bytemuck::cast_slice(&data[..4])).unwrap();
    assert_eq!((ok.status, ok.vertices), (WeldStatus::Welded, 64));
    let refused = WeldReport::from_bytes(bytemuck::cast_slice(&data[4..8])).unwrap();
    assert_eq!(
        (refused.status, refused.vertices),
        (WeldStatus::ProbeLimit, 0)
    );
    assert!(refused.first_bad.is_some_and(|id| id < 257));
    assert!(data[8..].iter().copied().eq(0..64));
}

// Two triangles can cover the entire 10 by 10 grid using just its four corners.
// An out-of-range index in the second job should leave that job's data intact.
#[test]
#[ignore = "requires a GPU adapter"]
fn simplify_a_flat_square_beside_a_refused_job() {
    use pecania::workgroup::{
        SimplificationJob, SimplificationReport, SimplificationStop,
        gpu::{Runtime, SimplificationInput},
    };
    let (device, queue) = buffers::device().unwrap();
    let buffer = |contents: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            usage: Usage::STORAGE | Usage::COPY_SRC,
            contents,
        })
    };
    let points: Vec<_> = (0..121)
        .map(|v| [(v % 11) as f32, (v / 11) as f32, 2., 9.])
        .collect();
    let tags: Vec<_> = (0..121u32).map(|v| [v, 0]).collect();
    let mut list: Vec<u32> = (0..100)
        .flat_map(|cell| {
            let v = cell / 10 * 11 + cell % 10;
            [v, v + 1, v + 12, v, v + 12, v + 11]
        })
        .collect();
    let bad = [0, 1, 12, 0, 121, 11];
    list.extend(bad);
    let (points, tags) = (
        buffer(bytemuck::cast_slice(&points)),
        buffer(bytemuck::cast_slice(&tags)),
    );
    let indices = buffer(bytemuck::cast_slice(&list));
    let job = |first_index, index_count| SimplificationJob {
        first_index,
        index_count,
        vertices: 121,
        goal: 0,
        max_error: 0.1,
        permissive: false,
        avoid_contacts: false,
    };
    let source = SimplificationInput {
        positions: &points,
        tags: &tags,
        indices: &indices,
        attributes: None,
        fitted_positions: None,
    };
    let pass = Runtime::new(&device)
        .simplify(source, &[job(0, 600), job(600, 6)], 32)
        .unwrap();
    let mut copy = pass.prepare_readback().unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    pass.encode(&mut encoder);
    copy.encode(&mut encoder).unwrap();
    let data = buffers::finish(&device, &queue, encoder, &[&indices]).unwrap();
    let reports: Vec<SimplificationReport> = copy.try_readback().unwrap().unwrap();

    assert_eq!(
        (reports[0].stop, reports[0].triangles),
        (SimplificationStop::Constrained, 2)
    );
    let mut corners = data[..6].to_vec();
    corners.sort_unstable();
    corners.dedup();
    assert_eq!(corners, [0, 10, 110, 120]);
    assert_eq!(reports[1].stop, SimplificationStop::BadInput);
    assert_eq!(data[600..], bad);
}

// Equal costs inside the flat grid make more than 100 edits depend on one
// another in sequence. Even with these long chains, the first round should
// remove thousands of triangles.
#[test]
#[ignore = "requires a GPU adapter"]
fn simplify_a_large_flat_grid_in_few_rounds() {
    use pecania::workgroup::SimplificationStop;

    // Each of the 256 × 256 cells contributes two triangles, for 131,072 in
    // all.
    let (stop, triangles) = simplify_grid(256, 256, |_| 0., 65_536, 1);
    assert_eq!(stop, SimplificationStop::Budget);
    assert!(triangles < 110_000, "{triangles} triangles left");
    let (stop, triangles) = simplify_grid(256, 256, |_| 0., 65_536, 4);
    assert_eq!(stop, SimplificationStop::Reached);
    assert!(triangles <= 65_536, "{triangles} triangles left");
}

// Each fold is taller and more expensive to simplify than the one before it. A round
// should still remove many triangles across the strip.
#[test]
#[ignore = "requires a GPU adapter"]
fn simplify_a_folded_strip_in_few_rounds() {
    use pecania::workgroup::SimplificationStop;

    let fold = |x: u32| (0.1 + 0.001 * x as f32) * if x.is_multiple_of(2) { 1. } else { -1. };
    // The 512 cells contain 1,024 triangles before simplification.
    let (stop, triangles) = simplify_grid(512, 1, fold, 1, 1);
    assert_eq!(stop, SimplificationStop::Budget);
    assert!(triangles < 850, "{triangles} triangles left");
    let (stop, triangles) = simplify_grid(512, 1, fold, 256, 9);
    assert_eq!(
        stop,
        SimplificationStop::Reached,
        "{triangles} triangles left"
    );
    assert!(triangles <= 256, "{triangles} triangles left");
}

// Sets the grid height to `lift(x)` in each column and simplifies the grid.
// Returns the stopping reason and the remaining triangle count.
fn simplify_grid(
    width: u32,
    height: u32,
    lift: impl Fn(u32) -> f32,
    goal: u32,
    rounds: u32,
) -> (pecania::workgroup::SimplificationStop, u32) {
    use pecania::workgroup::{
        SimplificationJob, SimplificationReport,
        gpu::{Runtime, SimplificationInput},
    };
    let row = width + 1;
    let vertices = row * (height + 1);
    let (device, queue) = buffers::device().unwrap();
    let buffer = |contents: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            usage: Usage::STORAGE | Usage::COPY_SRC,
            contents,
        })
    };
    let points: Vec<_> = (0..vertices)
        .map(|v| [(v % row) as f32, (v / row) as f32, lift(v % row), 0.])
        .collect();
    let tags: Vec<_> = (0..vertices).map(|v| [v, 0]).collect();
    let list: Vec<u32> = (0..width * height)
        .flat_map(|cell| {
            let v = cell / width * row + cell % width;
            [v, v + 1, v + row + 1, v, v + row + 1, v + row]
        })
        .collect();
    let (points, tags) = (
        buffer(bytemuck::cast_slice(&points)),
        buffer(bytemuck::cast_slice(&tags)),
    );

    let indices = buffer(bytemuck::cast_slice(&list));
    let source = SimplificationInput {
        positions: &points,
        tags: &tags,
        indices: &indices,
        attributes: None,
        fitted_positions: None,
    };
    let job = SimplificationJob {
        first_index: 0,
        index_count: list.len() as u32,
        vertices,
        goal,
        max_error: 10.,
        permissive: false,
        avoid_contacts: false,
    };
    let pass = Runtime::new(&device)
        .simplify(source, &[job], rounds)
        .unwrap();

    let mut copy = pass.prepare_readback().unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    pass.encode(&mut encoder);
    copy.encode(&mut encoder).unwrap();
    buffers::finish(&device, &queue, encoder, &[&indices]).unwrap();
    let reports: Vec<SimplificationReport> = copy.try_readback().unwrap().unwrap();
    (reports[0].stop, reports[0].triangles)
}

#[test]
#[ignore = "requires a GPU adapter"]
fn weld_repeated_lattice_keys() {
    use pecania::workgroup::{WeldBy, WeldReport, WeldStatus, gpu::Runtime};
    let keys = (0..1027u32)
        .map(|i| {
            let k = i % 300;
            [k % 10, k / 10 % 10, k / 100, 0]
        })
        .collect::<Vec<_>>();
    let (device, queue) = buffers::device().unwrap();
    let rows = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        usage: Usage::STORAGE,
        contents: bytemuck::cast_slice(&keys),
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    let pass = Runtime::new(&device)
        .weld(&rows, 1027, WeldBy::Key)
        .unwrap();
    pass.encode(&mut encoder);
    let data = buffers::finish(
        &device,
        &queue,
        encoder,
        &[pass.reports(), pass.remap(), pass.source()],
    )
    .unwrap();
    let r = WeldReport::from_bytes(bytemuck::cast_slice(&data[..4])).unwrap();
    assert_eq!((r.status, r.vertices), (WeldStatus::Welded, 300));
    assert!(data[4..1031].iter().copied().eq((0..1027).map(|i| i % 300)));
    assert!(data[1031..1331].iter().copied().eq(0..300));
}

#[test]
#[ignore = "requires a GPU adapter"]
fn device_extraction_crosses_tile_boundaries() {
    use pecania::workgroup::{
        Extractor, FieldJob, FieldReport, FieldStatus, SampleGrid, gpu::Runtime,
    };
    let (device, queue) = buffers::device().unwrap();
    let runtime = Runtime::new(&device);
    let upload = |samples: &[f32]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            usage: Usage::STORAGE,
            contents: bytemuck::cast_slice(samples),
        })
    };
    // Exactly one xy layer per tile. Poison stride gaps and split the
    // eight incident cells across two workgroups.
    let mut grid = SampleGrid::dense([32, 32, 5], [-16., -16., -2.], 1.);
    grid.offset = 7;
    grid.row = 35;
    grid.layer = 1123;
    grid.generation = 77;
    let mut samples = vec![f32::NAN; grid.required_values().unwrap() as usize];
    for z in 0..5 {
        for y in 0..32 {
            let start = 7 + 1123 * z + 35 * y;
            samples[start..start + 32].fill(1.);
        }
    }
    samples[7 + 1123 * 2 + 35 * 16 + 16] = -1.;
    let values = upload(&samples);
    for (method, nv, nf) in [
        (Extractor::MarchingCubes, 6, 8),
        (Extractor::SurfaceNets, 8, 12),
        (Extractor::DualContouring, 8, 12),
    ] {
        let mut encoder = device.create_command_encoder(&Default::default());
        let job = FieldJob::new(grid, method);
        let small = runtime
            .extract(&values, &[job], 12)
            .unwrap()
            .encode(&mut encoder);
        let wide = runtime
            .extract_device(&values, job, 12)
            .unwrap()
            .encode(&mut encoder);
        let data = buffers::finish(
            &device,
            &queue,
            encoder,
            &[
                small.reports(),
                small.positions().values(),
                small.triangles(),
                wide.reports(),
                wide.positions().values(),
                wide.triangles(),
            ],
        )
        .unwrap();
        let (a, b) = data.split_at(16 + 48 + 36);
        let r = FieldReport::from_bytes(bytemuck::cast_slice(&b[..16])).unwrap();
        assert_eq!(r.status, FieldStatus::Valid, "{r:?}");
        assert_eq!(
            (
                r.method,
                r.generation,
                r.samples,
                r.active_cells,
                r.components
            ),
            (method, 77, 5120, 8, 1)
        );
        assert_eq!((r.vertices, r.faces), (nv, nf));
        assert_eq!(a[0], 12);
        let points = 16 + 4 * nv as usize;
        let triangles = 64 + 3 * nf as usize;
        assert_eq!(a[16..points], b[16..points]);
        assert_eq!(a[64..triangles], b[64..triangles]);
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn device_extraction_large_grid_and_refusals() {
    use pecania::workgroup::{
        Extractor, FieldJob, FieldReport, FieldStatus, SampleGrid, gpu::Runtime,
    };
    let (device, queue) = buffers::device().unwrap();
    let runtime = Runtime::new(&device);
    let grid = SampleGrid::dense([65; 3], [0.; 3], 1.);
    let extract = |samples: &[f32], cap, method| {
        let job = FieldJob::new(grid, method);
        let values = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            usage: Usage::STORAGE,
            contents: bytemuck::cast_slice(samples),
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        let out = runtime
            .extract_device(&values, job, cap)
            .unwrap()
            .encode(&mut encoder);
        let data = buffers::finish(&device, &queue, encoder, &[out.reports()]).unwrap();
        FieldReport::from_bytes(bytemuck::cast_slice(&data)).unwrap()
    };
    let run = |samples: &[f32], cap| extract(samples, cap, Extractor::SurfaceNets);
    let mut values = vec![1f32; 274625];
    values[4291] = -1.;
    values[270333] = -1.;
    for (method, nv, nf) in [
        (Extractor::MarchingCubes, 12, 16),
        (Extractor::SurfaceNets, 16, 24),
        (Extractor::DualContouring, 16, 24),
    ] {
        let r = extract(&values, 24, method);
        assert_eq!(r.status, FieldStatus::Valid, "{r:?}");
        assert_eq!(
            (r.samples, r.vertices, r.faces, r.components),
            (274625, nv, nf, 2)
        );
    }
    assert_eq!(run(&values, 23).required_capacity(), Some(24));
    values[274624] = 0.;
    let clipped = run(&values, 24);
    assert_eq!(
        (clipped.status, clipped.first, clipped.ties),
        (FieldStatus::Clipped, Some(274624), 1)
    );
    values[1024] = f32::NAN;
    let bad = run(&values, 24);
    assert_eq!(
        (bad.status, bad.first, bad.ties, bad.active_cells),
        (FieldStatus::BadSample, Some(1024), 1, 0)
    );
    assert_eq!(run(&values[..274624], 24).status, FieldStatus::InvalidGrid);

    values.fill(1.);
    let empty = run(&values, 1);
    assert_eq!(
        (empty.status, empty.vertices, empty.faces, empty.components),
        (FieldStatus::Valid, 0, 0, 0)
    );
    // Opposite negative corners of the cell at (1,1,1) produce two sheets.
    values[4291] = -1.;
    values[8582] = -1.;
    values[270333] = 0.; // A remote tie must survive the contour refusal.
    let split = run(&values, 1);
    assert_eq!(
        (
            split.status,
            split.first,
            split.multiple,
            split.active_cells
        ),
        (FieldStatus::Multiple, Some(4291), 1, 15)
    );
    assert_eq!((split.vertices, split.faces, split.ties), (0, 0, 1));
}

#[test]
#[ignore = "requires a GPU adapter"]
fn device_sort_is_stable_across_blocks_and_reusable() {
    use pecania::workgroup::gpu::Runtime;
    // Force multiple grid dimensions, with a partial final block and equal
    // keys spanning blocks. Restrict only the planner's dispatch limit.
    let (device, queue) = buffers::device_with_limits(wgpu::Limits {
        max_compute_workgroups_per_dimension: 4,
        ..Default::default()
    })
    .unwrap();
    let runtime = Runtime::new(&device);
    let count = 64 * 23 + 11;
    let buffer = |n: u32| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4 * u64::from(n),
            usage: Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
            mapped_at_creation: false,
        })
    };
    let keys = buffer(count);
    let ids = buffer(count);
    assert!(matches!(
        runtime.sort_indices(&keys, &keys, count),
        Err(SetupError::AliasedBuffers)
    ));
    assert!(matches!(
        runtime.sort_indices(&keys, &buffer(count - 1), count),
        Err(SetupError::TooShort { .. })
    ));
    let plan = runtime.plan_sort_indices(count).unwrap();
    let words = u32::try_from(plan.workspace_bytes() / 4).unwrap();
    assert!(matches!(
        plan.bind(&keys, &ids, Some(&buffer(words - 1))),
        Err(SetupError::TooShort {
            resource: "sort workspace",
            ..
        })
    ));
    let scratch = buffer(words);
    let sort = plan.bind(&keys, &ids, Some(&scratch)).unwrap();
    let other_ids = buffer(count);
    let other_sort = plan.bind(&keys, &other_ids, Some(&scratch)).unwrap();
    assert!(sort.dispatch_count() > 1);
    let empty = runtime.sort_indices(&keys, &ids, 0).unwrap();
    assert_eq!(empty.dispatch_count(), 0);
    for seed in [1u32, 17] {
        let input: Vec<_> = (0..count)
            .map(|i| ((i * seed) % 37).wrapping_mul(0x9e3779b9))
            .collect();
        let mut expected: Vec<_> = (0..count).collect();
        expected.sort_by_key(|&id| input[id as usize]);
        queue.write_buffer(&keys, 0, bytemuck::cast_slice(&input));
        let mut encoder = device.create_command_encoder(&Default::default());
        sort.encode(&mut encoder);
        other_sort.encode(&mut encoder);
        empty.encode(&mut encoder);
        let output = buffers::finish(&device, &queue, encoder, &[&ids, &other_ids, &keys]).unwrap();
        assert_eq!(&output[..count as usize], expected);
        assert_eq!(&output[count as usize..2 * count as usize], expected);
        assert_eq!(&output[2 * count as usize..], input);
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn indexed_searches_match_a_full_scan_in_any_file_order_and_after_a_refit() {
    use pecania::workgroup::{
        PointJob, PreparedReport, QueryHit, QueryStatus, RayHit, RayJob, gpu::Preparation,
    };
    const JOBS: usize = 256;
    let (device, queue) = buffers::device().unwrap();
    let buffer = |data: &[u32]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(data),
            usage: Usage::STORAGE | Usage::COPY_DST,
        })
    };

    // Store the ring twice. A stride of 501 shuffles the second copy.
    // Since 501 and 1,280 have no common factor above 1, every face appears once.
    let (mut points, faces) = ring(40, 16);
    let n = faces.len();
    let scattered: Vec<_> = (0..n).map(|i| faces[i * 501 % n]).collect();
    let capacity = Counts {
        vertices: points.len() as u32,
        edges: 3 * n as u32 / 2,
        faces: n as u32,
    };
    let mut encoder = device.create_command_encoder(&Default::default());
    let gpu = GpuBatch::allocate_empty(&device, &mut encoder, &[capacity; 2]).unwrap();
    let counts = buffer(&[capacity.vertices, capacity.faces].repeat(2));
    let indices = buffer(bytemuck::cast_slice(&[faces, scattered].concat()));
    let build = TriangleBuilder::new(&device, 64)
        .unwrap()
        .for_batch(&gpu, &counts, &indices)
        .unwrap();
    build.encode(&mut encoder);
    let values = buffer(bytemuck::cast_slice(&points.repeat(2)));
    let positions = gpu.positions(&values).unwrap();
    let surface = gpu
        .prepare_surface(&positions, Preparation::new(capacity.faces).with_refit())
        .unwrap();

    // Deform both rings after the first build to check that refitting updates the boxes.
    for epoch in [1, 2] {
        if epoch == 2 {
            for p in &mut points {
                *p = [p[0] * 0.5, p[1], p[2] + p[0] * 0.75, 0.];
            }
            queue.write_buffer(&values, 0, bytemuck::cast_slice(&points.repeat(2)));
        }
        let place = |i: usize, step: usize| (i * step % JOBS) as f32 / JOBS as f32 * 128. - 64.;
        let from = |i: usize| [place(i, 1), place(i, 37), place(i, 91)];
        let near: Vec<_> = (0..2 * JOBS)
            .flat_map(|i| PointJob::new((i / JOBS) as u32, epoch, from(i % JOBS)).words())
            .collect();
        let cast: Vec<_> = (0..2 * JOBS)
            .flat_map(|i| {
                let along = from(i % JOBS).map(|x| -x + 7.);
                RayJob::new((i / JOBS) as u32, epoch, from(i % JOBS), along).words()
            })
            .collect();
        let (near, cast) = (buffer(&near), buffer(&cast));
        let count = 2 * JOBS as u32;
        let passes = [
            surface.nearest(&near, count).unwrap(),
            surface.nearest_scan(&near, count).unwrap(),
        ];
        let rays = [
            surface.raycast(&cast, count).unwrap(),
            surface.raycast_scan(&cast, count).unwrap(),
        ];

        positions.mark_written(&mut encoder);
        surface.encode(&mut encoder);
        passes.iter().for_each(|pass| pass.encode(&mut encoder));
        rays.iter().for_each(|pass| pass.encode(&mut encoder));
        let next = device.create_command_encoder(&Default::default());
        let words = buffers::finish(
            &device,
            &queue,
            std::mem::replace(&mut encoder, next),
            &[
                surface.descriptors(),
                passes[0].reports(),
                passes[1].reports(),
                rays[0].reports(),
                rays[1].reports(),
            ],
        )
        .unwrap();

        let (reports, words) = words.split_at(2 * PreparedReport::BYTES / 4);
        for report in reports.chunks(PreparedReport::BYTES / 4) {
            let report = PreparedReport::from_bytes(bytemuck::cast_slice(report)).unwrap();
            assert_eq!(report.status, QueryStatus::Hit);
            assert_eq!(report.refitted, epoch == 2);
        }
        let rows: Vec<_> = words.chunks(QueryHit::BYTES / 4).collect();
        let [near, near_scan, cast, cast_scan] =
            std::array::from_fn(|i| &rows[i * 2 * JOBS..][..2 * JOBS]);
        let near = [near, near_scan].map(|rows| {
            let decode = |row: &&[u32]| QueryHit::from_bytes(bytemuck::cast_slice(row)).unwrap();
            rows.iter().map(decode).collect::<Vec<_>>()
        });
        let cast = [cast, cast_scan].map(|rows| {
            let decode = |row: &&[u32]| RayHit::from_bytes(bytemuck::cast_slice(row)).unwrap();
            rows.iter().map(decode).collect::<Vec<_>>()
        });

        // Compare every result field except the two work counters.
        for (i, (&hit, &scan)) in near[0].iter().zip(&near[1]).enumerate() {
            let (tested, visits) = (scan.tested, scan.visits);
            assert_eq!(hit.status, QueryStatus::Hit);
            assert_eq!(
                QueryHit {
                    tested,
                    visits,
                    ..hit
                },
                scan,
                "point {i}, epoch {epoch}"
            );
        }
        for (i, (&hit, &scan)) in cast[0].iter().zip(&cast[1]).enumerate() {
            let (tested, visits) = (scan.tested, scan.visits);
            assert_eq!(
                RayHit {
                    tested,
                    visits,
                    ..hit
                },
                scan,
                "ray {i}, epoch {epoch}"
            );
        }
        assert!(cast[0].iter().any(|hit| hit.status == QueryStatus::Hit));
        assert!(cast[0].iter().any(|hit| hit.status == QueryStatus::Empty));

        // Shuffling faces should change total nearest-point visits by at most 5%.
        let [listed, scattered] = [0, 1].map(|slot| {
            near[0][slot * JOBS..][..JOBS]
                .iter()
                .map(|h| h.visits)
                .sum::<u32>()
        });
        assert!(
            scattered.abs_diff(listed) * 20 <= listed,
            "epoch {epoch}: {listed} visits in listed order, {scattered} scattered"
        );
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn adaptive_verification_matches_a_scan_of_a_scattered_mesh() {
    use pecania::workgroup::{
        PairJob, RefinementReport, RefinementStatus, SplitPolicy,
        gpu::{Preparation, Runtime},
    };
    let (device, queue) = buffers::device().unwrap();
    let buffer = |data: &[u32]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(data),
            usage: Usage::STORAGE,
        })
    };

    // Shuffle the ring's faces. One box fits inside the tube without touching
    // it. The other crosses the surface and triggers a verification failure.
    let (mut points, faces) = ring(40, 16);
    let n = faces.len();
    let mut corners: Vec<_> = (0..n).map(|i| faces[i * 501 % n]).collect();
    let sizes = [[points.len() as u32, n as u32], [8, 12], [8, 12]];
    for (near, far) in [(36., 44.), (45., 65.)] {
        points.extend((0..8).map(|i| {
            let at = |bit: u32, low: f32, high: f32| if i & (1 << bit) == 0 { low } else { high };
            [at(0, near, far), at(1, -3., 3.5), at(2, -2.5, 3.), 0.]
        }));
        corners.extend([
            [0, 2, 1],
            [1, 2, 3],
            [4, 5, 6],
            [5, 7, 6],
            [0, 4, 2],
            [2, 4, 6],
            [1, 3, 5],
            [5, 3, 7],
            [0, 1, 4],
            [1, 5, 4],
            [2, 6, 3],
            [3, 6, 7],
        ]);
    }
    let capacities = sizes.map(|[vertices, faces]| Counts {
        vertices,
        edges: 3 * faces / 2,
        faces,
    });
    let total = sizes[0][1] + sizes[2][1];

    // Use a full scan as the reference for adaptive verification.
    let results = [
        Runtime::new(&device),
        Runtime::with_adaptive_verification(&device),
    ]
    .map(|runtime| {
        let mut encoder = device.create_command_encoder(&Default::default());
        let gpu = runtime.allocate_empty(&mut encoder, &capacities).unwrap();
        let build = TriangleBuilder::new(&device, 64)
            .unwrap()
            .for_batch(
                &gpu,
                &buffer(sizes.as_flattened()),
                &buffer(corners.as_flattened()),
            )
            .unwrap();
        build.encode(&mut encoder);
        let positions = gpu
            .positions(&buffer(bytemuck::cast_slice(&points)))
            .unwrap();
        positions.mark_written(&mut encoder);
        let solid = gpu
            .prepare_geometry(&positions, Preparation::new(sizes[0][1]))
            .unwrap()
            .validate_solid()
            .unwrap();
        solid.encode_capture(&mut encoder);
        solid.encode_validation(&mut encoder);
        let jobs = [1, 2].map(|cube| PairJob::new(0, cube, 1, 1).words());
        let jobs = buffer(jobs.as_flattened());
        let cuts = solid.intersections(&jobs, 2, 4096).unwrap();
        cuts.encode(&mut encoder);
        let split = cuts
            .corefine_with_policy(total, SplitPolicy::Compact)
            .unwrap();
        split.encode(&mut encoder);
        let words =
            buffers::finish(&device, &queue, encoder, &[split.reports(), split.links()]).unwrap();
        let (reports, links) = words.split_at(2 * RefinementReport::BYTES / 4);
        let reports = [0, 1].map(|job| {
            let row = &reports[job * RefinementReport::BYTES / 4..][..RefinementReport::BYTES / 4];
            RefinementReport::from_bytes(bytemuck::cast_slice(row)).unwrap()
        });
        (reports, links[..links.len() / 2].to_vec())
    });
    let [(scan, scan_links), (tree, tree_links)] = results;
    assert_eq!(scan[0].status, RefinementStatus::Verified, "{:?}", scan[0]);
    assert_eq!(tree[0], scan[0]);
    assert!(tree_links == scan_links, "neighbors differ");

    // The failure reports must agree even if the number of checks differs.
    assert_eq!(scan[1].status, RefinementStatus::Failed, "{:?}", scan[1]);
    let checks = scan[1].checks;
    assert_eq!(RefinementReport { checks, ..tree[1] }, scan[1]);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn rays_stop_early_without_losing_ties_or_grazing_hits() {
    use pecania::workgroup::{QueryStatus, RayHit, RayJob, gpu::Preparation};
    let (device, queue) = buffers::device().unwrap();
    let buffer = |data: &[u32]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(data),
            usage: Usage::STORAGE,
        })
    };

    // Space the ring's triangles apart. Give each one an identical copy with
    // a higher ID to test ties, plus a larger copy whose bounding box the
    // ray can enter first.
    let (ring_points, ring_faces) = ring(40, 16);
    let small: Vec<[[f32; 4]; 3]> = (0u32..)
        .zip(&ring_faces)
        .map(|(i, face)| {
            let [a, b, c] = face.map(|corner| ring_points[corner as usize]);
            let cell = [i % 11, i / 11 % 11, i / 121, 0].map(|x| x as f32 * 48. + 96.);
            let place = |p: [f32; 4]| std::array::from_fn(|k| p[k] - a[k] + cell[k]);
            [place(a), place(b), place(c)]
        })
        .collect();

    // In these cases the larger triangle's hit can round to a time before
    // the ray enters the smaller triangle's box. Stopping there can hide the
    // smaller triangle. Each case lists its three corners, then the ray's
    // origin and direction.
    let early: [[[f32; 3]; 5]; 2] = [
        [
            [-8.765625, 6.46875, -11.578125],
            [12.21875, 10.46875, 15.078125],
            [-4.796875, 10.75, 1.265625],
            [-15.177728, 15.897027, 3.8524723],
            [1.0, -0.27506185, 0.23947039],
        ],
        [
            [3.6875, -2.96875, 13.0625],
            [13.09375, -15.65625, -2.578125],
            [9.71875, -2.90625, 5.484375],
            [27.850342, 8.580693, -13.919852],
            [-0.8748517, -1.0, 0.8030047],
        ],
    ];
    let with_rivals = |small: &[[[f32; 4]; 3]]| {
        let large = small.iter().map(|&[a, b, c]| {
            let grow = |p: [f32; 4]| std::array::from_fn(|k| 2. * p[k] - a[k]);
            [a, grow(b), grow(c)]
        });
        let faces = small.iter().chain(small).copied().chain(large);
        faces.collect::<Vec<[[f32; 4]; 3]>>()
    };

    // Keep the ring in mesh 0 and isolate each rounding case in its own mesh.
    let n = small.len() as u32;
    let mut points = with_rivals(&small);
    let mut sizes = vec![[9 * n, 3 * n]];
    for [a, b, c, ..] in &early {
        let face = [a, b, c].map(|p| [p[0], p[1], p[2], 0.]);
        points.extend(with_rivals(&[face]));
        sizes.push([9, 3]);
    }
    let capacities: Vec<_> = sizes
        .iter()
        .map(|&[vertices, faces]| Counts {
            vertices,
            edges: vertices,
            faces,
        })
        .collect();
    let faces: Vec<_> = sizes.iter().flat_map(|size| 0..size[0]).collect();

    // Aim at vertices, edges and interiors. Include rays along the surface,
    // where rounding can turn a hit into a miss.
    let mix = |weights: [f32; 3], [a, b, c]: [[f32; 4]; 3]| {
        std::array::from_fn::<_, 3, _>(|k| {
            weights[0] * a[k] + weights[1] * b[k] + weights[2] * c[k]
        })
    };
    let mut rays: Vec<_> = early
        .iter()
        .map(|&[.., from, along]| (from, along))
        .collect();
    for (i, &face) in small.iter().enumerate() {
        let targets = [[1., 0., 0.], [0.5, 0.5, 0.], [0.25, 0.25, 0.5]].map(|w| mix(w, face));
        let away = [[1., 2., -3.], [-2., 0.5, 1.], [0., 0., 1.], [3., -1., 0.25]][i % 4];
        let far = [1., 64., 1048576., 268435456. / 4.][i / 4 % 4];
        for target in targets {
            let origin = std::array::from_fn(|k| target[k] + far * away[k]);
            rays.push((origin, away.map(|x: f32| -x)));
        }
        for (from, to) in [(targets[0], targets[1]), (targets[2], targets[0])] {
            let along: [f32; 3] = std::array::from_fn(|k| to[k] - from[k]);
            rays.push((std::array::from_fn(|k| from[k] - 4. * along[k]), along));
        }

        // Vary the direction and tilt of grazing rays. At shallow angles,
        // small rounding errors can shift the hit a long way along the ray.
        let [a, b, c] = face;
        let [e, f] = [b, c].map(|p| [p[0] - a[0], p[1] - a[1], p[2] - a[2]]);
        let normal = [
            e[1] * f[2] - e[2] * f[1],
            e[2] * f[0] - e[0] * f[2],
            e[0] * f[1] - e[1] * f[0],
        ];
        for step in 0..24 {
            let turn = (i * 24 + step) as f32 * 2.399963;
            let tilt = [0., 0., 1e-8, 1e-6][step % 4];
            let near = 0.05 + 0.1 * (step / 4) as f32;
            let target = mix([1. - near, 0.75 * near, 0.25 * near], face);
            let along: [f32; 3] =
                std::array::from_fn(|k| turn.cos() * e[k] + turn.sin() * f[k] + tilt * normal[k]);
            rays.push((std::array::from_fn(|k| target[k] - 4. * along[k]), along));
        }
    }
    // Zero is valid even when a tiny nonzero direction component would be rejected.
    let jobs: Vec<_> = rays
        .iter()
        .enumerate()
        .flat_map(|(i, &(origin, along))| {
            let along = along.map(|x| if x.abs() < 1e-6 { 0. } else { x });
            let mesh = if i < early.len() { i as u32 + 1 } else { 0 };
            let mut job = RayJob::new(mesh, 1, origin, along);
            if i < early.len() || i % 7 == 0 {
                (job.t_min, job.t_max) = (-1e6, 1e6);
            }
            job.words()
        })
        .collect();
    let count = rays.len() as u32;

    let mut encoder = device.create_command_encoder(&Default::default());
    let gpu = GpuBatch::allocate_empty(&device, &mut encoder, &capacities).unwrap();
    let build = TriangleBuilder::new(&device, 64)
        .unwrap()
        .for_batch(&gpu, &buffer(sizes.as_flattened()), &buffer(&faces))
        .unwrap();
    build.encode(&mut encoder);
    let positions = gpu
        .positions(&buffer(bytemuck::cast_slice(&points)))
        .unwrap();
    positions.mark_written(&mut encoder);
    let surface = gpu
        .prepare_surface(&positions, Preparation::new(3 * n).with_index())
        .unwrap();
    surface.encode(&mut encoder);
    let jobs = buffer(&jobs);
    let passes = [
        surface.raycast(&jobs, count).unwrap(),
        surface.raycast_scan(&jobs, count).unwrap(),
    ];
    passes.iter().for_each(|pass| pass.encode(&mut encoder));
    let reports = [passes[0].reports(), passes[1].reports()];
    let words = buffers::finish(&device, &queue, encoder, &reports).unwrap();
    let hits: Vec<_> = words
        .chunks(RayHit::BYTES / 4)
        .map(|row| RayHit::from_bytes(bytemuck::cast_slice(row)).unwrap())
        .collect();
    let (indexed, scanned) = hits.split_at(count as usize);

    for (i, (&hit, &scan)) in indexed.iter().zip(scanned).enumerate() {
        let (tested, visits) = (scan.tested, scan.visits);
        assert_eq!(
            RayHit {
                tested,
                visits,
                ..hit
            },
            scan,
            "ray {i} {:?}",
            rays[i]
        );
        let copies = if i < early.len() { 1..2 } else { n..2 * n };
        let copy = copies.contains(&scan.face);
        assert!(!copy, "ray {i} hit a copy with a larger ID");
    }

    // Rays in the plane of a face can miss. Require enough hits to rule
    // out both searches agreeing only because they missed everything.
    let found = scanned
        .iter()
        .filter(|hit| hit.status == QueryStatus::Hit)
        .count();
    assert!(found > rays.len() / 5, "{found} of {} rays hit", rays.len());

    // Stopping after the first hit should save triangle tests across the batch.
    let tests = |hits: &[RayHit]| hits.iter().map(|hit| hit.tested).sum::<u32>();
    let (searched, all) = (tests(indexed), tests(scanned));
    assert!(
        searched < all,
        "{searched} tests with the index, {all} without"
    );
}

#[test]
#[ignore = "requires a GPU adapter"]
fn large_nearest_batches_match_a_scan_at_exact_limits() {
    use pecania::workgroup::{PointJob, QueryHit, QueryStatus, gpu::Preparation};
    let (device, queue) = buffers::device().unwrap();
    let buffer = |data: &[u32]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(data),
            usage: Usage::STORAGE,
        })
    };

    // Duplicate the ring so every hit has a tie. A second mesh with just
    // one triangle exercises searches that finish in a single step.
    let (ring_points, ring_faces) = ring(12, 6);
    let n = ring_faces.len() as u32;
    let corners = ring_faces
        .iter()
        .chain(&ring_faces)
        .chain(&ring_faces[..1])
        .flatten();
    let points: Vec<_> = corners.map(|&v| ring_points[v as usize]).collect();
    let sizes = [[6 * n, 2 * n], [3, 1]];
    let capacities = sizes.map(|[vertices, faces]| Counts {
        vertices,
        edges: vertices,
        faces,
    });
    let faces: Vec<_> = sizes.iter().flat_map(|size| 0..size[0]).collect();

    let mut encoder = device.create_command_encoder(&Default::default());
    let gpu = GpuBatch::allocate_empty(&device, &mut encoder, &capacities).unwrap();
    let build = TriangleBuilder::new(&device, 64)
        .unwrap()
        .for_batch(&gpu, &buffer(sizes.as_flattened()), &buffer(&faces))
        .unwrap();
    build.encode(&mut encoder);
    let positions = gpu
        .positions(&buffer(bytemuck::cast_slice(&points)))
        .unwrap();
    positions.mark_written(&mut encoder);
    let surface = gpu
        .prepare_surface(&positions, Preparation::new(2 * n).with_index())
        .unwrap();
    surface.encode(&mut encoder);

    // Mix scattered points and exact vertices with invalid mesh IDs and
    // stale epochs. A lane must pick up its next job even after a rejection.
    let count = 140_003;
    let mut jobs: Vec<_> = (0..count)
        .map(|i| {
            let place = |step: usize| (i * step % 4093) as f32 / 4093. * 96. - 48.;
            let mut point = [place(1), place(1237), place(2741)];
            if i % 5 == 0 {
                let [x, y, z, _] = points[i / 5 % points.len()];
                point = [x, y, z];
            }
            let mesh = [0, 0, 1, 0, 0, 0, 2][i % 7];
            let epoch = if i % 11 == 0 { 9 } else { 1 };
            PointJob::new(mesh, epoch, point)
        })
        .collect();
    let mut run = |jobs: &[PointJob]| {
        let words: Vec<_> = jobs.iter().flat_map(|job| job.words()).collect();
        let rows = buffer(&words);
        let passes = [
            surface.nearest(&rows, count as u32).unwrap(),
            surface.nearest_scan(&rows, count as u32).unwrap(),
        ];
        passes.iter().for_each(|pass| pass.encode(&mut encoder));
        let next = device.create_command_encoder(&Default::default());
        let reports = [passes[0].reports(), passes[1].reports()];
        let words = buffers::finish(
            &device,
            &queue,
            std::mem::replace(&mut encoder, next),
            &reports,
        )
        .unwrap();
        let hits: Vec<_> = words
            .chunks(QueryHit::BYTES / 4)
            .map(|row| QueryHit::from_bytes(bytemuck::cast_slice(row)).unwrap())
            .collect();
        let (indexed, scanned) = hits.split_at(count);
        for (i, (&hit, &scan)) in indexed.iter().zip(scanned).enumerate() {
            let (tested, visits) = (scan.tested, scan.visits);
            assert_eq!(
                QueryHit {
                    tested,
                    visits,
                    ..hit
                },
                scan,
                "point {i} {:?}",
                jobs[i]
            );
            assert!(
                scan.status != QueryStatus::Hit || scan.face < n,
                "point {i}"
            );
            // Mesh 1 has one triangle. Even a search that misses must visit its only node.
            let searched = matches!(scan.status, QueryStatus::Hit | QueryStatus::Empty);
            if i % 7 == 2 && searched {
                assert_eq!((hit.visits, hit.tested), (1, 1), "point {i}");
            }
        }
        scanned.to_vec()
    };

    let hits = run(&jobs);
    for (i, hit) in hits.iter().enumerate() {
        let status = match (i % 7, i % 11) {
            (6, _) => QueryStatus::Resource,
            (_, 0) => QueryStatus::Stale,
            _ => QueryStatus::Hit,
        };
        assert_eq!(hit.status, status, "point {i}");
    }

    // The exact squared distance must still give a hit. For positive distances,
    // the next smaller representable limit must give a miss.
    for (i, (job, hit)) in jobs.iter_mut().zip(&hits).enumerate() {
        let exact = hit.distance_squared;
        job.max_distance_squared = if i % 2 == 0 || exact == 0. {
            exact
        } else {
            exact.next_down()
        };
    }
    for (i, (limited, hit)) in run(&jobs).iter().zip(&hits).enumerate() {
        if hit.status != QueryStatus::Hit || i % 2 == 0 || hit.distance_squared == 0. {
            assert_eq!(limited, hit, "point {i}");
        } else {
            assert_eq!(limited.status, QueryStatus::Empty, "point {i}");
        }
    }
}
