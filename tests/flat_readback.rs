//! CPU consumption of prepared GPU reports.
#[path = "support/device.rs"]
mod device;
use device::{gpu_device, read_words};
use mopmesh::wgpu::{self, BufferUsages as Usage, util::DeviceExt};
use mopmesh::workgroup::{
    Batch, DESC_WORDS, GridError, HEADER_WORDS, INVALID, LegalizationReport, MeshInput,
    SummaryReport, ValidationStatus,
    gpu::{ReadbackError, SetupError, Summarizer},
};
use std::{
    future::Future,
    pin::pin,
    task::{Context, Waker},
};

fn quad() -> MeshInput<'static> {
    MeshInput::new(4, &[[0, 1, 2], [0, 2, 3]])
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
    let (device, queue) = gpu_device();
    let batch = Batch::build(&[quad(), quad()]).unwrap();
    let gpu = batch.upload(&device).unwrap();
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
    assert!(device.get_internal_counters().hal.buffers.read() > 0);
    for round in 0..3 {
        let at = HEADER_WORDS + DESC_WORDS;
        let word = if round == 1 {
            INVALID
        } else {
            batch.words()[at]
        };
        queue.write_buffer(gpu.mesh(), (4 * at) as u64, &word.to_le_bytes());
        let mut encoder = device.create_command_encoder(&Default::default());
        let buffers = device.get_internal_counters().hal.buffers.read();
        summary.encode(&mut encoder);
        before.encode(&mut encoder).unwrap();
        edit.encode(&mut encoder);
        changes.encode(&mut encoder).unwrap();
        validate.encode(&mut encoder);
        checks.encode(&mut encoder).unwrap();
        summary.encode(&mut encoder);
        after.encode(&mut encoder).unwrap();
        assert_eq!(device.get_internal_counters().hal.buffers.read(), buffers);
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
                    matches!(old[m], SummaryReport::Ready(s) if s.revision == u32::from(round > 0))
                );
                assert!(matches!(new[m], SummaryReport::Ready(s) if s.revision == 1));
                assert!(matches!(reports[m], LegalizationReport::Converged(r)
                    if r.revision == 1 && r.flips == u32::from(round == 0)));
                assert!(valid[m].valid());
            }
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn abandoned_recordings_dropped_futures_and_bad_slots_allow_reuse() {
    let (device, queue) = gpu_device();
    let gpu = Batch::build(&[quad(), quad()])
        .unwrap()
        .upload(&device)
        .unwrap();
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
    let (device, queue) = gpu_device();
    let query = Summarizer::new(&device, 64).unwrap();
    let storage = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: SummaryReport::BYTES as u64,
        usage: Usage::STORAGE,
        mapped_at_creation: false,
    });
    let gpu = Batch::build(&[quad()]).unwrap().upload(&device).unwrap();
    let pass = query
        .prepare_into(gpu.layout(), gpu.mesh(), &storage)
        .unwrap();
    assert!(matches!(
        pass.prepare_readback(),
        Err(SetupError::MissingCopyUsage {
            resource: "reports"
        })
    ));
    let empty = Batch::build(&[]).unwrap().upload(&device).unwrap();
    let skip = query
        .prepare_into(empty.layout(), empty.mesh(), &storage)
        .unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    let buffers = device.get_internal_counters().hal.buffers.read();
    let mut copy = skip.prepare_readback().unwrap();
    skip.encode(&mut encoder);
    copy.encode(&mut encoder).unwrap();
    assert_eq!(copy.try_readback().unwrap(), Some(vec![]));
    copy.encode(&mut encoder).unwrap();
    assert!(pollster::block_on(copy.readback()).unwrap().is_empty());
    assert_eq!(device.get_internal_counters().hal.buffers.read(), buffers);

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
    let words = read_words(&device, &queue, encoder, &output);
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
    let (device, queue) = gpu_device();
    let gpu = Batch::build(&[quad()]).unwrap().upload(&device).unwrap();
    let pass = gpu.summarize().unwrap();
    let mut copy = pass.prepare_readback().unwrap();
    let record = |copy: &mut mopmesh::workgroup::gpu::ReportReadback<SummaryReport>| {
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
