//! Public flat-gpu API.

#[path = "support/device.rs"]
mod device;
use device::{gpu_device, read_words};
use mopmesh::flat::{
    Batch, BatchPlan, Counts, FaultKind, INVALID, MeshInput, ValidationReport, ValidationStatus,
    gpu::{GpuBatch, SetupError, Validator},
};
use mopmesh::wgpu::{self, BufferUsages as Usage, util::DeviceExt};

const TRIANGLE: [[u32; 3]; 1] = [[0, 1, 2]];

#[test]
fn preflight_checks_the_actual_binding_and_dispatch_limits() {
    let mesh = MeshInput::new(3, &TRIANGLE);
    let plan = BatchPlan::new(&[mesh, mesh]).unwrap();
    let layout = plan.layout();
    let mut limits = wgpu::Limits::default();
    GpuBatch::check_limits(layout, &limits).unwrap();
    limits.max_compute_workgroups_per_dimension = 1;
    assert!(matches!(
        GpuBatch::check_limits(layout, &limits),
        Err(SetupError::Limit {
            needed: 2,
            limit: 1,
            ..
        })
    ));
    limits.max_compute_workgroups_per_dimension = 2;
    let needed = u64::from(layout.sizes().mesh_words) * 4;
    limits.max_storage_buffer_binding_size = needed - 4;
    assert!(
        matches!(GpuBatch::check_limits(layout,&limits),Err(SetupError::Limit{needed:n,..}) if n==needed)
    );
    limits.max_storage_buffer_binding_size = needed;
    GpuBatch::check_limits(layout, &limits).unwrap();
    limits.max_buffer_size = needed - 4;
    assert!(
        matches!(GpuBatch::check_limits(layout,&limits),Err(SetupError::Limit{needed:n,..}) if n==needed)
    );

    let large = BatchPlan::new(&[mesh.with_spare(Counts {
        edges: 100_000_000,
        ..Counts::default()
    })])
    .unwrap();
    let limits = wgpu::Limits {
        max_buffer_size: 2_000_000_000,
        max_storage_buffer_binding_size: 2_000_000_000,
        ..Default::default()
    };
    assert!(matches!(
        GpuBatch::check_limits(large.layout(), &limits),
        Err(SetupError::Limit {
            resource: "edit bytes",
            ..
        })
    ));
}

#[test]
#[ignore = "requires a GPU adapter"]
fn reuses_validation_storage_and_never_replays_success_after_refusal() {
    let (device, queue) = gpu_device();
    let batch = Batch::build(&[
        MeshInput::new(3, &TRIANGLE),
        MeshInput::new(0, &[]),
        MeshInput::new(4, &TRIANGLE),
    ])
    .unwrap();
    let buffers = GpuBatch::upload(&device, &batch).unwrap();
    let validator = Validator::new(&device, 3).unwrap();
    let pass = validator.for_batch(&buffers).unwrap();
    assert_eq!(
        pass.reports().size(),
        3 * ValidationReport::WORDS as u64 * 4
    );
    let run = || {
        let mut encoder = device.create_command_encoder(&Default::default());
        pass.encode(&mut encoder);
        read_words(&device, &queue, encoder, pass.reports())
            .as_chunks::<{ ValidationReport::WORDS }>()
            .0
            .iter()
            .map(|r| ValidationReport::from_words(r).unwrap())
            .collect::<Vec<_>>()
    };
    let write = |i: u32, word: u32| {
        queue.write_buffer(buffers.mesh(), u64::from(i) * 4, bytemuck::bytes_of(&word))
    };
    let poison = vec![0xdead_beefu32; batch.layout().sizes().claim_words as usize];
    queue.write_buffer(buffers.claims(), 0, bytemuck::cast_slice(&poison));
    let ok = run();
    assert!(ok.iter().all(ValidationReport::valid));
    let row = batch.layout().meshes()[2].ev;
    write(row, INVALID);
    let bad = run();
    assert_eq!(&bad[..2], &ok[..2]);
    assert_eq!(bad[2].status(), ValidationStatus::InvalidTopology);
    assert_eq!(bad[2].first_fault(), Some((FaultKind::EdgeVertex, 0)));
    assert_eq!(bad[2].fault_count(FaultKind::EdgeVertex), Some(1));
    assert_eq!(bad[2].fault_count(FaultKind::EdgeFace), Some(0));
    assert_eq!(bad[2].fault_count(FaultKind::VertexFan), None);
    write(row, batch.words()[row as usize]);
    assert_eq!(run(), ok);
    write(0, 0);
    assert!(
        run()
            .iter()
            .all(|r| r.status() == ValidationStatus::Refused && r.first_fault().is_none())
    );
    write(0, batch.words()[0]);
    assert_eq!(run(), ok);
    assert_eq!(
        read_words(
            &device,
            &queue,
            device.create_command_encoder(&Default::default()),
            buffers.mesh()
        ),
        batch.words()
    );

    let empty = GpuBatch::upload(&device, &Batch::build(&[]).unwrap()).unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    validator.for_batch(&empty).unwrap().encode(&mut encoder);
    queue.submit([encoder.finish()]);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn caller_can_bind_minimal_validation_scratch_without_flip_storage() {
    let (device, queue) = gpu_device();
    assert!(matches!(
        Validator::new(&device, 0),
        Err(SetupError::ZeroLanes)
    ));
    assert!(matches!(
        Validator::new(&device, u32::MAX),
        Err(SetupError::Limit { .. })
    ));
    let validator = Validator::new(&device, 64).unwrap();
    let batch = Batch::build(&[MeshInput::new(3, &TRIANGLE)]).unwrap();
    let layout = batch.layout();
    let data = |words: &[u32], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(words),
            usage,
        })
    };
    let mesh = data(batch.words(), Usage::STORAGE);
    let claims = data(&[INVALID; 3], Usage::STORAGE);
    let short = data(&[0; 2], Usage::STORAGE);
    let wrong = data(&[0; 3], Usage::COPY_DST);
    assert!(matches!(
        validator.prepare(layout, &mesh, &mesh),
        Err(SetupError::AliasedBuffers)
    ));
    assert!(matches!(
        validator.prepare(layout, &mesh, &short),
        Err(SetupError::TooShort {
            resource: "claims",
            ..
        })
    ));
    assert!(matches!(
        validator.prepare(layout, &short, &claims),
        Err(SetupError::TooShort {
            resource: "mesh",
            ..
        })
    ));
    assert!(matches!(
        validator.prepare(layout, &mesh, &wrong),
        Err(SetupError::NotStorage { .. })
    ));
    let unaligned = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 13,
        usage: Usage::STORAGE,
        mapped_at_creation: false,
    });
    assert!(matches!(
        validator.prepare(layout, &mesh, &unaligned),
        Err(SetupError::PartialWord { .. })
    ));
    let mut damaged = batch.words().to_vec();
    damaged[layout.meshes()[0].ev as usize] = INVALID;
    let imported = mopmesh::flat::BatchLayout::from_words(&damaged).unwrap();
    assert_eq!(layout, &imported);
    let pass = validator.prepare(&imported, &mesh, &claims).unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    pass.encode(&mut encoder);
    let slot = read_words(&device, &queue, encoder, pass.reports());
    assert!(ValidationReport::from_words(&slot).unwrap().valid());
}
