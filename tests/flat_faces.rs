//! Face geometry as a downstream consumer of GPU construction.
#[path = "support/device.rs"]
mod device;
use device::{gpu_device, read_words};
use mopmesh::wgpu::{self, util::DeviceExt};
use mopmesh::workgroup::{
    Batch, Counts, DESC_WORDS, FaceGeometry, FaceReport, HEADER_WORDS, MeshInput,
    gpu::{FaceQuery, GpuBatch, SetupError, TriangleBuilder},
};

fn storage<T: bytemuck::Pod>(device: &wgpu::Device, data: &[T]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(data),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
    })
}

const STALE: u32 = 0xdeadbeef;
fn ready(revision: u32, faces: u32) -> FaceReport {
    FaceReport::Ready { revision, faces }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn live_counts_growth_shrink_and_refusal_reuse_one_schedule() {
    let (device, queue) = gpu_device();
    let mut encoder = device.create_command_encoder(&Default::default());
    let capacities = [
        Counts::default(),
        Counts {
            vertices: 4,
            edges: 5,
            faces: 19,
        },
        Counts {
            vertices: 3,
            edges: 3,
            faces: 1,
        },
    ];
    let gpu = GpuBatch::allocate_empty(&device, &mut encoder, &capacities).unwrap();
    let positions = storage(
        &device,
        &[
            [0f32, 0., 0., 1.],
            [3., 0., 0., 1.],
            [3., 2., 0., 1.],
            [0., 2., 0., 1.],
            [0., 0., 0., 0.],
            [0., 1., 0., 0.],
            [0., 2., 0., 0.],
        ],
    );
    let mut triangles = vec![[0u32; 3]; 20];
    triangles[0] = [0, 1, 2];
    triangles[1] = [0, 2, 3];
    triangles[19] = [0, 1, 2];
    let indices = storage(&device, &triangles);
    let counts = storage(&device, &[[0u32, 0], [4, 2], [3, 1]]);
    let build = TriangleBuilder::new(&device, 64)
        .unwrap()
        .for_batch(&gpu, &counts, &indices)
        .unwrap();
    let geometry = storage(&device, &[[STALE; 8]; 21]);
    let reports = storage(&device, &[[STALE; 4]; 4]);
    let query = FaceQuery::new(&device, 1)
        .unwrap()
        .with_extra_groups(u32::MAX);
    let pass = query
        .prepare_into(gpu.layout(), gpu.mesh(), &positions, &geometry, &reports)
        .unwrap();
    assert_eq!(pass.len(), 3);
    assert_eq!(pass.output_bytes(), 48);
    assert_eq!(FaceGeometry::buffer_bytes(gpu.layout()), 20 * 32);
    let mut copy = pass.prepare_readback().unwrap();
    let mut run = |mut encoder: wgpu::CommandEncoder| {
        pass.encode(&mut encoder);
        copy.encode(&mut encoder).unwrap();
        let words = read_words(&device, &queue, encoder, pass.reports());
        assert_eq!(&words[12..], &[STALE; 4]);
        let results = std::array::from_fn::<_, 3, _>(|m| {
            FaceReport::from_words(&words[4 * m..4 * m + 4]).unwrap()
        });
        assert_eq!(copy.try_readback().unwrap().unwrap(), results);
        let data = read_words(
            &device,
            &queue,
            device.create_command_encoder(&Default::default()),
            &geometry,
        );
        (results, data)
    };
    build.encode(&mut encoder);
    let (first, rows) = run(encoder);
    assert_eq!(first, [ready(0, 0), ready(1, 2), ready(1, 1)]);
    for (f, x) in [(0, 2.), (1, 1.)] {
        let row = FaceGeometry::from_bytes(bytemuck::cast_slice(&rows[8 * f..8 * f + 8])).unwrap();
        assert!((row.area - 3.).abs() < 2e-5);
        assert!((row.centroid[0] - x).abs() < 1e-5);
        assert!((row.normal[2] - 1.).abs() < 1e-5 && row.normal[0..2] == [0., 0.]);
    }
    let flat = FaceGeometry::from_bytes(bytemuck::cast_slice(&rows[8 * 19..8 * 20])).unwrap();
    assert_eq!(flat.area, 0.);
    assert_eq!(flat.normal, [0.; 3]);
    assert!(
        rows[16..8 * 19]
            .iter()
            .chain(&rows[8 * 20..])
            .all(|&x| x == STALE)
    );

    // Replace with validated smaller contents using the same capacities.
    let smaller = Batch::build(&[
        MeshInput::new(0, &[]),
        MeshInput::new(4, &[[0, 1, 3]]).with_spare(Counts {
            vertices: 0,
            edges: 2,
            faces: 18,
        }),
        MeshInput::new(3, &[[0, 1, 2]]),
    ])
    .unwrap();
    assert_eq!(smaller.layout().sizes(), gpu.layout().sizes());
    queue.write_buffer(gpu.mesh(), 0, bytemuck::cast_slice(smaller.words()));
    let (second, now) = run(device.create_command_encoder(&Default::default()));
    assert_eq!(second, [ready(0, 0), ready(0, 1), ready(0, 1)]);
    assert_ne!(now[..8], rows[..8]);
    assert_eq!(now[8..], rows[8..]);

    // Refusal replaces the status even if all old output rows survive.
    queue.write_buffer(
        gpu.mesh(),
        4 * (HEADER_WORDS + DESC_WORDS + 5) as u64,
        &20u32.to_le_bytes(),
    );
    let (third, last) = run(device.create_command_encoder(&Default::default()));
    assert_eq!(third, [ready(0, 0), FaceReport::Refused, ready(0, 1)]);
    assert_eq!(now, last);

    // The same report buffer on an empty batch has no readable slots.
    let empty = GpuBatch::upload(&device, &Batch::build(&[]).unwrap()).unwrap();
    let none = query
        .prepare_into(
            empty.layout(),
            empty.mesh(),
            &positions,
            &geometry,
            &reports,
        )
        .unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    none.encode(&mut encoder);
    assert_eq!(none.output_bytes(), 0);
    assert_eq!(
        &read_words(&device, &queue, encoder, &reports)[4..8],
        &[2, 0, 0, 0]
    );
}

#[test]
#[ignore = "requires a GPU adapter"]
fn direct_and_scheduled_paths_produce_equal_rows_and_reports() {
    check_face_rows(gpu_device(), &[1, 3, 64, 128, 256], &[0, 2, 256]);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn four_storage_bindings_fall_back_to_the_direct_kernel() {
    let limited = device::gpu_device_with_limits(wgpu::Limits::downlevel_defaults());
    assert_eq!(limited.0.limits().max_storage_buffers_per_shader_stage, 4);
    check_face_rows(limited, &[3], &[256]);
}

fn check_face_rows((device, queue): (wgpu::Device, wgpu::Queue), widths: &[u32], budgets: &[u32]) {
    let n = 545u32;
    let triangles: Vec<_> = (0..n).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect();
    let batch = Batch::build(&[MeshInput::new(3 * n, &triangles)]).unwrap();
    let gpu = GpuBatch::upload(&device, &batch).unwrap();
    let points: Vec<_> = (0..n)
        .flat_map(|i| {
            let z = i as f32;
            [[0., 0., z, 1.], [2., 0., z, 1.], [0., 1., z, 1.]]
        })
        .collect();
    let positions = storage(&device, &points);
    for &lanes in widths {
        for &budget in budgets {
            let geometry = storage(&device, &vec![[STALE; 8]; n as usize]);
            let pass = FaceQuery::new(&device, lanes)
                .unwrap()
                .with_extra_groups(budget)
                .for_batch(&gpu, &positions, &geometry)
                .unwrap();
            let mut encoder = device.create_command_encoder(&Default::default());
            pass.encode(&mut encoder);
            let words = read_words(&device, &queue, encoder, &geometry);
            let report = read_words(
                &device,
                &queue,
                device.create_command_encoder(&Default::default()),
                pass.reports(),
            );
            assert_eq!(FaceReport::from_words(&report), Some(ready(0, n)));
            for (i, row) in words.as_chunks::<8>().0.iter().enumerate() {
                let face = FaceGeometry::from_bytes(bytemuck::cast_slice(row)).unwrap();
                assert!((face.centroid[2] - i as f32).abs() < 0.001);
                assert!((face.area - 1.).abs() < 2e-5);
                assert!((face.normal[2] - 1.).abs() < 1e-5 && face.normal[0..2] == [0., 0.]);
            }
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn whole_bindings_checked_before_encoding() {
    let (device, queue) = gpu_device();
    let q = FaceQuery::new(&device, 64).unwrap();
    let empty = Batch::build(&[]).unwrap();
    let gpu = GpuBatch::upload(&device, &empty).unwrap();
    let positions = storage(&device, &[0u32; 4]);
    let geometry = storage(&device, &[0u32; 8]);
    let reports = storage(&device, &[STALE; 4]);
    let short = storage(&device, &[0u32; 3]);
    let pass = q
        .prepare_into(gpu.layout(), gpu.mesh(), &positions, &geometry, &reports)
        .unwrap();
    assert!(pass.is_empty());
    let mut encoder = device.create_command_encoder(&Default::default());
    pass.encode(&mut encoder);
    assert_eq!(read_words(&device, &queue, encoder, &reports), [STALE; 4]);
    assert!(matches!(
        q.for_batch(&gpu, &short, &geometry),
        Err(SetupError::TooShort {
            resource: "positions",
            ..
        })
    ));
    assert!(matches!(
        q.for_batch(&gpu, &positions, &short),
        Err(SetupError::TooShort {
            resource: "geometry",
            ..
        })
    ));
    assert!(matches!(
        q.for_batch(&gpu, &geometry, &geometry),
        Err(SetupError::AliasedBuffers)
    ));
    assert!(matches!(
        q.prepare_into(gpu.layout(), gpu.mesh(), &positions, &geometry, &geometry),
        Err(SetupError::AliasedBuffers)
    ));
}
