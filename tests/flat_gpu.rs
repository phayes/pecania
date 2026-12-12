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

// A valid import with a shifted descriptor table, independent attribute
// gaps, trailing padding and two empty neighbors around a growing mesh.
fn shifted(live: bool) -> Batch {
    use mopmesh::flat::{DESC_WORDS, HEADER_WORDS};
    let center = if live {
        MeshInput::new(4, &[[0, 1, 3], [1, 2, 3], [2, 0, 3]])
    } else {
        MeshInput::new(3, &TRIANGLE).with_spare(Counts {
            vertices: 1,
            edges: 3,
            faces: 2,
        })
    };
    let empty = MeshInput::new(0, &[]);
    let mut w = Batch::build(&[
        empty,
        center,
        empty,
        MeshInput::new(3, &TRIANGLE).with_spare(Counts {
            vertices: 1,
            edges: 1,
            faces: 1,
        }),
    ])
    .unwrap()
    .into_words();
    w.splice(HEADER_WORDS..HEADER_WORDS, [11, 12, 13]);
    w[2] += 3;
    w[4] += 3;
    for m in 0..4 {
        let at = HEADER_WORDS + 3 + DESC_WORDS * m;
        for k in [0, 1, 2, 15] {
            w[at + k] += 3;
        }
        w[at + 9] += 2 * m as u32;
        w[at + 10] += m as u32;
        w[at + 11] += 3 * m as u32;
        w[at + 12] = if live { u32::MAX - m as u32 } else { m as u32 };
    }
    w.extend([11, 12, 13, 14]);
    Batch::from_words(w).unwrap()
}

#[test]
#[ignore = "requires a GPU adapter"]
fn growth_reads_live_rows_and_revisions_in_one_submission() {
    use mopmesh::ElementKind::{Edge, Face, Vertex};
    use mopmesh::flat::gpu::AttributeCopy;
    let (device, queue) = gpu_device();
    let original = shifted(false);
    let current = shifted(true);
    let gpu = GpuBatch::upload(&device, &original).unwrap();
    let caps = [
        Counts {
            vertices: 1,
            edges: 0,
            faces: 0,
        },
        Counts {
            vertices: 7,
            edges: 9,
            faces: 5,
        },
        Counts::default(),
        Counts {
            vertices: 4,
            edges: 4,
            faces: 2,
        },
    ];
    let next = gpu.layout().grow_to(&caps).unwrap();
    let old_rows = gpu.layout().sizes().rows;
    let new_rows = next.sizes().rows;
    let data = |words: &[u32]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(words),
            usage: Usage::COPY_SRC | Usage::COPY_DST | Usage::STORAGE,
        })
    };
    // Each field tests a different stride. Old padding is never copied.
    let arrays = [
        (Vertex, 2, old_rows.vertices, new_rows.vertices),
        (Edge, 1, old_rows.edges, new_rows.edges),
        (Face, 6, old_rows.faces, new_rows.faces),
    ]
    .map(|(kind, stride, src, dst)| {
        let values = (1..=src * stride).collect::<Vec<_>>();
        let blank = vec![0xfeed_faceu32; (dst * stride) as usize];
        let mut expected = blank.clone();
        for (a, b) in original.layout().meshes().iter().zip(next.meshes()) {
            let (from, to, n) = match kind {
                Vertex => (a.vertex_base, b.vertex_base, a.vertex_capacity),
                Edge => (a.edge_base, b.edge_base, a.edge_capacity),
                Face => (a.face_base, b.face_base, a.face_capacity),
            };
            for i in 0..n * stride {
                expected[(to * stride + i) as usize] = values[(from * stride + i) as usize];
            }
        }
        (kind, stride * 4, data(&values), data(&blank), expected)
    });
    let copies = arrays
        .each_ref()
        .map(|(kind, row_bytes, source, destination, _)| AttributeCopy {
            kind: *kind,
            row_bytes: *row_bytes,
            source,
            destination,
        });
    let growth = gpu.prepare_growth(&device, &caps, &copies).unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    // Simulate a producer *after* planning. All three live counts changed.
    let newer = data(current.words());
    encoder.copy_buffer_to_buffer(&newer, 0, gpu.mesh(), 0, newer.size());
    let grown = growth.encode(&mut encoder);
    assert_eq!(*grown.layout(), next);
    let pass = Validator::new(&device, 3)
        .unwrap()
        .for_batch(&grown)
        .unwrap();
    pass.encode(&mut encoder);
    let buffers = [
        pass.reports(),
        grown.mesh(),
        gpu.mesh(),
        &arrays[0].3,
        &arrays[1].3,
        &arrays[2].3,
    ];
    let read = data(&vec![
        0;
        buffers.iter().map(|b| b.size() as usize / 4).sum()
    ]);
    let mut offset = 0;
    for b in buffers {
        encoder.copy_buffer_to_buffer(b, 0, &read, offset, b.size());
        offset += b.size();
    }
    let all = read_words(&device, &queue, encoder, &read);
    let mut tail = all.as_slice();
    let parts = buffers.map(|b| tail.split_off(..b.size() as usize / 4).unwrap());
    for report in parts[0].as_chunks::<{ ValidationReport::WORDS }>().0 {
        assert!(ValidationReport::from_words(report).unwrap().valid());
    }
    assert_eq!(parts[2], current.words());
    let actual = Batch::from_words(parts[1].to_vec()).unwrap();
    assert_eq!(actual.layout(), &current.layout().grow_to(&caps).unwrap());
    for (a, b) in current
        .layout()
        .meshes()
        .iter()
        .zip(actual.layout().meshes())
    {
        for (from, to, n) in [
            (a.ev, b.ev, 2 * a.edge_capacity),
            (a.fe, b.fe, 3 * a.face_capacity),
            (a.ef, b.ef, 2 * a.edge_capacity),
            (a.ve, b.ve, a.vertex_capacity),
        ] {
            assert_eq!(
                &actual.words()[to as usize..][..n as usize],
                &current.words()[from as usize..][..n as usize]
            );
        }
    }
    for (i, arr) in arrays.iter().enumerate() {
        assert_eq!(parts[3 + i], arr.4);
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn growth_preflight_rejects_aliases_strides_sizes_and_usage() {
    use mopmesh::ElementKind::Vertex;
    use mopmesh::flat::gpu::{AttributeCopy, GrowthError};
    let (device, queue) = gpu_device();
    let batch = Batch::build(&[MeshInput::new(3, &TRIANGLE)]).unwrap();
    let gpu = GpuBatch::upload(&device, &batch).unwrap();
    let counts = [Counts {
        vertices: 5,
        edges: 3,
        faces: 1,
    }];
    let buf = |size, usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let full = Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST;
    let a = buf(24, full);
    let b = buf(40, full);
    let c = buf(40, full);
    let short = buf(23, full);
    let no_copy = buf(40, Usage::STORAGE);
    let copy = AttributeCopy {
        kind: Vertex,
        row_bytes: 8,
        source: &a,
        destination: &b,
    };
    let fail =
        |copies: &[AttributeCopy<'_>]| gpu.prepare_growth(&device, &counts, copies).unwrap_err();
    for row_bytes in [0, 3, 6] {
        assert!(matches!(
            fail(&[AttributeCopy { row_bytes, ..copy }]),
            GrowthError::InvalidStride { .. }
        ));
    }
    for bad in [
        AttributeCopy {
            source: &short,
            ..copy
        },
        AttributeCopy {
            destination: &short,
            ..copy
        },
        AttributeCopy {
            row_bytes: u32::MAX - 3,
            ..copy
        },
    ] {
        assert!(matches!(
            fail(&[bad]),
            GrowthError::Attribute {
                error: SetupError::TooShort { .. },
                ..
            }
        ));
    }
    for bad in [
        AttributeCopy {
            source: &no_copy,
            ..copy
        },
        AttributeCopy {
            destination: &no_copy,
            ..copy
        },
    ] {
        assert!(matches!(
            fail(&[bad]),
            GrowthError::Attribute {
                error: SetupError::MissingCopyUsage { .. },
                ..
            }
        ));
    }
    for bad in [
        AttributeCopy {
            destination: &b,
            source: &c,
            ..copy
        },
        AttributeCopy {
            destination: &c,
            source: &b,
            ..copy
        },
        AttributeCopy {
            destination: &c,
            source: &c,
            ..copy
        },
        AttributeCopy {
            destination: &c,
            source: gpu.claims(),
            ..copy
        },
        AttributeCopy {
            destination: gpu.mesh(),
            ..copy
        },
        AttributeCopy {
            destination: gpu.edits(),
            ..copy
        },
    ] {
        assert!(matches!(
            fail(&[copy, bad]),
            GrowthError::Attribute {
                error: SetupError::AliasedBuffers,
                ..
            }
        ));
    }
    let second = AttributeCopy {
        source: &b,
        destination: &c,
        ..copy
    };
    assert!(matches!(
        fail(&[second, copy]),
        GrowthError::Attribute {
            error: SetupError::AliasedBuffers,
            ..
        }
    ));
    let odd = buf(41, full);
    assert!(matches!(
        fail(&[AttributeCopy {
            destination: &odd,
            ..copy
        }]),
        GrowthError::Attribute {
            error: SetupError::PartialWord { .. },
            ..
        }
    ));
    // A late error must leave even the first, valid destination intact.
    let marker = [0x1234_abcd_u32; 10];
    queue.write_buffer(&b, 0, bytemuck::cast_slice(&marker));
    assert!(matches!(
        fail(&[
            copy,
            AttributeCopy {
                destination: &short,
                ..copy
            }
        ]),
        GrowthError::Attribute {
            binding: 1,
            error: SetupError::TooShort { .. }
        }
    ));
    assert_eq!(
        read_words(
            &device,
            &queue,
            device.create_command_encoder(&Default::default()),
            &b
        ),
        marker
    );
    let wide = GpuBatch::upload(
        &device,
        &Batch::build(&[MeshInput::new(65536, &[])]).unwrap(),
    )
    .unwrap();
    let caps = [Counts {
        vertices: 65536,
        ..Default::default()
    }];
    assert!(matches!(
        wide.prepare_growth(
            &device,
            &caps,
            &[AttributeCopy {
                row_bytes: 65536,
                ..copy
            }]
        ),
        Err(GrowthError::Attribute {
            error: SetupError::TooShort {
                needed: 4294967296,
                ..
            },
            ..
        })
    ));
    let empty = GpuBatch::upload(&device, &Batch::build(&[]).unwrap()).unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    let new = empty
        .prepare_growth(&device, &[], &[])
        .unwrap()
        .encode(&mut encoder);
    assert_eq!(
        read_words(&device, &queue, encoder, new.mesh()),
        Batch::build(&[]).unwrap().words()
    );
}
