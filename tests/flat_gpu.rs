//! Public workgroup-gpu API.

#[path = "support/device.rs"]
mod device;
use device::{gpu_device, read_words};
use mopmesh::wgpu::{self, BufferUsages as Usage, util::DeviceExt};
use mopmesh::workgroup::{
    Batch, BatchPlan, Counts, FaultKind, INVALID, MeshInput, ValidationReport, ValidationStatus,
    gpu::{GpuBatch, SetupError, Validator},
};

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
    let batch = Batch::build(&[MeshInput::new(3, &TRIANGLE); 2]).unwrap();
    let layout = batch.layout();
    let data = |words: &[u32], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(words),
            usage,
        })
    };
    // The bases include a gap for the first flip mask. The final
    // mask and the entire edit buffer may be omitted from the bindings.
    assert_eq!(layout.validation_claim_words(), 7);
    assert_eq!(layout.sizes().claim_words, 8);
    let mesh = data(batch.words(), Usage::STORAGE);
    let claims = data(&[INVALID; 7], Usage::STORAGE);
    let short = data(&[0; 6], Usage::STORAGE);
    let wrong = data(&[0; 7], Usage::COPY_DST);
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
        size: 29,
        usage: Usage::STORAGE,
        mapped_at_creation: false,
    });
    assert!(matches!(
        validator.prepare(layout, &mesh, &unaligned),
        Err(SetupError::PartialWord { .. })
    ));
    let mut damaged = batch.words().to_vec();
    damaged[layout.meshes()[0].ev as usize] = INVALID;
    let imported = mopmesh::workgroup::BatchLayout::from_words(&damaged).unwrap();
    assert_eq!(layout, &imported);
    let damaged_mesh = data(&damaged, Usage::STORAGE);
    for (buffer, fault) in [
        (&mesh, None),
        (&damaged_mesh, Some((FaultKind::EdgeVertex, 0))),
    ] {
        let pass = validator.prepare(&imported, buffer, &claims).unwrap();
        let mut encoder = device.create_command_encoder(&Default::default());
        pass.encode(&mut encoder);
        let slots = read_words(&device, &queue, encoder, pass.reports());
        let (first, second) = slots.split_at(ValidationReport::WORDS);
        let report = ValidationReport::from_words(first).unwrap();
        assert_eq!(report.first_fault(), fault);
        assert_eq!(report.valid(), fault.is_none());
        assert!(ValidationReport::from_words(second).unwrap().valid());
    }
}

// A valid import with a shifted descriptor table, independent attribute
// gaps, trailing padding and two empty neighbors around a growing mesh.
fn shifted(live: bool) -> Batch {
    use mopmesh::workgroup::{DESC_WORDS, HEADER_WORDS};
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
    use mopmesh::workgroup::gpu::AttributeCopy;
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
    let growth = gpu.prepare_growth(&caps, &copies).unwrap();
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
fn growth_copies_backed_rows_across_gaps_only_when_requested() {
    use mopmesh::ElementKind::{Edge, Face, Vertex};
    use mopmesh::workgroup::gpu::{AttributeCopy, GrowthError};
    let (device, queue) = gpu_device();
    let original = shifted(false);
    let gpu = original.upload(&device).unwrap();
    let caps: Vec<_> = gpu
        .layout()
        .meshes()
        .iter()
        .map(|d| Counts {
            vertices: d.vertex_capacity + 2,
            edges: d.edge_capacity + 3,
            faces: d.face_capacity + 1,
        })
        .collect();
    let new = gpu.layout().grow_to(&caps).unwrap();
    let old_lengths = gpu.layout().sizes().rows;
    let new_lengths = new.sizes().rows;
    let storage = |words: &[u32]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            usage: Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
            contents: bytemuck::cast_slice(words),
        })
    };
    let full = storage(&vec![12; old_lengths.edges as usize]);
    let target = storage(&vec![91; new_lengths.edges as usize]);
    let strict = AttributeCopy {
        kind: Edge,
        row_bytes: 4,
        source: &full,
        destination: &target,
    };
    for (kind, old, needed) in [
        (Vertex, old_lengths.vertices, new_lengths.vertices),
        (Edge, old_lengths.edges, new_lengths.edges),
        (Face, old_lengths.faces, new_lengths.faces),
    ] {
        // The last allocation has one spare row. Only two words of this
        // three-word row are present. They must not touch the destination.
        let data: Vec<_> = (1..3 * old).collect();
        let source = storage(&data);
        let too_short = storage(&data[..data.len() - 3]);
        let mut expected = vec![INVALID; 3 * needed as usize];
        let destination = storage(&expected);
        let short_dst = storage(&expected[..expected.len() - 1]);
        let prefix = AttributeCopy {
            kind,
            row_bytes: 12,
            source: &source,
            destination: &destination,
        };
        let fail = |copy: AttributeCopy<'_>| {
            let before = device.get_internal_counters().hal.buffers.read();
            assert!(before > 0);
            let error = gpu
                .prepare_growth_with_prefixes(&caps, &[strict], &[copy])
                .unwrap_err();
            assert_eq!(device.get_internal_counters().hal.buffers.read(), before);
            error
        };
        assert!(matches!(
            gpu.prepare_growth(&caps, &[prefix]),
            Err(GrowthError::Attribute {
                error: SetupError::TooShort {
                    resource: "source",
                    ..
                },
                ..
            })
        ));
        assert!(matches!(
            fail(AttributeCopy {
                source: &too_short,
                ..prefix
            }),
            GrowthError::Attribute {
                binding: 1,
                error: SetupError::TooShort {
                    resource: "source",
                    ..
                }
            }
        ));
        assert!(matches!(
            fail(AttributeCopy {
                destination: &short_dst,
                ..prefix
            }),
            GrowthError::Attribute {
                binding: 1,
                error: SetupError::TooShort {
                    resource: "destination",
                    ..
                }
            }
        ));
        assert!(matches!(
            fail(AttributeCopy {
                destination: &target,
                ..prefix
            }),
            GrowthError::Attribute {
                binding: 1,
                error: SetupError::AliasedBuffers
            }
        ));
        assert!(matches!(
            fail(AttributeCopy {
                source: &target,
                ..prefix
            }),
            GrowthError::Attribute {
                binding: 0,
                error: SetupError::AliasedBuffers
            }
        ));
        assert!(matches!(
            fail(AttributeCopy {
                row_bytes: 0,
                ..prefix
            }),
            GrowthError::InvalidStride { binding: 1, .. }
        ));

        let growth = gpu
            .prepare_growth_with_prefixes(&caps, &[strict], &[prefix])
            .unwrap();
        let mut encoder = device.create_command_encoder(&Default::default());
        let grown = growth.encode(&mut encoder);
        assert_eq!(grown.layout(), &new);
        for (a, b) in gpu.layout().meshes().iter().zip(new.meshes()) {
            let (from, to, n) = match kind {
                Vertex => (a.vertex_base, b.vertex_base, a.vertex_capacity),
                Edge => (a.edge_base, b.edge_base, a.edge_capacity),
                Face => (a.face_base, b.face_base, a.face_capacity),
            };
            for i in 0..n {
                let first = 3 * (from + i) as usize;
                if let Some(row) = data.get(first..first + 3) {
                    expected[3 * (to + i) as usize..][..3].copy_from_slice(row);
                }
            }
        }
        assert_eq!(read_words(&device, &queue, encoder, &destination), expected);
        let edges = read_words(
            &device,
            &queue,
            device.create_command_encoder(&Default::default()),
            &target,
        );
        for (a, b) in gpu.layout().meshes().iter().zip(new.meshes()) {
            for i in 0..b.edge_capacity {
                assert_eq!(
                    edges[(b.edge_base + i) as usize],
                    if i < a.edge_capacity { 12 } else { 91 }
                );
            }
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn prefix_growth_skips_allocations_beyond_the_last_complete_row() {
    use mopmesh::workgroup::gpu::AttributeCopy;
    let (device, queue) = gpu_device();
    let cap = Counts {
        vertices: 4,
        edges: 3,
        faces: 1,
    };
    let gpu = Batch::build(&[
        MeshInput::new(3, &TRIANGLE).with_spare(Counts {
            vertices: 1,
            ..Counts::default()
        }),
        MeshInput::new(0, &[]).with_spare(cap),
    ])
    .unwrap()
    .upload(&device)
    .unwrap();
    let storage = |words: &[u32]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            usage: Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
            contents: bytemuck::cast_slice(words),
        })
    };
    let source = storage(&[41, 42, 43]);
    let destination = storage(&[INVALID; 8]);
    let copy = AttributeCopy {
        kind: mopmesh::ElementKind::Vertex,
        row_bytes: 4,
        source: &source,
        destination: &destination,
    };
    let growth = gpu
        .prepare_growth_with_prefixes(&[cap, cap], &[], &[copy])
        .unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    let _grown = growth.encode(&mut encoder);
    let mut expected = [INVALID; 8];
    expected[..3].copy_from_slice(&[41, 42, 43]);
    assert_eq!(read_words(&device, &queue, encoder, &destination), expected);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn growth_preflight_rejects_aliases_strides_sizes_and_usage() {
    use mopmesh::ElementKind::Vertex;
    use mopmesh::workgroup::gpu::{AttributeCopy, GrowthError};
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
    let fail = |copies: &[AttributeCopy<'_>]| gpu.prepare_growth(&counts, copies).unwrap_err();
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
    // Both sides still need one complete shader element, even when no
    // capacity rows will be copied.
    let word = buf(4, full);
    let row = buf(16, full);
    for (source, destination, resource) in [(&row, &word, "destination"), (&word, &row, "source")] {
        let short = AttributeCopy {
            kind: Vertex,
            row_bytes: 16,
            source,
            destination,
        };
        for result in [
            empty.prepare_growth(&[], &[short]),
            empty.prepare_growth_with_prefixes(&[], &[], &[short]),
        ] {
            assert_eq!(
                result.unwrap_err(),
                GrowthError::Attribute {
                    binding: 0,
                    error: SetupError::TooShort {
                        resource,
                        needed: 16,
                        available: 4,
                    },
                }
            );
        }
    }
    let mut encoder = device.create_command_encoder(&Default::default());
    let new = empty.prepare_growth(&[], &[]).unwrap().encode(&mut encoder);
    assert_eq!(
        read_words(&device, &queue, encoder, new.mesh()),
        Batch::build(&[]).unwrap().words()
    );
}

#[test]
#[ignore = "requires a GPU adapter"]
fn summaries_and_validation_can_target_reusable_caller_storage() {
    use mopmesh::workgroup::{DESC_WORDS, HEADER_WORDS, SummaryReport, gpu::Summarizer};
    let (device, queue) = gpu_device();
    let batch = Batch::build(&[
        MeshInput::new(5, &TRIANGLE),
        MeshInput::new(0, &[]),
        MeshInput::new(4, &[[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]),
    ])
    .unwrap();
    let gpu = GpuBatch::upload(&device, &batch).unwrap();
    let reports = |words: usize| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("caller output"),
            contents: bytemuck::cast_slice(&vec![0xdeadbeef_u32; words]),
            usage: Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
        })
    };
    let checks = reports(3 * ValidationReport::WORDS + 1);
    let summaries = reports(3 * SummaryReport::WORDS + 1);
    let validator = Validator::new(&device, 3).unwrap();
    let pass = validator
        .prepare_into(gpu.layout(), gpu.mesh(), gpu.claims(), &checks)
        .unwrap();
    assert_eq!(pass.reports(), &checks);
    assert_eq!(pass.len(), 3);
    let mut encoder = device.create_command_encoder(&Default::default());
    pass.encode(&mut encoder);
    let data = read_words(&device, &queue, encoder, &checks);
    let (slots, tail) = data.as_chunks::<{ ValidationReport::WORDS }>();
    assert!(
        slots
            .iter()
            .all(|s| ValidationReport::from_words(s).unwrap().valid())
    );
    assert_eq!(tail, [0xdead_beef]);
    assert!(matches!(
        Summarizer::new(&device, 0),
        Err(SetupError::ZeroLanes)
    ));
    assert!(matches!(
        Summarizer::new(&device, u32::MAX),
        Err(SetupError::Limit { .. })
    ));
    let counter = Summarizer::new(&device, 64).unwrap();
    assert!(matches!(
        counter.prepare_into(gpu.layout(), gpu.mesh(), gpu.mesh()),
        Err(SetupError::AliasedBuffers)
    ));
    for output in [gpu.mesh(), gpu.claims()] {
        assert!(matches!(
            validator.prepare_into(gpu.layout(), gpu.mesh(), gpu.claims(), output),
            Err(SetupError::AliasedBuffers)
        ));
    }
    let too_short = reports(3 * SummaryReport::WORDS - 1);
    assert!(matches!(
        counter.prepare_into(gpu.layout(), gpu.mesh(), &too_short),
        Err(SetupError::TooShort {
            resource: "reports",
            ..
        })
    ));
    assert!(matches!(
        validator.prepare_into(gpu.layout(), gpu.mesh(), gpu.claims(), &summaries),
        Err(SetupError::TooShort {
            resource: "reports",
            ..
        })
    ));

    let empty = GpuBatch::upload(&device, &Batch::build(&[]).unwrap()).unwrap();
    let pass = counter.for_batch(&empty).unwrap();
    assert!(pass.is_empty());
    assert_eq!(pass.reports().size(), 4 * SummaryReport::WORDS as u64);
    let mut encoder = device.create_command_encoder(&Default::default());
    pass.encode(&mut encoder);
    queue.submit([encoder.finish()]);
    let skipped = counter
        .prepare_into(empty.layout(), empty.mesh(), &summaries)
        .unwrap();
    assert!(skipped.is_empty());
    assert_eq!(skipped.output_bytes(), 0);
    let mut encoder = device.create_command_encoder(&Default::default());
    skipped.encode(&mut encoder);
    assert!(
        read_words(&device, &queue, encoder, &summaries)
            .iter()
            .all(|&w| w == 0xdead_beef)
    );

    for lanes in [1, 3, 64, 128, 256] {
        let counter = Summarizer::new(&device, lanes).unwrap();
        let pass = counter
            .prepare_into(gpu.layout(), gpu.mesh(), &summaries)
            .unwrap();
        assert_eq!(pass.reports(), &summaries);
        assert_eq!(pass.len(), 3);
        assert_eq!(pass.output_bytes(), 3 * SummaryReport::WORDS as u64 * 4);
        let run = || {
            let mut encoder = device.create_command_encoder(&Default::default());
            pass.encode(&mut encoder);
            let values = read_words(&device, &queue, encoder, pass.reports());
            let (rows, tail) = values.as_chunks::<{ SummaryReport::WORDS }>();
            assert_eq!(tail, [0xdead_beef]);
            rows.iter()
                .map(|r| SummaryReport::from_words(r).unwrap())
                .collect::<Vec<_>>()
        };
        let write = |index: usize, x: u32| {
            queue.write_buffer(gpu.mesh(), (index * 4) as u64, bytemuck::bytes_of(&x))
        };
        write(HEADER_WORDS + 12, lanes);
        let before = run();
        let SummaryReport::Ready(tri) = before[0] else {
            panic!("{before:?}")
        };
        assert_eq!(tri.revision, lanes);
        assert_eq!(
            tri.counts,
            Counts {
                vertices: 5,
                edges: 3,
                faces: 1
            }
        );
        assert_eq!(tri.isolated_vertices, 2);
        assert_eq!(tri.boundary_edges, 3);
        assert_eq!(tri.euler_characteristic(), 1);
        let SummaryReport::Ready(empty) = before[1] else {
            panic!()
        };
        assert_eq!(empty.counts, Counts::default());
        let SummaryReport::Ready(closed) = before[2] else {
            panic!()
        };
        assert_eq!(
            closed.counts,
            Counts {
                vertices: 4,
                edges: 6,
                faces: 4
            }
        );
        assert_eq!(closed.boundary_edges, 0);
        assert_eq!(closed.euler_characteristic(), 2);
        let at = HEADER_WORDS + DESC_WORDS;
        write(at, INVALID);
        assert_eq!(run(), [before[0], SummaryReport::Refused, before[2]]);
        write(at, batch.words()[at]);
        assert_eq!(run(), before);
        write(0, 0);
        assert_eq!(run(), [SummaryReport::Refused; 3]);
        write(0, batch.words()[0]);
    }
    let smaller = GpuBatch::upload(
        &device,
        &Batch::build(&[MeshInput::new(3, &TRIANGLE)]).unwrap(),
    )
    .unwrap();
    let one = counter
        .prepare_into(smaller.layout(), smaller.mesh(), &summaries)
        .unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    one.encode(&mut encoder);
    let data = read_words(&device, &queue, encoder, one.reports());
    let (slot, tail) = data.split_at(one.output_bytes() as usize / 4);
    assert!(matches!(
        SummaryReport::from_words(slot),
        Some(SummaryReport::Ready(_))
    ));
    assert_eq!(
        SummaryReport::from_words(&tail[..8]),
        Some(SummaryReport::Refused)
    );
    assert_eq!(tail.last(), Some(&0xdead_beef));
}

#[test]
#[ignore = "requires a GPU adapter"]
fn summary_short_scratch_replaces_a_previous_success() {
    use mopmesh::workgroup::{SummaryReport, gpu::Summarizer};
    use workgroup::config::WorkgroupConfig;
    let (device, queue) = gpu_device();
    let batch = Batch::build(&[MeshInput::new(3, &TRIANGLE)]).unwrap();
    let gpu = GpuBatch::upload(&device, &batch).unwrap();
    let good = Summarizer::new(&device, 64)
        .unwrap()
        .for_batch(&gpu)
        .unwrap();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(Summarizer::WGSL.into()),
    });
    let names = WorkgroupConfig::linear(64)
        .with_scratch_words(127)
        .pipeline_constants(&wesl::mangler::EscapeMangler)
        .unwrap();
    let constants = names
        .iter()
        .map(|(n, v)| (n.as_str(), *v))
        .collect::<Vec<_>>();
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        module: &module,
        entry_point: Some("summarize"),
        layout: None,
        cache: None,
        compilation_options: wgpu::PipelineCompilationOptions {
            constants: &constants,
            ..Default::default()
        },
    });
    let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: gpu.mesh().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: good.reports().as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    good.encode(&mut encoder);
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bindings, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    let words = read_words(&device, &queue, encoder, good.reports());
    assert_eq!(
        SummaryReport::from_words(&words),
        Some(SummaryReport::InsufficientScratch { missing_words: 1 })
    );
}

#[test]
#[ignore = "requires a GPU adapter"]
fn optional_simplicial_rule_is_per_mesh_and_never_reuses_old_results() {
    use mopmesh::workgroup::ValidationRules;
    let (device, queue) = gpu_device();
    let mut faces = vec![[0, 1, 2]];
    for i in 1..=137 {
        let a = 3 * i;
        let mut forward = [a, a + 1, a + 2];
        forward.rotate_left(i as usize / 3 % 3);
        faces.push(forward);
    }
    for i in (1..=137).rev() {
        let a = 3 * i;
        let mut reverse = [a + 2, a + 1, a];
        reverse.rotate_left(i as usize % 3);
        faces.push(reverse);
    }
    let batch = Batch::build(&[
        MeshInput::new(0, &[]),
        MeshInput::new(415, &faces),
        MeshInput::new(4, &[[0, 1, 2], [1, 0, 3], [2, 1, 3], [0, 2, 3]]),
        MeshInput::new(4, &TRIANGLE),
    ])
    .unwrap();
    let buffers = GpuBatch::upload(&device, &batch).unwrap();
    let d = batch.layout().meshes()[1];
    let at = d.ev;
    // Pinch the first pillow onto vertex 0 of the standalone triangle.
    // Its two triangles remain reciprocal but the apex has two fans.
    let mut pinched = batch.words().to_vec();
    for endpoint in &mut pinched[d.ev as usize..][..2 * d.edge_count as usize] {
        if *endpoint == 3 {
            *endpoint = 0;
        }
    }
    pinched[d.ve as usize + 3] = INVALID;
    let sizes = batch.layout().sizes();
    assert_eq!(
        ValidationRules::simplicial().validate_packed(
            &pinched,
            sizes.claim_words,
            sizes.edit_words,
            &[]
        ),
        Err(mopmesh::workgroup::ValidationError::Topology {
            mesh: 1,
            kind: FaultKind::VertexFan,
            element: 0
        })
    );
    let run = |pass: &mopmesh::workgroup::gpu::ValidationPass| {
        let mut encoder = device.create_command_encoder(&Default::default());
        pass.encode(&mut encoder);
        read_words(&device, &queue, encoder, pass.reports())
            .as_chunks::<{ ValidationReport::WORDS }>()
            .0
            .iter()
            .map(|r| ValidationReport::from_words(r).unwrap())
            .collect::<Vec<_>>()
    };
    for lanes in [1, 3, 64, 128, 256] {
        let ordinary = Validator::new(&device, lanes)
            .unwrap()
            .for_batch(&buffers)
            .unwrap();
        let strict = Validator::with_rules(&device, lanes, ValidationRules::simplicial())
            .unwrap()
            .prepare_into(
                buffers.layout(),
                buffers.mesh(),
                buffers.claims(),
                ordinary.reports(),
            )
            .unwrap();
        for check in run(&ordinary) {
            assert!(check.valid());
            assert_eq!(check.fault_count(FaultKind::Pillow), None);
        }
        let checked = run(&strict);
        assert_eq!(checked[1].first_fault(), Some((FaultKind::Pillow, 1)));
        assert_eq!(checked[1].fault_count(FaultKind::Pillow), Some(137));
        for i in [0, 2, 3] {
            assert!(checked[i].valid());
            assert_eq!(checked[i].fault_count(FaultKind::Pillow), Some(0));
        }
        queue.write_buffer(buffers.mesh(), 4 * u64::from(at), &INVALID.to_le_bytes());
        let broken = run(&strict);
        assert_eq!(broken[1].first_fault(), Some((FaultKind::EdgeVertex, 0)));
        assert_eq!(broken[1].fault_count(FaultKind::Pillow), None);
        queue.write_buffer(
            buffers.mesh(),
            4 * u64::from(at),
            &batch.words()[at as usize].to_le_bytes(),
        );
        assert_eq!(run(&strict), checked);
        queue.write_buffer(buffers.mesh(), 0, bytemuck::cast_slice(&pinched));
        let invalid = run(&strict);
        assert_eq!(invalid[1].first_fault(), Some((FaultKind::VertexFan, 0)));
        assert_eq!(invalid[1].fault_count(FaultKind::Pillow), None);
        queue.write_buffer(buffers.mesh(), 0, bytemuck::cast_slice(batch.words()));
        assert!(run(&ordinary)[1].valid());
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn copy_scratch_results_before_reuse_in_submission_order() {
    use mopmesh::workgroup::gpu::BatchScratch;
    let (device, queue) = gpu_device();
    let batch = Batch::build(&[MeshInput::new(3, &TRIANGLE)]).unwrap();
    let scratch = BatchScratch::new(&device, &[batch.layout()]).unwrap();
    let good = scratch.upload(&batch).unwrap();
    let bad = scratch.upload(&batch).unwrap();
    let other = GpuBatch::upload(&device, &batch).unwrap();
    assert_ne!(other.claims(), good.claims());
    assert_ne!(other.edits(), good.edits());
    let edge = bad.layout().meshes()[0].ev;
    queue.write_buffer(
        bad.mesh(),
        4 * u64::from(edge),
        bytemuck::bytes_of(&INVALID),
    );
    let validator = Validator::new(&device, 64).unwrap();
    let check = |gpu: &GpuBatch| {
        // A validator needs no flip output. Use these words for the
        // report to exercise a short-lived result in shared scratch.
        validator
            .prepare_into(gpu.layout(), gpu.mesh(), gpu.claims(), gpu.edits())
            .unwrap()
    };
    let a = check(&good);
    let b = check(&bad);
    let saved = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("preserved report"),
        size: a.output_bytes(),
        usage: Usage::COPY_SRC | Usage::COPY_DST,
        mapped_at_creation: false,
    });
    // Record the last writer first, submit in the opposite order and
    // wait only after both submissions have been queued.
    let mut last = device.create_command_encoder(&Default::default());
    b.encode(&mut last);
    let mut first = device.create_command_encoder(&Default::default());
    a.encode(&mut first);
    first.copy_buffer_to_buffer(a.reports(), 0, &saved, 0, a.output_bytes());
    queue.submit([first.finish()]);
    let latest = read_words(&device, &queue, last, good.edits());
    assert_eq!(
        ValidationReport::from_words(&latest[..ValidationReport::WORDS])
            .unwrap()
            .status(),
        ValidationStatus::InvalidTopology
    );
    let earlier = read_words(
        &device,
        &queue,
        device.create_command_encoder(&Default::default()),
        &saved,
    );
    assert!(ValidationReport::from_words(&earlier).unwrap().valid());

    let shifted = |offset| {
        let mut words = batch.words().to_vec();
        let start = words[4] as usize;
        words[start + offset] += 1;
        Batch::from_words(words).unwrap()
    };
    for (offset, role, available) in [(13usize, "claims", 16), (14, "edits", 136)] {
        assert!(matches!(scratch.check_capacity(shifted(offset).layout()),
            Err(SetupError::TooShort {resource, needed, available: actual})
            if resource == role && actual == available && needed == available + 4));
    }
}
