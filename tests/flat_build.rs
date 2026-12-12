//! GPU triangle construction through the public API.
#[path = "support/device.rs"]
mod device;
use device::{gpu_device, read_words};
use mopmesh::wgpu::{self, BufferUsages as Usage, util::DeviceExt};
use mopmesh::workgroup::{
    Batch, BatchLayout, BuildFailure as Failure, BuildReport as Report, Counts, INVALID, MeshInput,
    ValidationReport,
    gpu::{GpuBatch, SetupError, TriangleBuffers, TriangleBuilder, Validator},
};

fn storage<T: bytemuck::Pod>(device: &wgpu::Device, data: &[T]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(data),
        usage: Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
    })
}

fn reports(device: &wgpu::Device, queue: &wgpu::Queue, buffer: &wgpu::Buffer) -> Vec<Report> {
    let words = read_words(
        device,
        queue,
        device.create_command_encoder(&Default::default()),
        buffer,
    );
    words
        .as_chunks::<{ Report::WORDS }>()
        .0
        .iter()
        .map(|slot| Report::from_words(slot).unwrap_or_else(|| panic!("bad report {slot:?}")))
        .collect()
}

fn grid(n: u32) -> Vec<[u32; 3]> {
    let mut out = vec![];
    for i in 0..n - 1 {
        for j in 0..n - 1 {
            let x = i * n + j;
            out.extend([[x, x + 1, x + n + 1], [x + n + 1, x + n, x]]);
        }
    }
    out
}

#[test]
#[ignore = "requires a GPU adapter"]
fn matches_cpu_edge_ids_orientations_and_seeds_at_every_lane_count() {
    use mopmesh::workgroup::{DESC_WORDS, HEADER_WORDS};
    let (device, queue) = gpu_device();
    let grid = grid(19);
    let fan: Vec<_> = (0..137).map(|i| [0, 1 + i, 1 + (i + 1) % 137]).collect();
    let mut permuted = grid.clone();
    permuted.reverse();
    for (i, t) in permuted.iter_mut().enumerate() {
        t.rotate_left(i % 3);
    }
    let inputs = [
        MeshInput::new(0, &[]),
        MeshInput::new(257, &[]),
        MeshInput::new(3, &[[0, 1, 2], [0, 2, 1]]),
        MeshInput::new(4, &[[0, 1, 2], [2, 1, 3], [0, 2, 3], [1, 0, 3]]),
        MeshInput::new(138, &fan),
        MeshInput::new(19 * 19, &grid),
        MeshInput::new(19 * 19 + 1, &permuted),
        MeshInput::new(7, &[[0, 1, 2], [3, 4, 5]]),
    ];
    let cpu = Batch::build(&inputs).unwrap();
    let desc = cpu.layout().meshes();
    let capacities: Vec<_> = desc
        .iter()
        .map(|d| Counts {
            vertices: d.vertex_count,
            edges: d.edge_count,
            faces: d.face_count,
        })
        .collect();
    let rows: Vec<_> = capacities.iter().map(|c| [c.vertices, c.faces]).collect();
    let indices: Vec<_> = inputs
        .iter()
        .flat_map(|m| m.triangles.iter().copied())
        .collect();
    let counts = storage(&device, &rows);
    let triangles = storage(&device, &indices);
    let mut expected = cpu.words().to_vec();
    for (m, d) in desc.iter().enumerate() {
        expected[HEADER_WORDS + DESC_WORDS * m + 12] = u32::from(d.vertex_count != 0);
    }
    let validate = Validator::new(&device, 64).unwrap();
    for lanes in [1, 3, 64, 128, 256] {
        let mut encoder = device.create_command_encoder(&Default::default());
        let gpu = GpuBatch::allocate_empty(&device, &mut encoder, &capacities).unwrap();
        assert_eq!(gpu.layout(), &BatchLayout::empty(&capacities).unwrap());
        let build = TriangleBuilder::new(&device, lanes)
            .unwrap()
            .for_batch(&gpu, &counts, &triangles)
            .unwrap();
        let verify = validate.for_batch(&gpu).unwrap();
        for buf in [gpu.claims(), gpu.edits()] {
            let dirt = storage(&device, &vec![0xad_u8; buf.size() as usize]);
            encoder.copy_buffer_to_buffer(&dirt, 0, buf, 0, buf.size());
        }
        build.encode(&mut encoder);
        verify.encode(&mut encoder);
        let words = read_words(&device, &queue, encoder, gpu.mesh());
        let result = reports(&device, &queue, build.reports());
        for (m, &c) in capacities.iter().enumerate() {
            assert_eq!(
                result[m],
                Report::Built {
                    counts: c,
                    revision: u32::from(c.vertices != 0)
                },
                "mesh {m} at {lanes} lanes"
            );
        }
        if let Some(at) = words.iter().zip(&expected).position(|(a, b)| a != b) {
            panic!(
                "{lanes} lanes, word {at} was {}, expected {}",
                words[at], expected[at]
            );
        }
        Batch::from_words(words).unwrap();
        let checks = read_words(
            &device,
            &queue,
            device.create_command_encoder(&Default::default()),
            verify.reports(),
        );
        assert!(
            checks
                .as_chunks::<{ ValidationReport::WORDS }>()
                .0
                .iter()
                .all(|slot| ValidationReport::from_words(slot).unwrap().valid())
        );
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn refusals_preserve_every_word_and_a_retry_can_fill_the_same_destination() {
    let (device, queue) = gpu_device();
    let room = Counts {
        vertices: 9,
        edges: 12,
        faces: 4,
    };
    let empty = MeshInput::new(0, &[]).with_spare(room);
    let mut inputs = [empty; 11];
    inputs[0] = MeshInput::new(3, &[[0, 1, 2]]);
    inputs[6].spare.edges = 4;
    inputs[7].spare.edges = 2;
    inputs[10].spare.edges = 4;
    let batch = Batch::build(&inputs).unwrap();
    let gpu = GpuBatch::upload(&device, &batch).unwrap();
    let mut triangles = vec![[INVALID; 3]; batch.layout().sizes().rows.faces as usize];
    let mut counts = [[9u32, 2]; 11];
    let mut put = |m: usize, faces: &[[u32; 3]]| {
        let d = batch.layout().meshes()[m];
        triangles[d.face_base as usize..][..faces.len()].copy_from_slice(faces);
        counts[m][1] = faces.len() as u32;
    };
    put(1, &[[0, 1, 2], [2, 3, 9]]);
    put(2, &[[0, 1, 1], [2, 3, 4]]);
    put(3, &[[1, 2, 3], [0, 5, 6], [0, 5, 7]]);
    put(4, &[[0, 1, 2], [0, 3, 4]]); // two open fans
    put(5, &[[4, 1, 2], [4, 2, 1], [4, 3, 5], [4, 5, 3]]); // two closed fans
    put(6, &[[0, 1, 2], [2, 1, 3]]); // five edges, exceeds exact room
    put(7, &[[0, 1, 2], [2, 1, 3]]); // lower bound alone exceeds room
    // Same disconnected fan as mesh 4. The exact edge count is known
    // before fan validation, which requires a complete set of edge IDs.
    put(10, &[[0, 1, 2], [0, 3, 4]]);
    counts[8] = [10, 0];
    counts[9] = [1, u32::MAX];
    let rows = storage(&device, &counts);
    let indices = storage(&device, &triangles);
    let build = TriangleBuilder::new(&device, 3)
        .unwrap()
        .for_batch(&gpu, &rows, &indices)
        .unwrap();
    let mut copy = build.prepare_readback().unwrap();
    let mut run = || {
        let mut encoder = device.create_command_encoder(&Default::default());
        build.encode(&mut encoder);
        copy.encode(&mut encoder).unwrap();
        let words = read_words(&device, &queue, encoder, gpu.mesh());
        let slots = reports(&device, &queue, build.reports());
        assert_eq!(copy.try_readback().unwrap().unwrap(), slots);
        (words, slots)
    };
    let (words, bad) = run();
    assert_eq!(words, batch.words());
    let capacity = |vertices, edges, faces, edges_exact| Report::Capacity {
        required: Counts {
            vertices,
            edges,
            faces,
        },
        edges_exact,
    };
    assert_eq!(
        bad,
        [
            Report::Refused(Failure::Occupied),
            Report::Refused(Failure::Index { face: 1 }),
            Report::Refused(Failure::RepeatedCorner { face: 0 }),
            Report::Refused(Failure::DuplicateSide { face: 1 }),
            Report::Refused(Failure::VertexFan { vertex: 0 }),
            Report::Refused(Failure::VertexFan { vertex: 4 }),
            capacity(9, 5, 2, true),
            capacity(9, 3, 2, false),
            capacity(10, 0, 0, false),
            capacity(1, 0, INVALID, false),
            capacity(9, 6, 2, true),
        ]
    );
    let d = batch.layout().meshes()[1];
    queue.write_buffer(
        &indices,
        12 * u64::from(d.face_base + 1),
        bytemuck::cast_slice(&[2u32, 1, 3]),
    );
    let (words, corrected) = run();
    Batch::from_words(words.clone()).unwrap();
    assert_eq!(
        corrected[1],
        Report::Built {
            counts: Counts {
                vertices: 9,
                edges: 5,
                faces: 2
            },
            revision: 1
        }
    );
    assert_eq!(&corrected[2..], &bad[2..]);
    let (again, repeated) = run();
    assert_eq!(again, words);
    assert_eq!(repeated[1], Report::Refused(Failure::Occupied));
}

#[test]
#[ignore = "requires a GPU adapter"]
fn setup_requires_room_for_all_possible_live_triangles() {
    let (device, _queue) = gpu_device();
    let mut encoder = device.create_command_encoder(&Default::default());
    let gpu = GpuBatch::allocate_empty(
        &device,
        &mut encoder,
        &[Counts {
            vertices: 4,
            edges: 5,
            faces: 2,
        }],
    )
    .unwrap();
    let builder = TriangleBuilder::new(&device, 3).unwrap();
    let rows = storage(&device, &[4u32, 1]);
    let short = storage(&device, &[0u32, 1, 2]);
    let good = storage(&device, &[0u32, 1, 2, 2, 1, 3]);
    let inputs = TriangleBuffers {
        mesh: gpu.mesh(),
        claims: gpu.claims(),
        edits: gpu.edits(),
        counts: &rows,
        triangles: &good,
    };
    assert!(matches!(
        builder.for_batch(&gpu, &rows, &short),
        Err(SetupError::TooShort { .. })
    ));
    assert!(matches!(
        builder.prepare_into(gpu.layout(), inputs, &rows),
        Err(SetupError::AliasedBuffers)
    ));
    assert!(matches!(
        builder.prepare(
            gpu.layout(),
            TriangleBuffers {
                counts: &good,
                ..inputs
            }
        ),
        Err(SetupError::AliasedBuffers)
    ));
}

#[test]
#[ignore = "requires a GPU adapter"]
fn short_workgroup_scratch_or_index_binding_does_not_touch_the_destination() {
    use workgroup::config::WorkgroupConfig;
    let (device, queue) = gpu_device();
    let batch = Batch::build(&[MeshInput::new(0, &[]).with_spare(Counts {
        vertices: 3,
        edges: 3,
        faces: 1,
    })])
    .unwrap();
    let gpu = GpuBatch::upload(&device, &batch).unwrap();
    let counts = storage(&device, &[3u32, 1]);
    let triangles = storage(&device, &[0u32, 1, 2]);
    let short = storage(&device, &[0u32, 1]);
    let reports_buffer = storage(&device, &[1u32, 0, 1, 3, 3, 1]);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(TriangleBuilder::WGSL.into()),
    });
    let names = WorkgroupConfig::linear(64)
        .with_scratch_words(63)
        .pipeline_constants(&wesl::mangler::EscapeMangler)
        .unwrap();
    let constants: Vec<_> = names.iter().map(|(n, v)| (n.as_str(), *v)).collect();
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        module: &module,
        entry_point: Some("build"),
        layout: None,
        cache: None,
        compilation_options: wgpu::PipelineCompilationOptions {
            constants: &constants,
            ..Default::default()
        },
    });
    // Only the nonempty side scan uses per-lane scratch. An invalid
    // index fails before the scan, and no faces require no scan at all.
    let invalid = storage(&device, &[0u32, 1, 3]);
    let empty = storage(&device, &[0u32, 0]);
    for (input, index, expected) in [
        (
            &counts,
            &triangles,
            Report::Refused(Failure::Scratch { missing_words: 1 }),
        ),
        (&counts, &short, Report::Refused(Failure::Input)),
        (
            &counts,
            &invalid,
            Report::Refused(Failure::Index { face: 0 }),
        ),
        (
            &empty,
            &triangles,
            Report::Built {
                counts: Counts::default(),
                revision: 0,
            },
        ),
    ] {
        let entries: Vec<_> = [
            gpu.mesh(),
            gpu.claims(),
            gpu.edits(),
            input,
            index,
            &reports_buffer,
        ]
        .into_iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bindings, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        assert_eq!(
            read_words(&device, &queue, encoder, gpu.mesh()),
            batch.words()
        );
        assert_eq!(reports(&device, &queue, &reports_buffer), vec![expected]);
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn mixed_build_writes_only_live_rows_and_leaves_dirty_spare_capacity_alone() {
    use mopmesh::workgroup::{DESC_WORDS, HEADER_WORDS};
    let (device, queue) = gpu_device();
    let room = Counts {
        vertices: 7,
        edges: 12,
        faces: 6,
    };
    let empty = MeshInput::new(0, &[]).with_spare(room);
    let mut before = Batch::build(&[empty; 4]).unwrap().into_words();
    let prefix = HEADER_WORDS + 4 * DESC_WORDS;
    before[prefix..].fill(0xfefe_fefe);
    for i in 0..4 {
        before[HEADER_WORDS + i * DESC_WORDS + 12] = 80 + i as u32;
    }
    let batch = Batch::from_words(before.clone()).unwrap();
    let gpu = GpuBatch::upload(&device, &batch).unwrap();
    let counts = storage(&device, &[[7u32, 1], [5, 3], [6, 6], [4, 3]]);
    let mut indices = [[INVALID; 3]; 24];
    indices[0] = [0, 6, 3];
    // A closed fan and an open fan touching at vertex 1.
    indices[6..9].copy_from_slice(&[[1, 2, 3], [1, 3, 2], [1, 0, 4]]);
    // Three quads with a half twist at the join.
    indices[12..18].copy_from_slice(&[
        [0, 1, 3],
        [0, 3, 2],
        [2, 3, 5],
        [2, 5, 4],
        [4, 5, 0],
        [4, 0, 1],
    ]);
    // Three incident sides, including one duplicate.
    indices[18..21].copy_from_slice(&[[0, 1, 2], [1, 0, 3], [0, 1, 3]]);
    let input = storage(&device, &indices);
    let builder = TriangleBuilder::new(&device, 64).unwrap();
    let output = storage(&device, &[0xdeadbeefu32; 5 * Report::WORDS]);
    let pass = builder
        .prepare_into(
            gpu.layout(),
            TriangleBuffers {
                mesh: gpu.mesh(),
                claims: gpu.claims(),
                edits: gpu.edits(),
                counts: &counts,
                triangles: &input,
            },
            &output,
        )
        .unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    pass.encode(&mut encoder);
    let actual = read_words(&device, &queue, encoder, gpu.mesh());
    let updated = Batch::from_words(actual.clone()).unwrap();
    let raw = read_words(
        &device,
        &queue,
        device.create_command_encoder(&Default::default()),
        &output,
    );
    let (written, tail) = raw.split_at(pass.output_bytes() as usize / 4);
    assert_eq!(tail, [0xdeadbeef; Report::WORDS]);
    let status: Vec<_> = written
        .as_chunks::<{ Report::WORDS }>()
        .0
        .iter()
        .map(|r| Report::from_words(r).unwrap())
        .collect();
    assert_eq!(
        status,
        [
            Report::Built {
                counts: Counts {
                    vertices: 7,
                    edges: 3,
                    faces: 1
                },
                revision: 81
            },
            Report::Refused(Failure::VertexFan { vertex: 1 }),
            Report::Refused(Failure::DuplicateSide { face: 0 }),
            Report::Refused(Failure::DuplicateSide { face: 0 }),
        ]
    );
    let d = updated.layout().meshes()[0];
    before[HEADER_WORDS + 3..HEADER_WORDS + 6].copy_from_slice(&[7, 3, 1]);
    before[HEADER_WORDS + 12] = 81;
    let mut set = |offset: u32, values: &[u32]| {
        before[offset as usize..][..values.len()].copy_from_slice(values)
    };
    set(d.ev, &[0, 6, 6, 3, 3, 0]);
    set(d.ef, &[0, INVALID, 0, INVALID, 0, INVALID]);
    set(d.fe, &[0, 2, 4]);
    set(d.ve, &[0, INVALID, INVALID, 4, INVALID, INVALID, 2]);
    assert_eq!(actual, before);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn host_upload_and_gpu_build_share_only_ordered_scratch() {
    use mopmesh::workgroup::gpu::BatchScratch;
    let (device, queue) = gpu_device();
    // The maximum number of claim words belongs to the first batch.
    // The maximum number of edit words belongs to the second.
    let isolated = Batch::build(&[MeshInput::new(64, &[])]).unwrap();
    let faces = [[0u32, 1, 2], [0, 2, 3]];
    let quad = Batch::build(&[MeshInput::new(4, &faces)]).unwrap();
    let capacity = quad.layout().sizes().rows;
    let layout = BatchLayout::empty(&[capacity]).unwrap();
    let scratch = BatchScratch::new(&device, &[isolated.layout(), &layout]).unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    let a = scratch.upload(&isolated).unwrap();
    let b = scratch.allocate_empty(&mut encoder, &[capacity]).unwrap();
    assert_ne!(a.mesh(), b.mesh());
    assert_eq!(a.claims(), b.claims());
    assert_eq!(a.edits(), b.edits());
    assert_eq!(a.claims().size(), 4 * 66);
    assert_eq!(b.edits().size(), 4 * 46);
    // A different layout fits too. Growth returns independent scratch.
    let c = scratch.upload(&quad).unwrap();
    let mut oversized = capacity;
    oversized.edges += 1;
    assert!(matches!(
        scratch.allocate_empty(&mut encoder, &[oversized]),
        Err(SetupError::TooShort {
            resource: "edits",
            needed: 208,
            available: 184
        })
    ));
    let more_vertices = Batch::build(&[MeshInput::new(65, &[])]).unwrap();
    assert!(matches!(
        scratch.upload(&more_vertices),
        Err(SetupError::TooShort {
            resource: "claims",
            needed: 272,
            available: 264
        })
    ));
    drop(scratch);
    let validator = Validator::new(&device, 3).unwrap();
    let inspect = |batch| validator.for_batch(batch).unwrap();
    let before = inspect(&a);
    let after = inspect(&a);
    let check_b = inspect(&b);
    let check_c = inspect(&c);
    let counts = storage(&device, &[[4u32, 2]]);
    let triangles = storage(&device, &faces);
    let build = TriangleBuilder::new(&device, 64)
        .unwrap()
        .for_batch(&b, &counts, &triangles)
        .unwrap();
    for buf in [a.claims(), a.edits()] {
        queue.write_buffer(buf, 0, &vec![0xad; buf.size() as usize]);
    }
    before.encode(&mut encoder);
    build.encode(&mut encoder);
    check_b.encode(&mut encoder);
    check_c.encode(&mut encoder);
    after.encode(&mut encoder);
    let grown = b
        .prepare_growth(&[oversized], &[])
        .unwrap()
        .encode(&mut encoder);
    assert_ne!(grown.claims(), b.claims());
    assert_ne!(grown.edits(), b.edits());
    let mut expected = quad.words().to_vec();
    expected[quad.words()[4] as usize + 12] = 1;
    let result = read_words(&device, &queue, encoder, b.mesh());
    assert_eq!(result, expected);
    let read = |buffer: &wgpu::Buffer| {
        read_words(
            &device,
            &queue,
            device.create_command_encoder(&Default::default()),
            buffer,
        )
    };
    assert_eq!(read(a.mesh()), isolated.words());
    assert_eq!(read(c.mesh()), quad.words());
    assert_eq!(
        reports(&device, &queue, build.reports()),
        [Report::Built {
            counts: capacity,
            revision: 1
        }]
    );
    for pass in [before, check_b, check_c, after] {
        assert!(
            ValidationReport::from_words(&read(pass.reports()))
                .unwrap()
                .valid()
        );
    }
    let empty = BatchScratch::new(&device, &[])
        .unwrap()
        .upload(&Batch::build(&[]).unwrap())
        .unwrap();
    assert_eq!((empty.claims().size(), empty.edits().size()), (4, 4));
}
