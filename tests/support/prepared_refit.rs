use super::{app, decode, finish, storage};
use mopmesh::workgroup::{
    Batch, HEADER_WORDS, MeshInput, PreparedReport, QueryStatus as S, VertexReport,
    gpu::Preparation,
};

#[test]
fn reject_inconsistent_refit_indicators() {
    let mut row = [1, 0, 1, 1, 1, 1, 0, 3, 11, 2, 0, 0, 1, 2, 13, 1u32];
    let read = |words: &[u32; 16]| PreparedReport::from_bytes(bytemuck::cast_slice(words));
    assert!(read(&row).unwrap().refitted);
    row[13] = 1;
    assert!(read(&row).is_none());
    row[13] = 2;
    row[14] = 9;
    row[12] = 0;
    assert!(read(&row).is_none());
    row[14] = 13;
    row[0] = 2;
    row[4] = 0;
    row[15] = 2;
    assert!(read(&row).is_none());
}

// Move a sparse tree, changing which face is missing across lane tiles.
// Check neighboring meshes (a singleton and an empty slot) independently.
#[test]
#[ignore = "requires a GPU adapter"]
fn refit_matches_fresh_index_and_checks_live_source() {
    let (device, queue) = app::device();
    let module = device.create_shader_module(mopmesh::wgpu::ShaderModuleDescriptor {
        label: Some("live source"),
        source: mopmesh::wgpu::ShaderSource::Wgsl(app::shader("workgroup_prepared").into()),
    });
    let kernel = app::Kernel::new(&device, &module, "check_current", None);
    const N: u32 = 137;
    let faces = (0..N)
        .map(|i| [i * 3, i * 3 + 1, i * 3 + 2])
        .collect::<Vec<_>>();
    let batch = Batch::build(&[
        MeshInput::new(N * 3, &faces),
        MeshInput::new(3, &faces[..1]),
        MeshInput::new(0, &[]),
    ])
    .unwrap();
    let gpu = batch.upload(&device).unwrap();
    let mut xyz = vec![[0f32; 4]; (N as usize + 1) * 3];
    let values = storage(&device, "moving positions", &xyz);
    let pos = gpu.positions(&values).unwrap();
    let base = Preparation::new(N).with_features();
    let auto = gpu.prepare_surface(&pos, base.with_refit()).unwrap();
    let always = gpu.prepare_surface(&pos, base.with_index()).unwrap();
    let current = storage(&device, "which captures are current", &[0u32; 3]);
    let inspect = kernel.bind(&[
        (0, auto.descriptors()),
        (1, auto.triangles()),
        (2, auto.nodes()),
        (7, gpu.mesh()),
        (8, pos.reports()),
        (9, &current),
    ]);
    let mut mesh = batch.layout().meshes()[0];
    let mut prior = None::<PreparedReport>;
    for (i, (skip, reuse)) in [
        (2, false),
        (2, true),
        (131, false),
        (131, true),
        (131, false),
        (131, false),
        (131, false),
        (131, true),
        (N, false),
        (N, true),
    ]
    .into_iter()
    .enumerate()
    {
        if i == 4 {
            mesh.revision += 1;
            queue.write_buffer(
                gpu.mesh(),
                ((HEADER_WORDS + 12) * 4) as u64,
                &mesh.revision.to_le_bytes(),
            );
        }
        for (j, t) in xyz.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let x = (j as f32 * 2. - i as f32) * 2.;
            let h = if (j as u32) < N && j as u32 == skip {
                0.
            } else {
                1.
            };
            t.copy_from_slice(&[
                [x, 0., 0., 1.],
                [x + 1., 0., 0., 1.],
                [x, h, i as f32 * h, 1.],
            ]);
        }
        if i == 5 {
            xyz[0][0] = f32::NAN;
        }
        queue.write_buffer(&values, 0, bytemuck::cast_slice(&xyz));
        let mut encoder = device.create_command_encoder(&Default::default());
        pos.mark_written(&mut encoder);
        inspect.encode(&mut encoder, 1u32);
        let before = finish(&device, &queue, encoder, &[&current, pos.reports()]);
        assert_eq!(&before[..3], &[0; 3]);
        let positions = VertexReport::from_words(&before[3..9]).unwrap();
        if let Some(old) = prior {
            assert!(!old.matches(&mesh, positions));
        }
        let mut encoder = device.create_command_encoder(&Default::default());
        auto.encode(&mut encoder);
        always.encode(&mut encoder);
        inspect.encode(&mut encoder, 1u32);
        let out = finish(
            &device,
            &queue,
            encoder,
            &[
                &current,
                auto.descriptors(),
                always.descriptors(),
                auto.nodes(),
                always.nodes(),
            ],
        );
        assert_eq!(&out[..3], &[u32::from(i != 5), 1, 1]);
        let slots = decode(
            &out[3..99],
            PreparedReport::BYTES,
            PreparedReport::from_bytes,
        );
        for m in 0..3 {
            assert_eq!(slots[m].epoch, i as u32 + 1);
            assert_eq!(
                slots[m].refitted,
                [reuse, i != 0, false][m],
                "step {i} mesh {m}"
            );
            assert_eq!(
                PreparedReport {
                    refitted: false,
                    ..slots[m]
                },
                slots[m + 3]
            );
        }
        let (refit, fresh) = out[99..].split_at((out.len() - 99) / 2);
        assert_eq!(refit, fresh, "step {i}");
        assert_eq!(slots[0].status, if i == 5 { S::BadInput } else { S::Hit });
        assert_eq!(slots[0].matches(&mesh, positions), i != 5);
        assert!(!slots[0].matches(&batch.layout().meshes()[1], positions));
        prior = Some(slots[0]);
    }
}
