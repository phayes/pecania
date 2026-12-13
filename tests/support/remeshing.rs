//! Exercise the public pass and downstream consumers without any
//! intermediate readback. The fixtures share a dispatch and stop independently.
#[path = "read_shader.rs"]
mod read_shader;
use super::{Batch, Counts, MeshInput, app, closed, square, storage, take};
use mopmesh::workgroup::{
    RemeshingStop as Stop, VertexReport,
    gpu::{Remeshing, SetupError},
};

#[test]
#[ignore = "requires a GPU adapter"]
fn publish_accepted_rounds() {
    let (device, queue) = app::device();
    let meshes = [square(), square(), square(), square(), closed()];
    let triangles = meshes.each_ref().map(|s| s.triangles());
    let inputs: Vec<_> = meshes
        .iter()
        .zip(&triangles)
        .enumerate()
        .map(|(i, (s, t))| {
            let input = MeshInput::new(s.next_id, t);
            if i == 0 {
                input
            } else {
                input.with_spare(Counts {
                    vertices: 6,
                    edges: 18,
                    faces: 12,
                })
            }
        })
        .collect();
    let batch = Batch::build(&inputs).unwrap();
    let layout = batch.layout();
    let mut points = layout.vertex_values([0f32; 4]).unwrap();
    for (m, s) in meshes.iter().enumerate() {
        for (&id, &[x, y, z]) in &s.points {
            points
                .set(m, id, [x as f32, y as f32, z as f32, (100 + id) as f32])
                .unwrap();
        }
    }
    let mut marks = batch.constraints().unwrap();
    marks.protect_polyline(2, &[0, 3]).unwrap();
    let mut charts = layout.face_values(42u32).unwrap();
    charts.set(3, 1, 97).unwrap();
    let chart_data = storage(&device, "charts", charts.as_slice());
    let pins = storage(&device, "pins", marks.pinned_vertices().as_slice());
    let edges = storage(&device, "edges", marks.protected_edges().as_slice());
    let gpu = batch.upload(&device).unwrap();
    let source = gpu
        .positions(&storage(&device, "positions", points.as_slice()))
        .unwrap();
    let original = gpu.capture_surface(&source, 64).unwrap();
    let options = Remeshing::per_mesh(&original, &[1.; 5], 6)
        .lock(&pins)
        .protect(&edges)
        .charts(&chart_data)
        .check_distance(0.25, 64);
    assert!(matches!(
        gpu.remesh(&source, options.protect(&pins)),
        Err(SetupError::AliasedBuffers)
    ));
    let pass = gpu.remesh(&source, options).unwrap();
    let normals = pass.output().vertex_normals(pass.positions()).unwrap();
    let module = read_shader::read_shader(&device, "workgroup_remeshing");
    let remaining = storage(&device, "unprotected", &[u32::MAX; 5]);
    let count = app::Kernel::new(&device, &module, "count_unprotected", None).bind(&[
        (0, pass.output().mesh()),
        (1, pass.positions().reports()),
        (2, pass.reports()),
        (3, &remaining),
    ]);
    let mut terminal = pass.prepare_readback().unwrap();
    let mut prior = None;
    for run in 0..2 {
        let mut encoder = device.create_command_encoder(&Default::default());
        if run == 0 {
            source.mark_written(&mut encoder);
            original.encode(&mut encoder);
        }
        pass.encode(&mut encoder);
        normals.encode(&mut encoder);
        count.encode(&mut encoder, meshes.len() as u32);
        terminal.encode(&mut encoder).unwrap();
        let raw = app::finish(
            &device,
            &queue,
            encoder,
            &[
                gpu.mesh(),
                source.values(),
                pass.output().mesh(),
                pass.positions().values(),
                pass.vertex_ids(),
                pass.pins(),
                pass.protected_edges(),
                pass.charts(),
                normals.reports(),
                &remaining,
            ],
        );
        let reports = pollster::block_on(terminal.readback()).unwrap();
        let mut words = raw.as_slice();
        assert_eq!(take::<u32>(&mut words, batch.words().len()), batch.words());
        let n = points.as_slice().len();
        assert_eq!(take::<[f32; 4]>(&mut words, n), points.as_slice());
        let out = Batch::from_words(take(&mut words, batch.words().len())).unwrap();
        let values = take::<[f32; 4]>(&mut words, n);
        let ids = take::<u32>(&mut words, n);
        let locked = take::<u32>(&mut words, n);
        let segments = take::<u32>(&mut words, layout.sizes().rows.edges as usize);
        let labels = take::<u32>(&mut words, layout.sizes().rows.faces as usize);
        for (m, r) in reports.iter().enumerate() {
            let d = out.layout().meshes()[m];
            let normal = VertexReport::from_words(&take(&mut words, VertexReport::WORDS)).unwrap();
            assert!(
                r.usable() && r.positions.normals_match(normal),
                "{m} {r:?} {normal:?}"
            );
            assert_eq!(
                r.counts,
                Counts {
                    vertices: d.vertex_count,
                    edges: d.edge_count,
                    faces: d.face_count
                }
            );
            let VertexReport::Positions(stamp) = r.positions else {
                unreachable!()
            };
            assert_eq!(stamp.revision, d.revision);
            assert_eq!(stamp.generation, run + 1);
        }
        let counts = take::<u32>(&mut words, meshes.len());
        assert_eq!(&counts[..4], &[1, 0, 0, 0]);
        assert_eq!(reports[0].stop, Stop::NeedCapacity);
        assert_eq!(reports[0].required_capacity(), Some(reports[1].counts));
        assert_eq!(reports[0].rounds, 0);
        assert_eq!(reports[0].geometry.long_edges, 1);
        assert_eq!(reports[1].geometry.long_edges, 0);
        assert_eq!(reports[1].stop, Stop::Stationary);
        assert_eq!((reports[1].rounds, reports[1].splits), (2, 1));
        let d = out.layout().meshes()[1];
        let v = d.vertex_base as usize;
        assert_eq!(&ids[v..v + 5], &[0, 1, 2, 3, 4]);
        assert_eq!(&locked[v..v + 5], &[1, 1, 1, 1, 0]);
        assert_eq!(values[v + 4], [0.5, 0.5, 0., 0.]);
        assert_eq!(values[v + 2][3], 102.);
        for m in [2, 3] {
            let d = out.layout().meshes()[m];
            assert_eq!(reports[m].stop, Stop::Stationary);
            assert_eq!(reports[m].splits, 0);
            assert_eq!(reports[m].geometry.protected_violations, 1);
            let e = out.mesh(m).unwrap().edge_between(0, 3).unwrap();
            assert_ne!(segments[(d.edge_base + e) as usize], 0);
        }
        let f = out.layout().meshes()[3].face_base as usize;
        assert_eq!(&labels[f..f + 2], &[42, 97]);
        let r = reports[4];
        eprintln!("stretched octahedron {r:?}");
        assert_eq!(r.stop, Stop::Deviation);
        assert!(r.rounds > 0 && r.rounds < 6);
        assert!(r.to_original.max(r.from_original) <= 0.25);
        if let Some(revision) = prior {
            assert!(out.layout().meshes()[4].revision > revision);
        }
        prior = Some(out.layout().meshes()[4].revision);
    }

    // Simulate the last publication counter on one mesh. A failure while
    // stamping the output must still leave the whole report array decodable.
    let generation_word = VertexReport::WORDS + 4;
    queue.write_buffer(
        pass.positions().reports(),
        (generation_word * 4) as u64,
        bytemuck::bytes_of(&u32::MAX),
    );
    // A WESL caller can also supply a stale source and forget to
    // initialize the destination slot. The refusal still has to decode.
    for stamps in [source.reports(), pass.positions().reports()] {
        queue.write_buffer(
            stamps,
            (2 * VertexReport::BYTES) as u64,
            &[0; VertexReport::BYTES],
        );
    }
    let mut encoder = device.create_command_encoder(&Default::default());
    pass.encode(&mut encoder);
    count.encode(&mut encoder, meshes.len() as u32);
    terminal.encode(&mut encoder).unwrap();
    let counts = app::finish(&device, &queue, encoder, &[&remaining]);
    let reports = pollster::block_on(terminal.readback()).unwrap();
    assert_eq!(reports[1].stop, Stop::Exhausted);
    assert!(!reports[1].usable());
    assert_eq!(reports[1].rounds, 0);
    assert_eq!(reports[2].stop, Stop::BadInput);
    assert_eq!(&counts[..4], &[1, u32::MAX, u32::MAX, 0]);
    assert!(reports[4].usable());
}
