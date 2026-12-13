//! Rust consumer coverage against the independent surface oracle.
use super::*;
#[path = "read_shader.rs"]
mod read_shader;
use mopmesh::workgroup::{
    SimplificationFace, SimplificationReport, SimplificationStop as Reason, VertexReport,
    gpu::{SetupError, Simplification},
};

#[test]
#[ignore = "requires a GPU adapter"]
fn simplify_and_refresh_normals_in_one_submission() {
    let (device, queue) = app::device();
    const LIMIT: u16 = 12;
    const WEIGHT: f32 = 0.125;
    let mut cases = [
        road_surface(true),
        road_surface(false),
        asymmetric(),
        seamed(false),
        seamed(true),
        disconnected(),
        Surface::new(&[[0.; 3]], &[]),
        sphere(),
    ]
    .map(|s| Case::new(s, 0, LIMIT.into(), WEIGHT));
    cases[7].s.vertices[1].position = cases[7].s.vertices[2].position;
    // Distinguish mathematically tied moves on tilted planar triangles.
    // The zero-weight case below separately checks all tied bids.
    for c in &mut cases[3..=4] {
        for (i, v) in c.s.vertices.iter_mut().enumerate() {
            v.scalar = (i * i + i) as f32;
        }
    }
    let targets = [0, 0, 5, 35, 35, 16, 0, 8];
    let triangles: Vec<Vec<_>> = cases
        .iter()
        .map(|c| c.s.faces.values().map(|f| f.tri).collect())
        .collect();
    let inputs: Vec<_> = cases
        .iter()
        .zip(&triangles)
        .map(|(c, t)| {
            MeshInput::new(c.s.vertices.len() as u32, t).with_spare(Counts {
                vertices: 2,
                edges: 5,
                faces: 2,
            })
        })
        .collect();
    let batch = Batch::build(&inputs).unwrap();
    let gpu = batch.upload(&device).unwrap();
    let data = pack(&batch, &cases);
    let mut marks = batch.constraints().unwrap();
    marks.protect_polyline(0, &ROAD).unwrap();
    let mask = storage(&device, "pins", marks.pinned_vertices().as_slice());
    let points = gpu
        .positions(&storage(&device, "positions", &data.points))
        .unwrap();
    let faces = storage(&device, "faces", &data.faces);
    let options = Simplification::per_mesh(&targets, LIMIT)
        .lock(&mask)
        .faces(&faces)
        .scalar_weight(WEIGHT);
    for concurrent in [false, true] {
        let pass = gpu
            .simplify(
                &points,
                if concurrent {
                    options.concurrent()
                } else {
                    options
                },
            )
            .unwrap();
        assert_ne!(pass.output().mesh(), gpu.mesh());
        assert_ne!(pass.positions().values(), points.values());
        let normals = pass.output().vertex_normals(pass.positions()).unwrap();
        let module = read_shader::read_shader(&device, "workgroup_simplification");
        let check = Kernel::new(&device, &module, "ready_counts", None);
        let old_counts = storage(&device, "old counts", &[[PAD; 2]; 8]);
        let counts = storage(&device, "counts", &[[PAD; 2]; 8]);
        let bind = |out| {
            check.bind(&[
                (0, pass.output().mesh()),
                (1, pass.positions().reports()),
                (2, normals.reports()),
                (3, pass.reports()),
                (4, out),
            ])
        };
        let stale = bind(&old_counts);
        let current = bind(&counts);
        let mut before = normals.prepare_readback().unwrap();
        let mut terminal = pass.prepare_readback().unwrap();
        let mut previous: Vec<SimplificationReport> = vec![];
        for run in 0..2 {
            let mut source = data.points.clone();
            let mut attributes = data.faces.clone();
            let tag = 1_000 * run;
            for d in batch.layout().meshes() {
                for v in 0..d.vertex_count {
                    let z = &mut source[(d.vertex_base + v) as usize][2];
                    *z = (f32::from_bits(*z) + run as f32).to_bits();
                }
                for f in 0..d.face_count {
                    attributes[(d.face_base + f) as usize][7] += tag;
                }
            }
            queue.write_buffer(points.values(), 0, bytemuck::cast_slice(&source));
            queue.write_buffer(&faces, 0, bytemuck::cast_slice(&attributes));
            let mut encoder = device.create_command_encoder(&Default::default());
            points.mark_written(&mut encoder);
            pass.encode(&mut encoder);
            if run > 0 {
                before.encode(&mut encoder).unwrap();
            }
            stale.encode(&mut encoder, cases.len() as u32);
            normals.encode(&mut encoder);
            current.encode(&mut encoder, cases.len() as u32);
            terminal.encode(&mut encoder).unwrap();
            let raw = app::finish(
                &device,
                &queue,
                encoder,
                &[
                    gpu.mesh(),
                    points.values(),
                    &faces,
                    pass.output().mesh(),
                    pass.positions().values(),
                    pass.vertex_origins(),
                    pass.faces(),
                    pass.history(),
                    pass.positions().reports(),
                    normals.reports(),
                    &old_counts,
                    &counts,
                ],
            );
            let reports = pollster::block_on(terminal.readback()).unwrap();
            let old = (run > 0).then(|| pollster::block_on(before.readback()).unwrap());
            let mut words = raw.as_slice();
            assert_eq!(take::<u32>(&mut words, batch.words().len()), batch.words());
            assert_eq!(take::<[u32; 4]>(&mut words, source.len()), source);
            assert_eq!(take::<[u32; 8]>(&mut words, attributes.len()), attributes);
            let out = Batch::from_words(take(&mut words, batch.words().len())).unwrap();
            let values = take::<[u32; 4]>(&mut words, source.len());
            let ids = take::<u32>(&mut words, source.len());
            let rows = take::<[u32; 8]>(&mut words, attributes.len());
            let log = take::<[u32; 4]>(&mut words, source.len());
            let stamps = take::<[u32; 6]>(&mut words, cases.len());
            let latest = take::<[u32; 6]>(&mut words, cases.len());
            assert_eq!(take::<[u32; 2]>(&mut words, cases.len()), [[0; 2]; 8]);
            let counts = take::<[u32; 2]>(&mut words, cases.len());
            assert!(words.is_empty());
            for (m, c) in cases.iter().enumerate() {
                let d = &out.layout().meshes()[m];
                let r = reports[m];
                assert_eq!(
                    counts[m],
                    if r.usable() {
                        [d.vertex_count, d.face_count]
                    } else {
                        [0; 2]
                    }
                );
                let stamp = VertexReport::from_words(&stamps[m]).unwrap();
                assert_eq!(stamp, r.positions);
                let now = VertexReport::from_words(&latest[m]).unwrap();
                if m == 7 {
                    assert_eq!(r.stop, Reason::BadInput);
                    assert!(!r.usable());
                    assert!(!matches!(now, VertexReport::Normals(_)));
                    continue;
                }
                assert!(
                    r.matches(stamp) && stamp.normals_match(now),
                    "mesh {m}: {r:?}"
                );
                let VertexReport::Positions(p) = stamp else {
                    unreachable!()
                };
                assert_eq!(
                    (p.revision, p.vertices, p.generation),
                    (d.revision, d.vertex_count, run + 1)
                );
                let mut base_revision = 1;
                if let Some(old) = &old {
                    assert!(!stamp.normals_match(old[m]));
                    assert!(!previous[m].matches(stamp));
                    let VertexReport::Positions(prior) = previous[m].positions else {
                        unreachable!()
                    };
                    base_revision = prior.revision + 1;
                }
                let goal = targets[m] as usize;
                let (expected, rounds) = if concurrent {
                    let trial = c.s.parallel(goal, LIMIT.into(), WEIGHT, INVALID, false);
                    (trial.result, trial.revisions)
                } else {
                    let result = c.s.simplify(goal, LIMIT.into(), WEIGHT).unwrap();
                    let rounds = (1..=result.edits.len() as u32).collect::<Vec<_>>();
                    (result, rounds)
                };
                assert_eq!(
                    p.revision,
                    base_revision + rounds.last().copied().unwrap_or(0)
                );
                let reason = match expected.stop {
                    Stop::Reached => Reason::Reached,
                    Stop::Budget => Reason::Budget,
                    Stop::Constrained => Reason::Constrained,
                };
                assert_eq!(r.stop, reason, "mesh {m}");
                assert_eq!(r.faces as usize, expected.faces.len());
                assert_eq!(r.edits as usize, expected.edits.len());
                let vb = d.vertex_base as usize;
                for (i, edit) in expected.edits.iter().enumerate() {
                    let [a, b, cost, revision] = log[vb + i];
                    assert_eq!(revision, base_revision + rounds[i]);
                    assert_eq!(
                        (a, b),
                        (edit.remove, edit.keep),
                        "mesh {m} edit {i} run {run} concurrent {concurrent}, gpu cost {}, expected {}",
                        f32::from_bits(cost),
                        edit.cost
                    );
                    compare_cost(cost, edit.cost);
                }
                for v in vb..vb + d.vertex_count as usize {
                    assert_eq!(values[v], source[vb + ids[v] as usize]);
                }
                let mut actual = BTreeMap::new();
                for f in 0..d.face_count {
                    let row = &rows[(d.face_base + f) as usize];
                    let a = SimplificationFace::from_words(row).unwrap();
                    let tri = out
                        .mesh(m)
                        .unwrap()
                        .face_vertices(f)
                        .unwrap()
                        .map(|v| ids[vb + v as usize]);
                    actual.insert(
                        a.original - tag,
                        Face {
                            tri,
                            uv: a.uv,
                            material: a.material,
                        },
                    );
                }
                assert_eq!(actual, expected.faces);
            }
            assert_eq!(
                (reports[0].faces, reports[0].stop),
                (28, Reason::Constrained)
            );
            assert_eq!((reports[1].faces, reports[1].stop), (24, Reason::Budget));
            assert_eq!(reports[2].stop, Reason::Reached);
            previous = reports;
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn tilted_planar_ties_use_the_actual_shader_prices() {
    let (device, queue) = app::device();
    let c = Case::new(seamed(false), 46, 1, 0.);
    let triangles: Vec<_> = c.s.faces.values().map(|f| f.tri).collect();
    let batch = Batch::build(&[MeshInput::new(35, &triangles)]).unwrap();
    let data = pack(&batch, [&c]);
    let gpu = batch.upload(&device).unwrap();
    let input = storage(&device, "points", &data.points);
    let a = gpu.positions(&input).unwrap();
    let attrs = storage(&device, "faces", &data.faces);
    let pass = gpu
        .simplify(&a, Simplification::to_faces(46, 1).faces(&attrs))
        .unwrap();
    let module = module(&device);
    let check = Validator::with_rules(&device, 64, ValidationRules::simplicial())
        .unwrap()
        .for_batch(&gpu)
        .unwrap();
    let state = storage(&device, "clusters", &[[PAD; 24]; 35]);
    let jobs = storage(&device, "jobs", &data.controls);
    let pins = storage(&device, "pins", &data.pins);
    let edges = batch.mesh(0).unwrap().edges();
    let bids = storage(&device, "bids", &vec![[PAD; 4]; edges.len()]);
    let kernel = |name| {
        Kernel::new(
            &device,
            &module,
            name,
            Some(WorkgroupConfig::linear(64).with_scratch_words(64)),
        )
    };
    let mut encoder = device.create_command_encoder(&Default::default());
    a.mark_written(&mut encoder);
    check.encode(&mut encoder);
    kernel("initialize")
        .bind(&[
            (0, gpu.mesh()),
            (2, &input),
            (3, &attrs),
            (4, &state),
            (5, &jobs),
            (6, check.reports()),
            (7, &bids),
            (9, &pins),
        ])
        .encode(&mut encoder, 1);
    kernel("inspect")
        .bind(&[(0, gpu.mesh()), (4, &state), (5, &jobs), (7, &bids)])
        .encode(&mut encoder, 1);
    pass.encode(&mut encoder);
    let raw = app::finish(
        &device,
        &queue,
        encoder,
        &[&bids, pass.history(), pass.reports(), pass.vertex_origins()],
    );
    let mut words = raw.as_slice();
    let rows = take::<[u32; 4]>(&mut words, edges.len());
    let first = take::<[u32; 4]>(&mut words, 35)[0];
    let r = SimplificationReport::from_words(&take::<u32>(&mut words, SimplificationReport::WORDS))
        .unwrap();
    assert_eq!((r.stop, r.edits, r.faces), (Reason::Reached, 1, 46));
    let ids = take::<u32>(&mut words, 35);
    for v in [3, 10, 17, 24, 31] {
        assert!(ids[..34].contains(&v));
    }
    let legal = c.s.first_offers(0.);
    let mut prices = BTreeMap::new();
    for [a, b, left, right] in rows {
        for (remove, keep, price) in [(b, a, left), (a, b, right)] {
            if let Some(e) = legal.iter().find(|e| (e.remove, e.keep) == (remove, keep)) {
                compare_cost(price, e.cost);
                prices.insert((remove, keep), price);
            } else {
                assert_eq!(price, INVALID);
            }
        }
    }
    assert_eq!(prices.len(), legal.len());
    let (&(remove, keep), &price) = prices
        .iter()
        .min_by_key(|&(&pair, &cost)| (cost, pair))
        .unwrap();
    assert_eq!(first[..3], [remove, keep, price]);
    let exact = c.s.simplify(46, 1, 0.).unwrap();
    let chosen = legal
        .iter()
        .find(|e| (e.remove, e.keep) == (remove, keep))
        .unwrap();
    assert_eq!(chosen.cost, exact.edits[0].cost);
    eprintln!(
        "tilted plane 8→0 and 8→1 GPU prices {:?}, selected {remove}→{keep}",
        [(8, 0), (8, 1)].map(|pair| f32::from_bits(prices[&pair]))
    );
}

#[test]
#[ignore = "requires a GPU adapter"]
fn default_inputs_strict_validation_stale_positions_and_exhaustion() {
    let (device, queue) = app::device();
    for rule in [
        Simplification::to_faces(5, 2),
        Simplification::to_faces(5, 2).concurrent(),
    ] {
        let s = asymmetric();
        let tri: Vec<_> = s.faces.values().map(|f| f.tri).collect();
        let pillow = [[0, 1, 2], [0, 2, 1]];
        let batch = Batch::build(&[MeshInput::new(6, &tri), MeshInput::new(3, &pillow)]).unwrap();
        let gpu = batch.upload(&device).unwrap();
        let mut points: Vec<_> = s
            .vertices
            .iter()
            .map(|v| {
                let [x, y, z] = v.position;
                [x, y, z, 0f32]
            })
            .collect();
        points.extend_from_within(0..3);
        let source = gpu
            .positions(&storage(&device, "current", &points))
            .unwrap();
        let pass = gpu.simplify(&source, rule).unwrap();
        let normals = pass.output().vertex_normals(pass.positions()).unwrap();
        let execute = |publish: bool| {
            let mut encoder = device.create_command_encoder(&Default::default());
            if publish {
                source.mark_written(&mut encoder);
            }
            pass.encode(&mut encoder);
            normals.encode(&mut encoder);
            let data = app::finish(
                &device,
                &queue,
                encoder,
                &[pass.reports(), normals.reports(), pass.faces()],
            );
            let mut words = data.as_slice();
            let results: Vec<_> = take::<[u32; 9]>(&mut words, 2)
                .iter()
                .map(|w| SimplificationReport::from_words(w).unwrap())
                .collect();
            let ns = take::<[u32; 6]>(&mut words, 2);
            let faces = take::<[u32; 8]>(&mut words, tri.len() + 2);
            let r = results[0];
            let n = VertexReport::from_words(&ns[0]).unwrap();
            assert_eq!(r.usable(), r.positions.normals_match(n));
            if r.usable() {
                assert_eq!((r.edits, r.faces), (2, 4));
                assert_eq!(results[1].stop, Reason::BadInput);
                for face in &faces[..4] {
                    assert_eq!(face[..7], [0; 7]);
                    assert!(face[7] < 8);
                }
            } else {
                assert!(!matches!(n, VertexReport::Normals(_)));
            }
            r
        };
        assert_eq!(execute(false).stop, Reason::Stale);
        let first = execute(true);
        assert_eq!(first.stop, Reason::Reached);
        // An external topology edit invalidates the input positions. A failed
        // replay must also invalidate the previously successful output.
        let revision = (mopmesh::workgroup::HEADER_WORDS as u64 + 12) * 4;
        queue.write_buffer(gpu.mesh(), revision, &11u32.to_le_bytes());
        assert_eq!(execute(false).stop, Reason::Stale);
        queue.write_buffer(pass.output().mesh(), revision, &47u32.to_le_bytes());
        let next = execute(true);
        let VertexReport::Positions(stamp) = next.positions else {
            unreachable!()
        };
        assert_eq!((stamp.revision, stamp.generation), (50, 2));
        // Losing the visible descriptor must not reset its publication counter.
        queue.write_buffer(pass.output().mesh(), 0, &0u32.to_le_bytes());
        let VertexReport::Positions(stamp) = execute(false).positions else {
            unreachable!()
        };
        assert_eq!((stamp.revision, stamp.generation), (53, 3));
        queue.write_buffer(
            pass.output().mesh(),
            revision,
            &(u32::MAX - 2).to_le_bytes(),
        );
        let exhausted = execute(false);
        assert_eq!((exhausted.stop, exhausted.edits), (Reason::Exhausted, 1));
        assert_eq!(execute(false).stop, Reason::Exhausted);
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn setup_rejects_bad_bindings_and_handles_empty_batches() {
    let (device, queue) = app::device();
    let batch = Batch::build(&[MeshInput::new(3, &[[0, 1, 2]])]).unwrap();
    let gpu = batch.upload(&device).unwrap();
    let other = batch.upload(&device).unwrap();
    let values = storage(
        &device,
        "values",
        &[[0f32; 4], [1., 0., 0., 0.], [0., 1., 0., 0.]],
    );
    let p = gpu.positions(&values).unwrap();
    let options = Simplification::to_faces(0, 0);
    for weight in [-1., f32::NAN, f32::INFINITY, 1_048_577.] {
        assert_eq!(
            gpu.simplify(&p, options.scalar_weight(weight)).unwrap_err(),
            SetupError::InvalidScalarWeight
        );
    }
    assert_eq!(
        other.simplify(&p, options).unwrap_err(),
        SetupError::WrongBatch
    );
    for b in [
        gpu.mesh(),
        gpu.claims(),
        gpu.edits(),
        p.values(),
        p.reports(),
    ] {
        assert_eq!(
            gpu.simplify(&p, options.lock(b)).unwrap_err(),
            SetupError::AliasedBuffers
        );
        assert_eq!(
            gpu.simplify(&p, options.faces(b)).unwrap_err(),
            SetupError::AliasedBuffers
        );
    }
    assert_eq!(
        gpu.simplify(&p, Simplification::per_mesh(&[], 1))
            .unwrap_err(),
        SetupError::TargetCount {
            expected: 1,
            supplied: 0
        }
    );
    let short = storage(&device, "short", &[1u32]);
    for rule in [options.lock(&short), options.faces(&short)] {
        assert!(matches!(
            gpu.simplify(&p, rule),
            Err(SetupError::TooShort { .. })
        ));
    }
    assert_eq!(
        gpu.simplify(&p, options.lock(&short).faces(&short))
            .unwrap_err(),
        SetupError::AliasedBuffers
    );
    let empty = Batch::build(&[]).unwrap().upload(&device).unwrap();
    let dummy = empty
        .positions(&storage(&device, "dummy", &[[0f32; 4]]))
        .unwrap();
    let noop = empty
        .simplify(&dummy, Simplification::per_mesh(&[], u16::MAX).concurrent())
        .unwrap();
    let pass = gpu.simplify(&p, options).unwrap();
    let mut none = noop.prepare_readback().unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    noop.encode(&mut encoder);
    none.encode(&mut encoder).unwrap();
    p.mark_written(&mut encoder);
    pass.encode(&mut encoder);
    let raw = app::finish(
        &device,
        &queue,
        encoder,
        &[
            noop.output().mesh(),
            pass.reports(),
            pass.positions().values(),
            pass.vertex_origins(),
        ],
    );
    assert!(pollster::block_on(none.readback()).unwrap().is_empty());
    let mut words = raw.as_slice();
    let copied =
        Batch::from_words(take(&mut words, empty.layout().sizes().mesh_words as usize)).unwrap();
    assert!(copied.layout().meshes().is_empty());
    let r = SimplificationReport::from_words(&take::<u32>(&mut words, SimplificationReport::WORDS))
        .unwrap();
    assert_eq!((r.stop, r.edits, r.faces), (Reason::Budget, 0, 1));
    assert_eq!(
        take::<[f32; 4]>(&mut words, 3),
        [[0f32; 4], [1., 0., 0., 0.], [0., 1., 0., 0.]]
    );
    assert_eq!(words, [0, 1, 2]);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn a_second_pass_consumes_only_published_meshes() {
    let (device, queue) = app::device();
    let s = asymmetric();
    let tri: Vec<_> = s.faces.values().map(|f| f.tri).collect();
    let mesh = MeshInput::new(6, &tri);
    // Isolated vertices allow the count boundary to be tested cheaply.
    let batch = Batch::build(&[mesh, MeshInput::new(65_537, &[]), mesh]).unwrap();
    let gpu = batch.upload(&device).unwrap();
    let mut points = vec![[0f32; 4]; batch.layout().sizes().rows.vertices as usize];
    for m in [0, 2] {
        for (i, v) in s.vertices.iter().enumerate() {
            let [x, y, z] = v.position;
            points[batch.layout().meshes()[m].vertex_base as usize + i] = [x, y, z, 0.];
        }
    }
    let current = gpu.positions(&storage(&device, "source", &points)).unwrap();
    let first = gpu
        .simplify(&current, Simplification::to_faces(6, 1).concurrent())
        .unwrap();
    let second = first
        .output()
        .simplify(
            first.positions(),
            Simplification::to_faces(4, 1).faces(first.faces()),
        )
        .unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    gpu.publish_positions(&current, 0..2)
        .unwrap()
        .encode(&mut encoder);
    first.encode(&mut encoder);
    second.encode(&mut encoder);
    let raw = app::finish(
        &device,
        &queue,
        encoder,
        &[first.reports(), second.reports(), second.faces()],
    );
    let mut words = raw.as_slice();
    let reports: Vec<_> = take::<[u32; SimplificationReport::WORDS]>(&mut words, 6)
        .iter()
        .map(|s| SimplificationReport::from_words(s).unwrap())
        .collect();
    assert_eq!((reports[0].stop, reports[0].faces), (Reason::Reached, 6));
    assert_eq!(reports[1].stop, Reason::Resource);
    assert_eq!(reports[2].stop, Reason::Stale);
    assert_eq!((reports[3].stop, reports[3].faces), (Reason::Reached, 4));
    assert_eq!(reports[4].stop, Reason::Stale);
    assert_eq!(reports[5].stop, Reason::Stale);
    let tags: BTreeSet<_> = take::<[u32; 8]>(&mut words, 4)
        .iter()
        .map(|a| a[7])
        .collect();
    let expected = s.simplify(6, 1, 0.).unwrap();
    assert_eq!(tags.len(), 4);
    assert!(tags.iter().all(|id| expected.faces.contains_key(id)));
}
