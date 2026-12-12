use super::*;

#[test]
#[ignore = "needs a GPU"]
fn locally_valid_overlaps_require_complete_matching_owners() {
    let (device, queue) = support::device();
    let mut batch = PairBatch::build(&CASES);
    // Valid-looking spare rows must be ignored, even when they duplicate
    // owners or appear to supply a missing vertex.
    for d in batch.topology.layout().meshes() {
        let base = d.vertex_base + d.edge_base + d.face_base;
        batch.rows[(base + d.vertex_count) as usize] = [20, 0, 0, 0];
        batch.rows[(base + d.vertex_capacity + d.edge_count) as usize] = [0, 1, 0, 0];
    }
    for lanes in [1, 3, 64, 128, 256] {
        let checks = inspect(&device, &queue, &batch, lanes);
        assert_eq!(
            checks,
            [0, 10, 12, 12, 8, 8, 48, 32, 8, 4, 8, 4, 4, 2, 0],
            "{lanes} lanes"
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn validate_consistency_without_assuming_the_original_owner_map() {
    let (device, queue) = support::device();
    let mut batch = PairBatch::build(&[Case::Clean; 2]);
    let seam = Grid::new().edges[&edge(7, 12)];
    for (m, d) in batch.topology.layout().meshes().iter().enumerate() {
        let base = (d.vertex_base + d.edge_base + d.face_base + d.vertex_capacity) as usize;
        let row = batch.rows[base..base + d.edge_count as usize]
            .iter_mut()
            .find(|r| r[0] == seam)
            .unwrap();
        if m < 2 {
            // Both sides agree to reassign an edge with two complete fans.
            row[1] = 1;
        } else if m == 3 {
            // Represent that same edge by two different IDs, each with
            // exactly one owner. Counts alone would pass.
            row[0] = batch.expected[1][1];
            row[1] = 1;
            batch.expected[1][1] += 1;
        }
    }
    assert_eq!(inspect(&device, &queue, &batch, 3), [0, 8 | 16]);
}

// The reference edits the original global triangle soup by substitution.
// Construct each expected row without consulting the local patch numbering.
fn cycle(mut triangle: Face) -> Face {
    let start = (0..3).min_by_key(|&i| triangle[i]).unwrap();
    triangle.rotate_left(start);
    triangle
}

fn check_split(trial: &Trial, pair: usize, endpoints: [u32; 2]) {
    let grid = Grid::new();
    let [a, b] = endpoints;
    let [new_v, new_e, new_f, _] = grid.spec();
    let mut vertices = BTreeMap::new();
    let mut edges = BTreeMap::new();
    let mut faces = BTreeMap::new();
    for v in 0..new_v {
        vertices.insert(
            v,
            (u32::from(v % 5 > 2), 2 * (v % 5) + ((2 * (v / 5)) << 16)),
        );
    }
    vertices.insert(new_v, (0, 4 + ((a / 5 + b / 5) << 16)));
    for (&[u, v], &id) in &grid.edges {
        let owner = u32::from(u % 5 > 2 || v % 5 > 2);
        let incidence = grid
            .faces
            .iter()
            .filter(|f| f.contains(&u) && f.contains(&v))
            .count();
        let tag = if u % 5 == 2 && v % 5 == 2 {
            84
        } else {
            u32::from(incidence == 1)
        };
        if [u, v] == endpoints {
            edges.insert(id, (owner, tag, edge(a, new_v)));
            edges.insert(new_e, (owner, tag, edge(new_v, b)));
        } else {
            edges.insert(id, (owner, tag, [u, v]));
        }
    }
    for (id, &t) in grid.faces.iter().enumerate() {
        let owner = u32::from(t.iter().any(|v| v % 5 > 2));
        let material = 7 + owner;
        if t.contains(&a) && t.contains(&b) {
            let ia = t.iter().position(|&v| v == a).unwrap();
            let side = u32::from(t[(ia + 1) % 3] != b);
            let opposite = *t.iter().find(|v| !endpoints.contains(v)).unwrap();
            let replace = |old| cycle(t.map(|v| if v == old { new_v } else { v }));
            edges.insert(new_e + 1 + side, (owner, 0, edge(new_v, opposite)));
            faces.insert(id as u32, (owner, material, replace(b)));
            faces.insert(new_f + side, (owner, material, replace(a)));
        } else {
            faces.insert(id as u32, (owner, material, cycle(t)));
        }
    }
    assert_eq!((vertices.len(), edges.len(), faces.len()), (21, 46, 26));
    let layout = BatchLayout::from_words(&trial.words).unwrap();
    let mut owned = BTreeMap::new();
    let mut owner_keys = BTreeSet::new();
    for side in 0..2 {
        let d = layout.meshes()[2 * pair + side];
        assert_eq!(d.revision, 1);
        let vb = d.vertex_base + d.edge_base + d.face_base;
        let eb = vb + d.vertex_capacity;
        let fb = eb + d.edge_capacity;
        let vertex = |i: u32| trial.rows[(vb + i) as usize][0];
        for (kind, (base, count)) in [(vb, d.vertex_count), (eb, d.edge_count), (fb, d.face_count)]
            .into_iter()
            .enumerate()
        {
            for i in 0..count {
                let [id, owner, revision, tag] = trial.rows[(base + i) as usize];
                assert_eq!(revision, 1);
                if owner == side as u32 {
                    assert!(owner_keys.insert((kind, id)));
                }
                match kind {
                    0 => assert_eq!(vertices[&id], (owner, tag)),
                    1 => {
                        let [u, v] =
                            [0, 1].map(|j| vertex(trial.words[(d.ev + 2 * i + j) as usize]));
                        assert_eq!(edges[&id], (owner, tag, edge(u, v)));
                    }
                    _ => {
                        let triangle = [0, 1, 2].map(|j| {
                            let oriented = trial.words[(d.fe + 3 * i + j) as usize];
                            vertex(trial.words[(d.ev + oriented) as usize])
                        });
                        assert_eq!(faces[&id], (owner, tag, cycle(triangle)));
                        if owner == side as u32 {
                            assert!(owned.insert(id, triangle).is_none());
                        }
                    }
                }
            }
        }
    }
    assert_eq!(owner_keys.len(), vertices.len() + edges.len() + faces.len());
    let triangles: Vec<_> = owned.into_values().collect();
    let rebuilt = Batch::build(&[MeshInput::new(21, &triangles)]).unwrap();
    let sizes = rebuilt.layout().sizes();
    let result = ValidationRules::simplicial()
        .validate_packed(rebuilt.words(), sizes.claim_words, sizes.edit_words, &[])
        .unwrap();
    assert_eq!(result[0].edge_count, 46);
}

#[test]
#[ignore = "needs a GPU"]
fn split_shared_edges_under_contention_or_keep_both_originals() {
    let (device, queue) = support::device();
    let g = Grid::new();
    let mut cases = [Case::Clean; 17];
    cases[9] = Case::Stale;
    cases[10] = Case::Disagree;
    let batch = PairBatch::with_spare(&cases, |m| {
        let mut spare = SPARE;
        match (m / 2, m % 2) {
            (3, 1) => spare.vertices = 0,
            (4, 0) => spare.edges = 2,
            (5, 1) => spare.faces = 1,
            _ => {}
        }
        spare
    });
    let mut jobs = [requests(); 17];
    jobs[1][1][2] = 21;
    jobs[2][0][2] = 10; // tie goes to slot zero
    jobs[6][0][3] = 1; // left updated alone
    jobs[7][0][3] = 2; // right has a bad feature
    jobs[8][0][3] = 3; // right fails strict local validation
    jobs[11][0][1] = 1;
    jobs[11][1][1] = 1;
    jobs[12][0][0] = g.edges[&edge(1, 2)]; // physical boundary
    jobs[12][1][0] = g.edges[&edge(0, 5)]; // only one copy
    jobs[13][0][0] = INVALID; // malformed high bid cannot block slot one
    jobs[14][0][2] = INVALID; // unencodable priority
    jobs[15][0][0] = g.edges[&edge(12, 17)];
    jobs[15][0][2] = 0x7fff_fffe;
    jobs[16][0][2] = 0;
    jobs[16][1][2] = 0;
    let mut first = None;
    for lanes in [1, 3, 64, 128, 256] {
        let t = run(&device, &queue, &batch, &jobs, lanes);
        let layout = BatchLayout::from_words(&t.words).unwrap();
        for (pair, &[bank, code, id, bits, _]) in t.decisions.iter().enumerate() {
            let revision = |side: usize| layout.meshes()[2 * pair + side].revision;
            match pair {
                3..=5 => assert_eq!([bank, code, id, bits], [0, 3, INVALID, 0]),
                6..=8 => {
                    assert_eq!([bank, code, id], [0, 4, jobs[pair][0][0]]);
                    assert_ne!(bits & [2, 8, 1][pair - 6], 0);
                    assert_eq!((revision(0), revision(1)), (1, u32::from(pair != 6)));
                }
                9 | 10 => assert_eq!(
                    [bank, code, id, bits],
                    [INVALID, 1, INVALID, t.before[pair]]
                ),
                11 | 12 => assert_eq!([bank, code, id, bits], [0, 2, INVALID, 0]),
                _ => {
                    let endpoints = match pair {
                        1 | 13 | 14 => [2, 7],
                        15 => [12, 17],
                        _ => [7, 12],
                    };
                    assert_eq!([bank, code, id, bits], [1, 0, g.edges[&endpoints], 0]);
                    check_split(&t, pair, endpoints);
                }
            }
            if code != 0 && code != 4 {
                for side in 0..2 {
                    let m = pair * 2 + side;
                    let d = layout.meshes()[m];
                    assert_eq!(d, batch.topology.layout().meshes()[m]);
                    let span = d.ev as usize..(d.ve + d.vertex_capacity) as usize;
                    assert_eq!(t.words[span.clone()], batch.topology.words()[span]);
                    let start = d.vertex_base + d.edge_base + d.face_base;
                    let span = start as usize
                        ..(start + d.vertex_capacity + d.edge_capacity + d.face_capacity) as usize;
                    assert_eq!(t.rows[span.clone()], batch.rows[span]);
                }
            }
        }
        let state = (t.words, t.rows, t.decisions, t.observed);
        assert_eq!(
            first.get_or_insert_with(|| state.clone()),
            &state,
            "{lanes} lanes"
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn reject_fractional_midpoints_and_overflowing_tickets() {
    let (device, queue) = support::device();
    let mut batch = PairBatch::build(&[Case::Clean; 6]);
    let mut jobs = [requests(); 6];
    for request in &mut jobs {
        request[1][2] = 0x7fff_ffff;
    }
    // Equal priority and edge ID, distinct slots. Only slot 1 injects a fault.
    jobs[5][1] = jobs[5][0];
    jobs[5][1][3] = 2;
    jobs[4][0][2] = 0x7fff_ffff;
    for (m, d) in batch.topology.layout().meshes().iter().enumerate() {
        let vb = (d.vertex_base + d.edge_base + d.face_base) as usize;
        for r in &mut batch.rows[vb..vb + d.vertex_count as usize] {
            if r[0] == 7 {
                r[3] = 0xffff_ffff;
            }
            if r[0] == 12 {
                r[3] = match m / 2 {
                    1 => 0xfffd_fffe, // x would be fractional
                    2 => 0xfffe_fffd, // y would be fractional
                    3 => 0xffff_ffff, // collapsed
                    _ => 0xfffd_fffd,
                };
            }
        }
    }
    let t = run(&device, &queue, &batch, &jobs, 3);
    for i in [0, 5] {
        assert_eq!(t.decisions[i], [1, 0, jobs[i][0][0], 0, 1]);
        for side in 0..2 {
            assert_eq!(t.observed[2 * i + side][1], [20, 0, 1, 0xfffe_fffe]);
        }
    }
    for d in &t.decisions[1..5] {
        assert_eq!(*d, [0, 2, INVALID, 0, 0]);
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_consumer_rejects_old_or_unwritten_decisions() {
    let (device, queue) = support::device();
    let batch = PairBatch::build(&[Case::Clean; 4]);
    let specs = storage(&device, "input epoch", &batch.expected);
    let mesh = storage(&device, "original", batch.topology.words());
    let trial = storage(&device, "old trial", batch.topology.words());
    let labels = storage(&device, "current labels", &batch.rows);
    let old = storage(&device, "old labels", &batch.rows);
    let decisions = storage(
        &device,
        "decisions",
        &[
            [0u32; 5],             // cleared record
            [1, 0, 12, 0, 0],      // trial from last round
            [1, 0, 12, 0, 1],      // correct record but trial only at version zero
            [0, 2, INVALID, 0, 0], // valid fallback
        ],
    );
    let seen = storage(&device, "consumer observations", &[[0u32; 4]; 16]);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(support::shader("patch_pair").into()),
    });
    let observe = Pass::new(
        &device,
        &shader,
        "observe",
        None,
        &[
            (0, &trial),
            (1, &old),
            (3, &specs),
            (7, &decisions),
            (8, &mesh),
            (9, &labels),
            (10, &seen),
        ],
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    observe.encode(&mut encoder, 8u32);
    let out = support::finish(&device, &queue, encoder, &[&seen]);
    assert_eq!(&out[..48], &[INVALID; 48]);
    for patch in out[48..].chunks_exact(8) {
        assert_eq!(&patch[..4], &[16, 33, 18, 0]);
    }
}
