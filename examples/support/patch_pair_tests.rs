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

fn check_splits(trial: &Trial, pair: usize, splits: &[[u32; 2]]) {
    let grid = Grid::new();
    let [v0, e0, f0, _] = grid.spec();
    let steps = splits.len() as u32;
    let mut vertices = BTreeMap::new();
    let mut edges = BTreeMap::new();
    let mut faces = BTreeMap::new();
    for v in 0..v0 {
        vertices.insert(
            v,
            (u32::from(v % 5 > 2), 2 * (v % 5) + ((2 * (v / 5)) << 16)),
        );
    }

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
        edges.insert(id, (owner, tag, [u, v]));
    }
    for (id, &t) in grid.faces.iter().enumerate() {
        let owner = u32::from(t.iter().any(|v| v % 5 > 2));
        faces.insert(id as u32, (owner, 7 + owner, cycle(t)));
    }
    for (i, &[a, b]) in splits.iter().enumerate() {
        let new_v = v0 + i as u32;
        let new_e = e0 + 3 * i as u32;
        let new_f = f0 + 2 * i as u32;
        vertices.insert(new_v, (0, 4 + ((a / 5 + b / 5) << 16)));
        let e = grid.edges[&edge(a, b)];
        let (owner, feature, ends) = edges[&e];
        assert_eq!(ends, [a, b]);
        edges.insert(e, (owner, feature, edge(a, new_v)));
        edges.insert(new_e, (owner, feature, edge(new_v, b)));
        for (id, (owner, material, t)) in faces.clone() {
            if !t.contains(&a) || !t.contains(&b) {
                continue;
            }
            let ia = t.iter().position(|&v| v == a).unwrap();
            let side = u32::from(t[(ia + 1) % 3] != b);
            let opposite = *t.iter().find(|&&v| v != a && v != b).unwrap();
            let replace = |old| cycle(t.map(|v| if v == old { new_v } else { v }));
            edges.insert(new_e + 1 + side, (owner, 0, edge(new_v, opposite)));
            faces.insert(id, (owner, material, replace(b)));
            faces.insert(new_f + side, (owner, material, replace(a)));
        }
    }
    assert_eq!(
        (vertices.len(), edges.len(), faces.len()),
        (
            20 + splits.len(),
            43 + 3 * splits.len(),
            24 + 2 * splits.len()
        )
    );
    let layout = BatchLayout::from_words(&trial.words).unwrap();
    let mut owned = BTreeMap::new();
    let mut owner_keys = BTreeSet::new();
    for side in 0..2 {
        let d = layout.meshes()[2 * pair + side];
        assert_eq!(d.revision, steps);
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
                assert_eq!(revision, steps);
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
    let rebuilt = Batch::build(&[MeshInput::new(v0 + steps, &triangles)]).unwrap();
    let sizes = rebuilt.layout().sizes();
    let result = ValidationRules::simplicial()
        .validate_packed(rebuilt.words(), sizes.claim_words, sizes.edit_words, &[])
        .unwrap();
    assert_eq!(result[0].edge_count, e0 + 3 * steps);
}

#[test]
#[ignore = "needs a GPU"]
fn split_shared_edges_under_contention_or_keep_both_originals() {
    let (device, queue) = support::device();
    let g = Grid::new();
    let mut cases = [Case::Clean; 18];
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
    let mut jobs = [requests(); 18];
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
    jobs[17][0][3] = 4; // right updated alone
    let mut first = None;
    for lanes in [1, 3, 64, 128, 256] {
        let t = run(&device, &queue, &batch, &jobs, lanes);
        let layout = BatchLayout::from_words(&t.words).unwrap();
        for (pair, &[bank, code, id, bits, _]) in t.decisions.iter().enumerate() {
            let revision = |side: usize| layout.meshes()[2 * pair + side].revision;
            match pair {
                3..=5 => assert_eq!(
                    [bank, code, id, bits],
                    [0, 3, INVALID, 192 | [8, 2, 32][pair - 3]]
                ),
                17 => {
                    assert_eq!([bank, code, id], [0, 4, jobs[pair][0][0]]);
                    assert_ne!(bits & 2, 0);
                    assert_eq!((revision(0), revision(1)), (0, 1));
                }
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
                    check_splits(&t, pair, &[endpoints]);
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
    let mut batch = PairBatch::build(&[Case::Clean; 5]);
    // No snapshot. A stale published decision at revision zero must
    // never turn this reserved epoch into a new surface by wrapping.
    batch.expected[4][3] = INVALID;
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
            [1, 0, 12, 0, 0],      // INVALID + 1 wraps to this old revision
        ],
    );
    let seen = storage(&device, "consumer observations", &[[0u32; 4]; 20]);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(support::shader("patch_pair").into()),
    });
    let observe = Kernel::new(&device, &shader, "observe", None).bind(&[
        (0, &trial),
        (1, &old),
        (3, &specs),
        (7, &decisions),
        (8, &mesh),
        (9, &labels),
        (10, &seen),
    ]);
    let next = storage(&device, "next specs", &[[0u32; 4]; 5]);
    let pending = storage(&device, "next jobs", &[[0u32; 4]; 10]);
    let jobs = storage(&device, "jobs", &[requests(); 5]);
    let schedule = Kernel::new(&device, &shader, "schedule", None).bind(&[
        (0, &trial),
        (3, &specs),
        (5, &jobs),
        (7, &decisions),
        (8, &mesh),
        (13, &next),
        (14, &pending),
        (15, &jobs),
    ]);
    let mut encoder = device.create_command_encoder(&Default::default());
    observe.encode(&mut encoder, 10u32);
    schedule.encode(&mut encoder, 5u32);
    let out = support::finish(&device, &queue, encoder, &[&seen, &next, &pending]);
    let mut tail = out.as_slice();
    let receipts = support::take::<[u32; 16]>(&mut tail, 5);
    let specs = support::take::<[u32; 4]>(&mut tail, 5);
    let jobs = support::take::<[u32; 8]>(&mut tail, 5);
    for pair in [0, 1, 2, 4] {
        assert_eq!(
            (receipts[pair], specs[pair], jobs[pair]),
            ([INVALID; 16], [0, 0, 0, INVALID], [INVALID; 8]),
            "pair {pair}"
        );
    }
    assert_eq!(specs[3], batch.expected[3]);
    for patch in receipts[3].chunks_exact(8) {
        assert_eq!(&patch[..4], &[16, 33, 18, 0]);
    }
}

// Compare every live word of both relocated sources, despite different
// descriptor offsets, row capacities and label offsets after growth.
fn check_repacked(first: &Trial, next: &Trial) {
    let layout = BatchLayout::from_words(&first.words).unwrap();
    for (m, b) in next.source.layout().meshes().iter().enumerate() {
        // No spare rows were promoted to live data. The freshly
        // allocated relation tails stay zero and label tails stay INVALID.
        for (base, n, cap, width) in [
            (b.ev, b.edge_count, b.edge_capacity, 2),
            (b.ef, b.edge_count, b.edge_capacity, 2),
            (b.fe, b.face_count, b.face_capacity, 3),
            (b.ve, b.vertex_count, b.vertex_capacity, 1),
        ] {
            assert!(
                next.source.words()[(base + n * width) as usize..(base + cap * width) as usize]
                    .iter()
                    .all(|&word| word == 0)
            );
        }
        let mut at = b.vertex_base + b.edge_base + b.face_base;
        for (n, cap) in [
            (b.vertex_count, b.vertex_capacity),
            (b.edge_count, b.edge_capacity),
            (b.face_count, b.face_capacity),
        ] {
            assert!(
                next.source_rows[(at + n) as usize..(at + cap) as usize]
                    .iter()
                    .all(|&r| r == [INVALID; 4])
            );
            at += cap;
        }
        let (a, words, rows) = match first.decisions[m / 2][0] {
            0 => (
                &first.source.layout().meshes()[m],
                first.source.words(),
                &first.source_rows,
            ),
            1 => (&layout.meshes()[m], first.words.as_slice(), &first.rows),
            INVALID => {
                assert_eq!([b.vertex_count, b.edge_count, b.face_count], [0; 3]);
                assert_eq!(next.decisions[m / 2][0], INVALID);
                continue;
            }
            _ => unreachable!(),
        };
        assert_eq!(
            [a.vertex_count, a.edge_count, a.face_count, a.revision],
            [b.vertex_count, b.edge_count, b.face_count, b.revision]
        );
        for (x, y, n) in [
            (a.ev, b.ev, 2 * a.edge_count),
            (a.ef, b.ef, 2 * a.edge_count),
            (a.fe, b.fe, 3 * a.face_count),
            (a.ve, b.ve, a.vertex_count),
        ] {
            assert_eq!(
                words[x as usize..(x + n) as usize],
                next.source.words()[y as usize..(y + n) as usize]
            );
        }
        let bases = |d: &mopmesh::workgroup::MeshDesc| {
            let v = d.vertex_base + d.edge_base + d.face_base;
            [
                v,
                v + d.vertex_capacity,
                v + d.vertex_capacity + d.edge_capacity,
            ]
        };
        for ((x, y), n) in
            bases(a)
                .into_iter()
                .zip(bases(b))
                .zip([a.vertex_count, a.edge_count, a.face_count])
        {
            assert_eq!(
                rows[x as usize..(x + n) as usize],
                next.source_rows[y as usize..(y + n) as usize]
            );
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn retry_only_capacity_failures_and_relocate_the_selected_pair() {
    let (device, queue) = support::device();
    const N: usize = 11;
    let mut cases = [Case::Clean; N];
    cases[7] = Case::Stale;
    let batch = PairBatch::with_spare(&cases, |m| match (m / 2, m % 2) {
        (0 | 3 | 8 | 9, 1) | (4, 0) => Counts::default(),
        _ => SPARE,
    });
    let mut capacities = [Counts {
        vertices: 18,
        edges: 39,
        faces: 22,
    }; N * 2];
    capacities[1] = Counts {
        vertices: 17,
        edges: 36,
        faces: 20,
    }; // exactly enough
    capacities[6] = Counts {
        vertices: 17,
        edges: 36,
        faces: 20,
    };
    capacities[7] = Counts {
        vertices: 17,
        edges: 35,
        faces: 20,
    }; // still one short
    let mut jobs = [requests(); N];
    jobs[4][0][1] = 1; // stale across retry, second slot remains eligible
    jobs[5][0][3] = 1; // rollback must have no successors
    jobs[6] = [[INVALID; 4]; 2];
    jobs[8][0][3] = 2; // reaches injected failure only after growth
    jobs[9][0][1] = 1;
    jobs[9][1][1] = 1;
    let first_edge = jobs[0][0][0];
    let other_edge = jobs[0][1][0];
    let mut followups = [[[INVALID; 4]; 2]; N];
    followups[0][0] = [other_edge, 0, 100, 0]; // cannot replace a capacity retry
    followups[1][0] = [other_edge, 1, 1, 0]; // only intentional second edit
    followups[2][0] = [other_edge, 0, 1, 0]; // old timestamp
    followups[5] = requests(); // cannot retry failed postcondition
    followups[6] = requests(); // no bid
    followups[10][0] = [first_edge, 1, 1, 0]; // already split, now a half-cell
    for lanes in [1, 3, 64, 128, 256] {
        let (first, next) = gpu::rounds(
            &device,
            &queue,
            &batch,
            &jobs,
            lanes,
            Some((&capacities, &followups)),
        );
        let next = next.unwrap();
        check_repacked(&first, &next);
        assert_eq!(
            first.decisions.iter().map(|d| d[1]).collect::<Vec<_>>(),
            [3, 0, 0, 3, 3, 4, 2, 1, 3, 2, 0]
        );
        assert_eq!(first.decisions[4][3], 128 | 7); // only slot one, left V/E/F
        assert_eq!(first.decisions[9][3], 0); // no actionable requests
        assert_eq!(next.decisions[3][3], 192 | 16); // both slots, right E
        assert_eq!(
            next.decisions.iter().map(|d| d[1]).collect::<Vec<_>>(),
            [0, 0, 2, 3, 0, 2, 2, 5, 4, 2, 2]
        );
        assert_eq!(next.decisions[0], [1, 0, first_edge, 0, 1]);
        assert_eq!(next.decisions[1], [1, 0, other_edge, 0, 2]);
        assert_eq!(next.decisions[4], [1, 0, other_edge, 0, 1]);
        assert_eq!(next.decisions[8][0], 0);
        assert_eq!(next.decisions[8][4], 0);
        for pair in [0, 2, 10] {
            check_splits(&next, pair, &[[7, 12]]);
        }
        check_splits(&next, 1, &[[7, 12], [2, 7]]);
        check_splits(&next, 4, &[[2, 7]]);
        for pair in [3, 5, 6, 9] {
            check_splits(&next, pair, &[]);
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn stop_before_the_reserved_revision() {
    use mopmesh::workgroup::{DESC_WORDS, HEADER_WORDS};
    let (device, queue) = support::device();
    let mut batch = PairBatch::build(&[Case::Clean; 2]);
    let mut words = batch.topology.words().to_vec();
    let mut jobs = [requests(); 2];
    for (i, requests) in jobs.iter_mut().enumerate() {
        let revision = INVALID - 2 + i as u32;
        for side in 0..2 {
            words[HEADER_WORDS + (2 * i + side) * DESC_WORDS + 12] = revision;
            let d = batch.topology.layout().meshes()[2 * i + side];
            let base = (d.vertex_base + d.edge_base + d.face_base) as usize;
            let n = (d.vertex_capacity + d.edge_capacity + d.face_capacity) as usize;
            for r in &mut batch.rows[base..base + n] {
                if r[0] != INVALID {
                    r[2] = revision;
                }
            }
        }
        for r in requests {
            r[1] = revision;
        }
        batch.expected[i][3] = revision;
    }
    batch.topology = Batch::from_words(words).unwrap();
    let capacities = [Counts {
        vertices: 18,
        edges: 39,
        faces: 22,
    }; 4];
    let (first, next) = gpu::rounds(
        &device,
        &queue,
        &batch,
        &jobs,
        64,
        Some((&capacities, &[jobs[1]; 2])),
    );
    let second = next.unwrap();
    check_repacked(&first, &second);
    assert_eq!(first.decisions[0], [1, 0, jobs[0][0][0], 0, INVALID - 1]);
    let refused = [0, 2, INVALID, 0, INVALID - 1];
    assert_eq!(first.decisions[1], refused);
    assert_eq!(second.decisions, [refused; 2]);
}
