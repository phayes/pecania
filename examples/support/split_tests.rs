//! Independent checks for the public split example.

use super::*;
use mopmesh::workgroup::MeshDesc;

const OTHER_ROUND: u32 = 1;
const BAD_SITE: u32 = 2;
const LOCKED: u32 = 3;
const BAD_POINT: u32 = 4;
const CONFLICT: u32 = 5;
const NO_ROOM: u32 = 6;
const SHORT_VERTICES: u32 = 8;
const SHORT_EDGES: u32 = 16;
const SHORT_FACES: u32 = 32;

fn endpoints(batch: &Batch, d: MeshDesc, e: u32) -> [u32; 2] {
    let i = (d.ev + 2 * e) as usize;
    [batch.words()[i], batch.words()[i + 1]]
}
fn corners(batch: &Batch, d: MeshDesc, f: u32) -> [u32; 3] {
    std::array::from_fn(|k| {
        let slot = batch.words()[(d.fe + 3 * f) as usize + k];
        batch.words()[(d.ev + slot) as usize]
    })
}

// Construct a second valid storage orientation without changing the
// triangle lists. Exercise an edge with only its reverse EF slot live.
fn reverse_edge(batch: &Batch, m: usize, e: u32) -> Batch {
    let d = batch.layout().meshes()[m];
    let mut words = batch.words().to_vec();
    for base in [d.ev, d.ef] {
        let i = (base + 2 * e) as usize;
        words.swap(i, i + 1);
    }
    for (base, n) in [(d.fe, 3 * d.face_count), (d.ve, d.vertex_count)] {
        for w in &mut words[base as usize..][..n as usize] {
            if *w >> 1 == e {
                *w ^= 1;
            }
        }
    }
    Batch::from_words(words).unwrap()
}

// Compare each face with the two triangles obtained by replacing one
// endpoint at a time. Compare by cyclic rotation, independently of the
// shader's choice of starting slot, and check values by vertex identity.
fn check_children(scene: &Scene, out: &Output, m: usize, e: u32) {
    assert_eq!(out.status(m, e), DONE);
    let d = scene.batch.layout().meshes()[m];
    let updated = out.batch.layout().meshes()[m];
    let old = &scene.data;
    let new = &out.data;
    let [a, b] = endpoints(&scene.batch, d, e);
    let i = (d.edge_base + e) as usize;
    let parent = old.edges[i];
    let record = new.edges[i];
    let n = record.vertex;
    assert_eq!(record.request, 0);
    assert_eq!(record.dirty, 1);
    assert_eq!(endpoints(&out.batch, updated, e), [a, n]);
    assert_eq!(endpoints(&out.batch, updated, record.other), [n, b]);
    assert_eq!(record.feature, parent.feature);
    assert_eq!(
        new.edges[(d.edge_base + record.other) as usize],
        Edge {
            feature: parent.feature,
            dirty: 1,
            ..Default::default()
        }
    );
    assert_eq!(
        new.vertices[(d.vertex_base + n) as usize],
        Vertex {
            point: parent.point,
            dirty: 1,
            locked: 0
        }
    );
    for k in 0..2 {
        let f = scene.batch.words()[(d.ef + 2 * e) as usize + k];
        if f == INVALID {
            assert_eq!((record.children[k], record.spokes[k]), (INVALID, INVALID));
            continue;
        }
        let tri = corners(&scene.batch, d, f);
        let opposite = *tri.iter().find(|&&v| v != a && v != b).unwrap();
        assert_eq!(
            endpoints(&out.batch, updated, record.spokes[k]),
            [n, opposite]
        );
        assert_eq!(
            new.edges[(d.edge_base + record.spokes[k]) as usize],
            Edge {
                dirty: 1,
                ..Default::default()
            }
        );
        for v in tri {
            assert_eq!(new.vertices[(d.vertex_base + v) as usize].dirty, 1);
        }
        let attrs = old.faces[(d.face_base + f) as usize];
        for (face, replaced) in [(f, b), (record.children[k], a)] {
            let actual = corners(&out.batch, updated, face);
            let mut expected = tri.map(|v| if v == replaced { n } else { v });
            let start = expected.iter().position(|&v| v == actual[0]).unwrap();
            expected.rotate_left(start);
            assert_eq!(actual, expected);
            let values = actual.map(|v| {
                if v == n {
                    parent.samples[k]
                } else {
                    attrs.corners[tri.iter().position(|&u| u == v).unwrap()]
                }
            });
            assert_eq!(
                new.faces[(d.face_base + face) as usize],
                Face {
                    dirty: 1,
                    material: attrs.material,
                    corners: values,
                    ..Default::default()
                }
            );
        }
        for w in &scene.batch.words()[(d.fe + 3 * f) as usize..][..3] {
            let index = (d.edge_base + (w >> 1)) as usize;
            assert_eq!(new.edges[index].dirty, 1);
            assert_eq!(new.edges[index].feature, old.edges[index].feature);
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn both_boundary_directions_and_all_inner_face_rotations() {
    let app = App::new();
    let mut inputs = Vec::new();
    for i in 0..3 {
        for j in 0..3 {
            let mut src = square(false);
            src.triangles[0].rotate_left(i);
            src.triangles[1].rotate_left(j);
            inputs.push(src);
        }
    }
    inputs.extend([square(true), square(true)]);
    let mut scene = Scene::new(&inputs);
    scene.batch = reverse_edge(&scene.batch, 10, 0);
    let mut requested = Vec::new();
    for m in 0..inputs.len() {
        let d = scene.batch.layout().meshes()[m];
        let e = if m < 9 {
            (0..d.edge_count)
                .find(|&id| endpoints(&scene.batch, d, id) == [2, 0])
                .unwrap()
        } else {
            0
        };
        for edge in 0..d.edge_count {
            scene.data.edges[(d.edge_base + edge) as usize].feature = 50 + edge;
        }
        scene.request(m, e, if m < 9 { [3, 3] } else { [3, 0] }, 23);
        requested.push(e);
    }
    let out = app.run(&scene, WorkgroupConfig::linear(3));
    for (m, &e) in requested.iter().enumerate() {
        check_children(&scene, &out, m, e);
        let d = out.batch.layout().meshes()[m];
        assert_eq!(d.revision, 1);
        let expected = if m < 9 { (5, 8, 4) } else { (5, 7, 3) };
        assert_eq!((d.vertex_count, d.edge_count, d.face_count), expected);
        // The new vertex's only outgoing boundary edge changes with
        // the stored orientation of the original edge.
        let record = out.data.edges[(d.edge_base + e) as usize];
        let seed = out.batch.words()[(d.ve + record.vertex) as usize];
        if m == 9 {
            assert_eq!(seed, record.other << 1);
        }
        if m == 10 {
            assert_eq!(seed, (e << 1) | 1);
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn closed_tetrahedron_repairs_the_old_seed_and_pillow_is_refused() {
    let app = App::new();
    let closed = Input {
        points: vec![[0, 0], [6, 0], [0, 6], [2, 2]],
        triangles: vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]],
        boundary: false,
        room: 1,
    };
    let pillow = Input {
        points: vec![[0, 0], [6, 0], [0, 6]],
        triangles: vec![[0, 1, 2], [1, 0, 2]],
        boundary: false,
        room: 1,
    };
    let mut scene = Scene::new(&[closed, pillow]);
    scene.request(0, 0, [0, 3], 0);
    scene.request(1, 0, [3, 0], 0);
    let d = scene.batch.layout().meshes()[0];
    assert_eq!(scene.batch.words()[(d.ve + 2) as usize], 1);
    let out = app.run(&scene, WorkgroupConfig::linear(64));
    check_children(&scene, &out, 0, 0);
    assert_eq!(
        out.batch.words()[(d.ve + 2) as usize],
        (d.edge_count << 1) | 1
    );
    assert_eq!(out.status(1, 0), BAD_SITE);
    let second = out.batch.layout().meshes()[1];
    assert_eq!(second.revision, 0);
    assert_eq!(
        &scene.batch.words()[second.ev as usize..],
        &out.batch.words()[second.ev as usize..]
    );
}

#[test]
#[ignore = "requires a GPU adapter"]
fn bad_points_locks_wrong_round_and_lack_of_room_leave_every_row_untouched() {
    let app = App::new();
    let mut inputs = vec![square(false); 14];
    inputs[10].boundary = true;
    inputs[11].room = 0;
    inputs[12].boundary = true;
    inputs[13].boundary = true;
    inputs[13].room = 0;
    let mut scene = Scene::new(&inputs);
    for m in 0..inputs.len() {
        let d = scene.batch.layout().meshes()[m];
        let e = if m >= 12 { 0 } else { 2 };
        let p = match m {
            0 => [0, 0],
            1 => [7, 7],
            2 => [2, 3],
            12 => [2, 1],
            13 => [3, 0],
            _ => [3, 3],
        };
        scene.request(m, e, p, 7);
        match m {
            3 => scene.data.edges[(d.edge_base + e) as usize].request = 1,
            4..=7 => scene.data.vertices[d.vertex_base as usize + m - 4].locked = 1,
            8..=9 => scene.data.faces[d.face_base as usize + m - 8].locked = 1,
            _ => {}
        }
    }
    let out = app.run(&scene, WorkgroupConfig::linear(64));
    for m in 0..inputs.len() {
        let e = if m >= 12 { 0 } else { 2 };
        let status = match m {
            0..=2 | 12 => BAD_POINT,
            3..=9 => LOCKED,
            10 => OTHER_ROUND,
            _ => NO_ROOM,
        };
        assert_eq!(out.status(m, e), status, "mesh {m}");
        let mask = if status == NO_ROOM { 1 | 2 | 4 } else { 0 };
        assert_eq!(out.data.rounds[m].limited_by, mask);
    }
    assert_eq!(out.batch, scene.batch);
    assert_eq!(out.data.vertices, scene.data.vertices);
    assert_eq!(out.data.edges, scene.data.edges);
    assert_eq!(out.data.faces, scene.data.faces);
}

fn two_squares(boundary: bool) -> Input {
    let mut both = square(boundary);
    let other = square(boundary);
    both.points
        .extend(other.points.iter().map(|[x, y]| [x + 10, *y]));
    both.triangles
        .extend(other.triangles.iter().map(|t| t.map(|v| v + 4)));
    both.room = 2;
    both
}

#[test]
#[ignore = "requires a GPU adapter"]
fn short_binding_admits_complete_edits_and_refuses_missing_live_rows() {
    let app = App::new();
    for boundary in [false, true] {
        let mut scene = Scene::new(&[square(!boundary), two_squares(boundary)]);
        let last = scene.batch.layout().meshes()[1];
        let end = if boundary { 1 } else { 2 };
        let y = if boundary { 0 } else { 3 };
        let first = scene.batch.mesh(1).unwrap().edge_between(0, end).unwrap();
        let second = scene
            .batch
            .mesh(1)
            .unwrap()
            .edge_between(4, 4 + end)
            .unwrap();
        scene.request(1, first, [3, y], 7);
        scene.request(1, second, [13, y], 8);
        let config = WorkgroupConfig::linear(64);
        let full = app.run(&scene, config);
        assert_eq!(full.data.rounds[1].limited_by, 0);
        check_children(&scene, &full, 1, first);
        check_children(&scene, &full, 1, second);

        for mask in [
            SHORT_VERTICES,
            SHORT_EDGES,
            SHORT_FACES,
            SHORT_VERTICES | SHORT_FACES,
        ] {
            let mut limited = scene.clone();
            if mask & SHORT_VERTICES != 0 {
                limited.data.vertices.pop();
            }
            if mask & SHORT_EDGES != 0 {
                limited.data.edges.pop();
            }
            if mask & SHORT_FACES != 0 {
                limited.data.faces.pop();
            }
            let out = app.run(&limited, config);
            let r = out.data.rounds[1];
            assert_eq!(
                (r.ok, r.eligible, r.admitted, r.limited_by, r.refusal),
                (1, 2, 1, mask, 0)
            );
            assert_eq!(out.data.rounds[0].limited_by, 0);
            assert_eq!(r.short_live, 0);
            assert_eq!(out.status(1, second), NO_ROOM);
            assert_eq!(out.batch.layout().meshes()[1].revision, 1);
            check_children(&limited, &out, 1, first);

            // A rejected request is still pending. Nothing else at the
            // second site changes, even if some resources have room.
            let pending = limited.batch.layout().edge_row(1, second).unwrap();
            assert_eq!(out.data.edges[pending], limited.data.edges[pending]);
            for f in 2..4 {
                let row = limited.batch.layout().face_row(1, f).unwrap();
                assert_eq!(out.data.faces[row], limited.data.faces[row]);
            }

            // Now the binding omits a live row. Even the first operation
            // must refuse before reading attributes or writing decisions.
            if mask & SHORT_VERTICES != 0 {
                limited
                    .data
                    .vertices
                    .truncate((last.vertex_base + last.vertex_count - 1) as usize);
            }
            if mask & SHORT_EDGES != 0 {
                limited
                    .data
                    .edges
                    .truncate((last.edge_base + last.edge_count - 1) as usize);
            }
            if mask & SHORT_FACES != 0 {
                limited
                    .data
                    .faces
                    .truncate((last.face_base + last.face_count - 1) as usize);
            }
            limited.data.rounds[1] = r;
            let bad = app.run(&limited, config);
            let refusal = bad.data.rounds[1];
            assert_eq!(
                (
                    refusal.ok,
                    refusal.eligible,
                    refusal.admitted,
                    refusal.limited_by,
                    refusal.short_live,
                    refusal.refusal
                ),
                (0, 0, 0, 0, mask, 3)
            );
            assert_eq!(bad.data.rounds[0].ok, 1);
            assert_eq!(bad.batch, limited.batch);
            assert_eq!(bad.data.vertices, limited.data.vertices);
            assert_eq!(bad.data.edges, limited.data.edges);
            assert_eq!(bad.data.faces, limited.data.faces);
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn neighbors_distinguish_room_from_missing_live_rows_in_one_binding() {
    let app = App::new();
    let mut scene = Scene::new(&[square(false), square(false), square(false)]);
    for m in 0..3 {
        scene.request(m, 2, [3, 3], 7);
    }
    let middle = scene.batch.layout().meshes()[1];
    scene
        .data
        .faces
        .truncate((middle.face_base + middle.face_count + 1) as usize);
    let out = app.run(&scene, WorkgroupConfig::linear(3));
    check_children(&scene, &out, 0, 2);
    assert_eq!(out.status(1, 2), NO_ROOM);
    let r = out.data.rounds[1];
    assert_eq!((r.ok, r.limited_by, r.short_live), (1, SHORT_FACES, 0));
    let r = out.data.rounds[2];
    assert_eq!((r.ok, r.limited_by, r.short_live), (0, 0, SHORT_FACES));
    for m in [1, 2] {
        assert_eq!(
            out.batch.layout().meshes()[m],
            scene.batch.layout().meshes()[m]
        );
    }
    let start = middle.face_base as usize;
    assert_eq!(&out.data.faces[start..], &scene.data.faces[start..]);
}

fn grid(boundary: bool, room: u32) -> Input {
    let width = 24u32;
    let points = (0..width * width)
        .map(|i| [6 * (i % width) as i32, 6 * (i / width) as i32])
        .collect();
    let mut triangles = vec![];
    for y in 0..width - 1 {
        for x in 0..width - 1 {
            let a = y * width + x;
            triangles.extend([[a, a + 1, a + width + 1], [a, a + width + 1, a + width]]);
        }
    }
    Input {
        points,
        triangles,
        boundary,
        room,
    }
}

// CPU arbitration from triangle lists. For each vertex find the first
// incident request whose footprint includes it. Independently trim the
// winning IDs to a stable prefix.
#[test]
#[ignore = "requires a GPU adapter"]
fn conflicting_and_capacity_limited_splits_are_stable_across_tiles() {
    let app = App::new();
    let inputs = [grid(false, 29), grid(true, 4), grid(false, 90)];
    let mut scene = Scene::new(&inputs);
    let mut expected = Vec::new();
    for (m, src) in inputs.iter().enumerate() {
        let d = scene.batch.layout().meshes()[m];
        assert!(d.edge_count > 256);
        let mut first = vec![INVALID; src.points.len()];
        let mut candidates = vec![];
        for e in (0..d.edge_count).rev() {
            let [a, b] = endpoints(&scene.batch, d, e);
            let [x1, y1] = src.points[a as usize];
            let [x2, y2] = src.points[b as usize];
            let x = x1.min(x2) / 6;
            let y = y1.min(y2) / 6;
            let wanted = if src.boundary {
                y1 == 0 && y2 == 0
            } else {
                x1 != x2 && y1 != y2 && y % 3 == 0
            };
            if !wanted || x % 3 == 2 {
                continue;
            }
            scene.request(m, e, [(x1 + x2) / 2, (y1 + y2) / 2], e + 1);
            let mut vertices = std::collections::BTreeSet::new();
            for &tri in &src.triangles {
                if tri.contains(&a) && tri.contains(&b) {
                    vertices.extend(tri);
                }
            }
            assert_eq!(vertices.len(), if src.boundary { 3 } else { 4 });
            for &v in &vertices {
                first[v as usize] = first[v as usize].min(e);
            }
            candidates.push((e, vertices));
        }
        let mut winners = 0;
        let mut conflict = 0;
        for (e, vertices) in candidates.into_iter().rev() {
            let won = vertices.iter().all(|&v| first[v as usize] == e);
            let decision = if !won {
                conflict += 1;
                CONFLICT
            } else if winners >= src.room {
                NO_ROOM
            } else {
                DONE
            };
            expected.push((m, e, decision, winners));
            winners += u32::from(won);
        }
        assert!(conflict > 0);
        assert!(winners > 0);
        if m < 2 {
            assert!(winners > src.room);
        }
    }
    let mut reference = None;
    for lanes in [1, 3, 64, 128, 256] {
        let out = app.run(&scene, WorkgroupConfig::linear(lanes));
        for &(m, e, decision, rank) in &expected {
            assert_eq!(
                out.status(m, e),
                decision,
                "{lanes} lanes, mesh {m} edge {e}"
            );
            let d = scene.batch.layout().meshes()[m];
            let record = out.data.edges[(d.edge_base + e) as usize];
            if decision == DONE {
                assert_eq!(record.vertex, d.vertex_count + rank);
                check_children(&scene, &out, m, e);
            } else {
                assert_eq!(record.request, 2);
                assert_eq!(record.vertex, 0);
            }
        }
        if let Some(other) = &reference {
            assert_eq!(&out, other);
        }
        reference = Some(out);
    }
    let failed = app.run(&scene, WorkgroupConfig::linear(64).with_scratch_words(1));
    assert!(failed.data.rounds.iter().all(|r| r.ok == 0
        && r.missing > 0
        && r.admitted == 0
        && r.limited_by == 0
        && r.refusal == 4));
    assert_eq!(failed.batch, scene.batch);
    assert_eq!(failed.data.vertices, scene.data.vertices);
    assert_eq!(failed.data.edges, scene.data.edges);
    assert_eq!(failed.data.faces, scene.data.faces);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn retry_after_conflict_uses_the_new_seed_and_neighbors() {
    let app = App::new();
    let mut src = square(true);
    src.room = 2;
    let mut scene = Scene::new(&[src]);
    scene.request(0, 1, [6, 3], 31);
    scene.request(0, 0, [3, 0], 32);
    let config = WorkgroupConfig::linear(3);
    let first = app.run(&scene, config);
    check_children(&scene, &first, 0, 0);
    assert_eq!(first.status(0, 1), CONFLICT);
    let retry = Scene {
        batch: first.batch,
        data: first.data,
    };
    let second = app.run(&retry, config);
    check_children(&retry, &second, 0, 1);
    assert_eq!(second.batch.layout().meshes()[0].revision, 2);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn ranked_splits_claim_and_allocate_in_the_same_order() {
    let app = App::new();
    let reordered = |mut a: Input| {
        let n = a.points.len() as u32;
        a.points.reverse();
        a.triangles.reverse();
        for t in &mut a.triangles {
            let [x, y, z] = *t;
            *t = [n - 1 - y, n - 1 - z, n - 1 - x];
        }
        a
    };
    let inputs = [
        grid(false, 7),
        reordered(grid(false, 7)),
        grid(true, 3),
        reordered(grid(true, 3)),
        grid(false, 9),
    ];
    let mut scene = Scene::new(&inputs);
    let mut expected = vec![];
    for (m, src) in inputs.iter().enumerate() {
        scene.data.rounds[m].ranked = 1;
        let d = scene.batch.layout().meshes()[m];
        let mut requests = vec![];
        for j in 0..d.edge_count {
            let e = if m % 2 == 0 { j } else { d.edge_count - 1 - j };
            let [a, b] = endpoints(&scene.batch, d, e);
            let [x, y] = src.points[a as usize];
            let [u, v] = src.points[b as usize];
            if !(if src.boundary {
                y == 0 && v == 0
            } else {
                x != u && y != v
            }) {
                continue;
            }
            // Separate two-cell blocks. Even a monotone run of equal
            // bids has multiple independent winners, exhausting capacity.
            if (x.min(u) / 6) % 3 == 2 || (y.min(v) / 6) % 3 == 2 {
                continue;
            }
            let point = [(x + u) / 2, (y + v) / 2];
            let id = point[0] as u32 + 1000 * point[1] as u32;
            let key = if m == 4 { [u32::MAX; 2] } else { [id % 5, id] };
            scene.request(m, e, point, id + 1);
            scene.data.edges[(d.edge_base + e) as usize].key = key;
            let vertices: std::collections::BTreeSet<_> = src
                .triangles
                .iter()
                .filter(|t| t.contains(&a) && t.contains(&b))
                .flatten()
                .copied()
                .collect();
            requests.push((key, e, vertices));
        }
        requests.sort_by_key(|(key, e, _)| std::cmp::Reverse((*key, *e)));
        let mut claimed = std::collections::BTreeSet::new();
        let mut wins = 0;
        for (_, e, vertices) in requests {
            // All requests bid in this round, even if already losing at
            // another vertex. Capacity counts only conflict-free winners.
            let won = vertices.is_disjoint(&claimed);
            claimed.extend(vertices);
            let status = if !won {
                CONFLICT
            } else if wins >= src.room {
                NO_ROOM
            } else {
                DONE
            };
            expected.push((m, e, status, wins));
            wins += u32::from(won);
        }
        assert!(wins > src.room, "mesh {m} had {wins} wins");
    }
    let mut reference = None;
    for lanes in [1, 3, 64, 128, 256] {
        let out = app.run(&scene, WorkgroupConfig::linear(lanes));
        for &(m, e, status, rank) in &expected {
            assert_eq!(out.status(m, e), status);
            if status == DONE {
                let d = scene.batch.layout().meshes()[m];
                assert_eq!(
                    out.data.edges[(d.edge_base + e) as usize].vertex,
                    d.vertex_count + rank
                );
                check_children(&scene, &out, m, e);
            }
        }
        let new_points = |m: usize| {
            let d = scene.batch.layout().meshes()[m];
            &out.data.vertices[(d.vertex_base + d.vertex_count) as usize..]
                [..inputs[m].room as usize]
        };
        assert_eq!(new_points(0), new_points(1));
        assert_eq!(new_points(2), new_points(3));
        if let Some(old) = &reference {
            assert_eq!(old, &out);
        }
        reference = Some(out);
    }
}
