//! Check insertion with an independent CPU triangle model.

use super::*;
use mopmesh::workgroup::MeshDesc;
const NONE: u32 = 0;
const LOCKED: u32 = 1;
const BAD_POINT: u32 = 2;
const NO_ROOM: u32 = 3;
const INSERTED: u32 = 4;

// Independent signed-area predicate. Work in i128 even with a span above
// the application's grid limit to avoid depending on machine overflow.
fn inside(points: [[i32; 2]; 3], p: [i32; 2]) -> bool {
    for axis in 0..2 {
        let vals = points.map(|v| i64::from(v[axis]));
        let x = i64::from(p[axis]);
        let span = x.max(*vals.iter().max().unwrap()) - x.min(*vals.iter().min().unwrap());
        if span > i64::from(i32::MAX) {
            return false;
        }
    }
    let area = |a: [i32; 2], b: [i32; 2], c: [i32; 2]| {
        let diff = |x: i32, y: i32| i128::from(x) - i128::from(y);
        (diff(b[0], a[0]) * diff(c[1], a[1]) - diff(b[1], a[1]) * diff(c[0], a[0])).abs()
    };
    let [a, b, c] = points;
    let areas = [area(a, b, p), area(b, c, p), area(c, a, p)];
    !areas.contains(&0) && areas.iter().sum::<i128>() == area(a, b, c)
}

fn side(words: &[u32], d: MeshDesc, a: u32, b: u32) -> u32 {
    (0..d.edge_count)
        .find(|&e| {
            let at = (d.ev + 2 * e) as usize;
            let ends = &words[at..at + 2];
            ends == [a, b] || ends == [b, a]
        })
        .unwrap()
}

fn check_triangles(words: &[u32], d: MeshDesc, expected: &[[u32; 3]]) {
    assert_eq!(d.face_count as usize, expected.len());
    for (f, tri) in expected.iter().enumerate() {
        let actual = std::array::from_fn::<_, 3, _>(|k| {
            let oriented = words[d.fe as usize + 3 * f + k];
            words[(d.ev + oriented) as usize]
        });
        assert_eq!(actual, *tri, "face {f}");
    }
}

// Rebuild the expected triangles from the input lists. Do not construct
// oriented edges, EF slots or vertex seeds with the insertion algorithm.
fn verify(inputs: &[Input], scene: &Scene, out: &Output) {
    assert_eq!(out.reports.len(), inputs.len());
    assert!(
        out.reports.iter().all(ValidationReport::valid),
        "{:?}",
        out.reports
    );
    let updated = Batch::from_words(out.topology.clone()).unwrap();
    let mut data = scene.data.clone();
    let original = scene.batch.words();
    let gpu = updated.words();
    for (m, src) in inputs.iter().enumerate() {
        let d = scene.batch.layout().meshes()[m];
        let mut after = d;
        let mut triangles = src.triangles.clone();
        let control = &mut data.controls[m];
        let [vertices, edges, faces, records] = control.room;
        let room = [
            src.spare.vertices,
            src.spare.edges / 3,
            src.spare.faces / 2,
            vertices,
            edges / 3,
            faces / 2,
            records,
            data.records.len().saturating_sub(d.face_base as usize) as u32,
        ]
        .into_iter()
        .min()
        .unwrap();
        let mut ranks = vec![INVALID; triangles.len()];
        let mut statuses = vec![NONE; triangles.len()];
        let mut requests = src.requests.clone();
        let mut slots: Vec<_> = (0..d.face_count).collect();
        if control.ranked != 0 {
            slots.sort_by_key(|&f| {
                let key = data.faces[(d.face_base + f) as usize].key;
                std::cmp::Reverse((key, f))
            });
        }
        let mut inverse = vec![0; slots.len()];
        for (slot, f) in slots.into_iter().enumerate() {
            inverse[f as usize] = slot;
        }
        requests.sort_by_key(|r| inverse[r.0 as usize]);
        for (f, point, value) in requests {
            let tri = src.triangles[f as usize];
            let parent = data.faces[(d.face_base + f) as usize];
            let status = &mut statuses[f as usize];
            if parent.locked != 0
                || tri
                    .iter()
                    .any(|&v| data.vertices[(d.vertex_base + v) as usize].locked != 0)
            {
                *status = LOCKED;
                continue;
            }
            if !inside(tri.map(|v| src.points[v as usize]), point) {
                *status = BAD_POINT;
                continue;
            }
            control.eligible += 1;
            if control.admitted >= room {
                *status = NO_ROOM;
                continue;
            }
            *status = INSERTED;
            let rank = control.admitted;
            control.admitted += 1;
            ranks[inverse[f as usize]] = rank;
            let vertex = after.vertex_count;
            let first_spoke = after.edge_count;
            let first_child = after.face_count;
            after.vertex_count += 1;
            after.edge_count += 3;
            after.face_count += 2;
            data.records[(d.face_base + rank) as usize] = Record {
                parent: f,
                vertex,
                first_spoke,
                first_child,
            };
            data.vertices[(d.vertex_base + vertex) as usize] = Vertex {
                point,
                locked: 0,
                dirty: 1,
            };
            for i in 0..3 {
                let j = (i + 1) % 3;
                let child = [tri[i], tri[j], vertex];
                let new_id = if i == 0 {
                    triangles[f as usize] = child;
                    f
                } else {
                    triangles.push(child);
                    triangles.len() as u32 - 1
                };
                data.faces[(d.face_base + new_id) as usize] = Face {
                    corners: [parent.corners[i], parent.corners[j], value],
                    material: parent.material,
                    dirty: 1,
                    ..Default::default()
                };
                data.vertices[(d.vertex_base + tri[i]) as usize].dirty = 1;
                let e = side(original, d, tri[i], tri[j]);
                data.edges[(d.edge_base + e) as usize].dirty = 1;
                let spoke = first_spoke + i as u32;
                data.edges[(d.edge_base + spoke) as usize] = Edge {
                    locked: 0,
                    dirty: 1,
                };
                let at = (d.ev + 2 * spoke) as usize;
                assert_eq!(&gpu[at..at + 2], &[vertex, tri[i]]);
            }
        }
        control.ok = 1;
        control.original_faces = d.face_count;
        if control.admitted > 0 {
            after.revision += 1;
        }
        assert_eq!(updated.layout().meshes()[m], after, "mesh {m}");
        check_triangles(gpu, after, &triangles);
        let start = d.edit_base as usize;
        assert_eq!(&out.edits[start..][..ranks.len()], ranks);
        assert_eq!(
            &out.edits[start + ranks.len()..][..statuses.len()],
            statuses
        );
        // Original seeds and endpoints stay put. No spare row beyond
        // the new counts should be initialized. With no winner, compare
        // every packed relation word, including spare rows.
        let unchanged = |start: u32, len: u32| {
            let range = start as usize..(start + len) as usize;
            assert_eq!(
                gpu[range.clone()],
                original[range],
                "mesh {m}, word {start}"
            );
        };
        unchanged(d.ev, 2 * d.edge_count);
        unchanged(d.ve, d.vertex_count);
        unchanged(
            d.ev + 2 * after.edge_count,
            2 * (d.edge_capacity - after.edge_count),
        );
        unchanged(
            d.ef + 2 * after.edge_count,
            2 * (d.edge_capacity - after.edge_count),
        );
        unchanged(
            d.fe + 3 * after.face_count,
            3 * (d.face_capacity - after.face_count),
        );
        unchanged(
            d.ve + after.vertex_count,
            d.vertex_capacity - after.vertex_count,
        );
        if control.admitted == 0 {
            unchanged(d.ef, 2 * d.edge_count);
            unchanged(d.fe, 3 * d.face_count);
        }
    }
    assert_eq!(out.data.controls, data.controls);
    assert_eq!(out.data.records, data.records);
    assert_eq!(out.data.vertices, data.vertices);
    assert_eq!(out.data.edges, data.edges);
    assert_eq!(out.data.faces, data.faces);
}

#[test]
fn reject_duplicate_and_out_of_range_requests() {
    let mut a = quad(2);
    a.requests.push(a.requests[1]);
    assert!(Scene::new(&[a]).is_err());
    let mut b = quad(2);
    b.requests[0].0 = 2;
    assert!(Scene::new(&[b]).is_err());
}

fn grid(width: u32, room: u32) -> Input {
    let mut grid = quad(room);
    grid.points = (0..width * width)
        .map(|i| [6 * (i % width) as i32, 6 * (i / width) as i32])
        .collect();
    grid.triangles.clear();
    grid.requests.clear();
    for y in 0..width - 1 {
        for x in 0..width - 1 {
            let a = y * width + x;
            for mut triangle in [[a, a + 1, a + width + 1], [a, a + width + 1, a + width]] {
                let f = grid.triangles.len() as u32;
                triangle.rotate_left(f as usize % 3);
                grid.triangles.push(triangle);
                if !f.is_multiple_of(7) {
                    let p = std::array::from_fn(|k| {
                        triangle
                            .iter()
                            .map(|&v| grid.points[v as usize][k])
                            .sum::<i32>()
                            / 3
                    });
                    grid.requests.push((f, p, 5000 + f));
                }
            }
        }
    }
    grid
}

#[test]
#[ignore = "requires a GPU adapter"]
fn adjacent_winners_and_partial_tiles_match_the_cpu_at_every_lane_count() {
    let app = Application::new();
    let mut inputs = [quad(2), grid(19, 333), quad(1), grid(2, 0)];
    let mut reference = None;
    for lanes in [1, 3, 64, 128, 256] {
        // Deterministic permutation unrelated to face or workgroup order.
        for src in &mut inputs {
            src.requests
                .sort_by_key(|r| (r.0 ^ lanes).wrapping_mul(0x9e3779b9));
        }
        let scene = Scene::new(&inputs).unwrap();
        let out = app.run(&scene, WorkgroupConfig::linear(lanes));
        verify(&inputs, &scene, &out);
        assert_eq!(out.data.controls[1].admitted, 333);
        if let Some(old) = &reference {
            assert_eq!(&out, old);
        }
        reference = Some(out);
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn independent_limits_never_leak_ids_or_change_neighbors() {
    let app = Application::new();
    let mut inputs = vec![quad(2); 15];
    for (i, src) in inputs[..6].iter_mut().enumerate() {
        let winners = (i / 3) as u32;
        match i % 3 {
            0 => src.spare.vertices = winners,
            1 => src.spare.edges = 3 * winners + 2,
            _ => src.spare.faces = 2 * winners + 1,
        }
    }
    let mut scene = Scene::new(&inputs).unwrap();
    for (i, control) in scene.data.controls[6..14].iter_mut().enumerate() {
        let resource = i % 4;
        let cost = [1, 3, 2, 1][resource];
        control.room[resource] = (i as u32 / 4 + 1) * cost - 1;
    }
    // The last mesh's physical output binding has only one record.
    let last = scene.batch.layout().meshes()[14];
    scene.data.records.truncate(last.face_base as usize + 1);
    let out = app.run(&scene, WorkgroupConfig::linear(64));
    verify(&inputs, &scene, &out);
    assert_eq!(
        out.data
            .controls
            .iter()
            .map(|c| c.admitted)
            .collect::<Vec<_>>(),
        [0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    );
}

#[test]
#[ignore = "requires a GPU adapter"]
fn invalid_points_and_locks_do_not_consume_ranks() {
    let app = Application::new();
    let mut inputs = vec![quad(1); 10];
    // Points on the diagonal, outside, and on a corner. Later valid
    // requests must still get rank 0.
    for (src, point) in inputs
        .iter_mut()
        .zip([[3, 3], [7, 1], [6, 0], [i32::MAX, i32::MIN]])
    {
        src.requests[1].1 = point;
    }
    inputs[4].triangles[0].reverse();
    inputs[4].triangles[1].reverse();
    inputs[5].requests.truncate(1);
    inputs[6].requests.clear();
    let mut scene = Scene::new(&inputs).unwrap();
    let desc = scene.batch.layout().meshes();
    scene.data.vertices[desc[7].vertex_base as usize + 1].locked = 1;
    scene.data.faces[desc[8].face_base as usize].locked = 1;
    // Locked edges are preserved, including the shared diagonal.
    for e in 0..desc[9].edge_count {
        scene.data.edges[(desc[9].edge_base + e) as usize].locked = 1;
    }
    let out = app.run(&scene, WorkgroupConfig::linear(3));
    verify(&inputs, &scene, &out);
    for m in [0, 1, 2, 3, 5, 7, 8] {
        assert_eq!(out.data.records[desc[m].face_base as usize].parent, 1);
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn scratch_failure_is_transactional() {
    let app = Application::new();
    let scene = Scene::new(&[quad(2), grid(12, 15)]).unwrap();
    let out = app.run(&scene, WorkgroupConfig::linear(64).with_scratch_words(1));
    assert!(out.reports.iter().all(ValidationReport::valid));
    assert_eq!(out.topology, scene.batch.words());
    assert_eq!(out.data.faces, scene.data.faces);
    assert_eq!(out.data.vertices, scene.data.vertices);
    assert_eq!(out.data.edges, scene.data.edges);
    assert_eq!(out.data.records, scene.data.records);
    for c in out.data.controls {
        assert_eq!((c.ok, c.eligible, c.admitted), (0, 0, 0));
        assert!(c.missing > 0);
        assert_eq!(c.refusal, 4);
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn only_the_next_round_can_edit_a_new_face() {
    let app = Application::new();
    let mut input = quad(2);
    input.points = vec![[0, 0], [12, 0], [12, 12], [0, 12]];
    input.requests = vec![(0, [9, 3], 11)];
    let mut scene = Scene::new(&[input]).unwrap();
    let config = WorkgroupConfig::linear(64);
    let first = app.run(&scene, config);
    assert!(first.reports[0].valid());
    assert_eq!(first.data.controls[0].admitted, 1);
    scene.batch = Batch::from_words(first.topology).unwrap();
    scene.data = first.data;
    assert_eq!(scene.batch.layout().meshes()[0].face_count, 4);
    // Face 2 now holds vertices 1, 2 and 4. Request its centroid.
    let child = &mut scene.data.faces[2];
    assert_eq!(child.requested, 0);
    child.requested = 1;
    child.x = 11;
    child.y = 5;
    child.value = 22;
    let second = app.run(&scene, config);
    assert!(second.reports[0].valid());
    let batch = Batch::from_words(second.topology).unwrap();
    let d = batch.layout().meshes()[0];
    assert_eq!(
        (d.vertex_count, d.edge_count, d.face_count, d.revision),
        (6, 11, 6, 2)
    );
    assert_eq!(
        second.data.records[0],
        Record {
            parent: 2,
            vertex: 5,
            first_spoke: 8,
            first_child: 4
        }
    );
    check_triangles(
        batch.words(),
        d,
        &[
            [0, 1, 4],
            [0, 2, 3],
            [1, 2, 5],
            [2, 0, 4],
            [2, 4, 5],
            [4, 1, 5],
        ],
    );
    scene.batch = batch;
    scene.data = second.data;
    let empty = app.run(&scene, config);
    assert_eq!(empty.data.controls[0].admitted, 0);
    assert_eq!(empty.topology, scene.batch.words());
    assert_eq!(empty.data.faces, scene.data.faces);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn closed_mesh_and_empty_neighbor_preserve_all_original_seeds() {
    let app = Application::new();
    let inputs = [
        Input {
            points: vec![],
            triangles: vec![],
            spare: Counts::default(),
            requests: vec![],
        },
        Input {
            points: vec![[0, 0], [12, 0], [0, 12], [3, 3]],
            triangles: vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]],
            spare: Counts {
                vertices: 4,
                edges: 12,
                faces: 8,
            },
            requests: vec![
                (0, [4, 4], 0),
                (1, [5, 1], 1),
                (2, [5, 5], 2),
                (3, [1, 5], 3),
            ],
        },
    ];
    let scene = Scene::new(&inputs).unwrap();
    let out = app.run(&scene, WorkgroupConfig::linear(64));
    verify(&inputs, &scene, &out);
    assert_eq!(out.data.controls[1].admitted, 4);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn refusal_is_local_and_does_not_publish_misleading_counts() {
    let app = Application::new();
    let config = WorkgroupConfig::linear(64);
    let mut scene = Scene::new(&[quad(2), quad(2)]).unwrap();
    let d = scene.batch.layout().meshes()[1];
    for (word, value, expected) in [
        (
            mopmesh::workgroup::HEADER_WORDS + mopmesh::workgroup::DESC_WORDS,
            0,
            1,
        ),
        (d.ev as usize, INVALID, 2),
    ] {
        let out = app.run_after_upload(&scene, config, |gpu| {
            app.queue
                .write_buffer(gpu.mesh(), 4 * word as u64, bytemuck::bytes_of(&value));
        });
        let result = out.data.controls[1];
        assert_eq!(
            (
                result.ok,
                result.refusal,
                result.original_faces,
                result.admitted
            ),
            (0, expected, 0, 0)
        );
        assert!(!out.reports[1].valid());
        assert_eq!(out.data.controls[0].admitted, 2);
        assert!(out.reports[0].valid());
        let mut want = scene.batch.words().to_vec();
        want[word] = value;
        assert_eq!(&out.topology[d.ev as usize..], &want[d.ev as usize..]);
        assert_eq!(
            &out.data.faces[d.face_base as usize..],
            &scene.data.faces[d.face_base as usize..]
        );
    }
    scene.data.vertices.pop();
    let out = app.run(&scene, config);
    assert_eq!(out.data.controls[1].refusal, 3);
    assert_eq!(out.data.controls[1].ok, 0);
    assert_eq!(out.data.controls[0].admitted, 2);
    assert_eq!(
        &out.topology[d.ev as usize..],
        &scene.batch.words()[d.ev as usize..]
    );
    assert!(out.reports.iter().all(ValidationReport::valid));
}

#[test]
#[ignore = "requires a GPU adapter"]
fn ranked_insertions_use_the_same_capacity_after_renumbering() {
    let app = Application::new();
    let original = grid(19, 127);
    let mut reordered = original.clone();
    reordered.points.reverse();
    reordered.triangles.reverse();
    let n = reordered.points.len() as u32;
    for t in &mut reordered.triangles {
        let [a, b, c] = *t;
        *t = [n - 1 - c, n - 1 - a, n - 1 - b];
    }
    reordered.requests.reverse();
    for r in &mut reordered.requests {
        r.0 = reordered.triangles.len() as u32 - 1 - r.0;
    }
    let inputs = [original, reordered, quad(1), grid(3, 0), quad(1)];
    let mut scene = Scene::new(&inputs).unwrap();
    for (m, src) in inputs.iter().enumerate().take(4) {
        scene.data.controls[m].ranked = 1;
        let d = scene.batch.layout().meshes()[m];
        for &(f, _, value) in &src.requests {
            scene.data.faces[(d.face_base + f) as usize].key = if m == 2 {
                [0; 2] // duplicate pairs fall back to the larger face ID
            } else {
                [value % 3, u32::MAX - value]
            };
        }
    }
    let mut reference = None;
    for lanes in [1, 3, 64, 128, 256] {
        let out = app.run(&scene, WorkgroupConfig::linear(lanes));
        verify(&inputs, &scene, &out);
        let new_points = |m: usize| {
            let d = scene.batch.layout().meshes()[m];
            assert_eq!(out.data.controls[m].admitted, 127);
            &out.data.vertices[(d.vertex_base + d.vertex_count) as usize..][..127]
        };
        assert_eq!(new_points(0), new_points(1));
        let first_parent =
            |m: usize| out.data.records[scene.batch.layout().meshes()[m].face_base as usize].parent;
        assert_eq!(first_parent(2), 1);
        assert_eq!(first_parent(4), 0);
        if let Some(old) = &reference {
            assert_eq!(old, &out);
        }
        reference = Some(out);
    }
}
