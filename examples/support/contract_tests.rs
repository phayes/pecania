//! Compare contractions with independent triangle rebuilds.

#[path = "../../tests/support/collapse_cases.rs"]
pub(super) mod cases;
use super::*;
use mopmesh::workgroup::{Counts, INVALID, MeshDesc};
use std::collections::BTreeSet;

pub(super) fn ends(scene: &Scene, d: MeshDesc, e: u32) -> [u32; 2] {
    let i = (d.ev + 2 * e) as usize;
    scene.topology.words()[i..i + 2].try_into().unwrap()
}

pub(super) fn check_unchanged(a: &Scene, b: &Scene, m: usize) {
    let d = a.topology.layout().meshes()[m];
    assert_eq!(d, b.topology.layout().meshes()[m]);
    for (base, n) in [
        (d.ev, 2 * d.edge_capacity),
        (d.ef, 2 * d.edge_capacity),
        (d.fe, 3 * d.face_capacity),
        (d.ve, d.vertex_capacity),
    ] {
        let rows = base as usize..(base + n) as usize;
        assert_eq!(&a.topology.words()[rows.clone()], &b.topology.words()[rows]);
    }
    let rows = a.bases[m] as usize
        ..(a.bases[m] + d.vertex_capacity + d.edge_capacity + d.face_capacity) as usize;
    assert_eq!(&a.handles[rows.clone()], &b.handles[rows.clone()]);
    assert_eq!(&a.labels[rows.clone()], &b.labels[rows]);
}

fn check_commit(
    a: &Scene,
    b: &Scene,
    m: usize,
    faces: &[cases::Triangle],
    request: [u32; 4],
    report: [u32; 4],
) {
    let old = a.topology.layout().meshes()[m];
    let d = b.topology.layout().meshes()[m];
    let [edge, _, _, side] = request;
    let [x, y] = ends(a, old, edge);
    let (keep, drop) = if side == 0 { (x, y) } else { (y, x) };
    let vb = a.bases[m] as usize;
    let kept_id = a.handles[vb + keep as usize][0];
    assert_eq!(
        report,
        [1, d.revision, b.handles[vb + kept_id as usize][1], kept_id]
    );
    check_round(a, b, m, faces, &[(keep, drop)]);
}

// Determine all deleted original rows from the triangles. Resolve the
// rest via stable IDs, independently of the shader's dense move order.
pub(super) fn check_round(
    a: &Scene,
    b: &Scene,
    m: usize,
    faces: &[cases::Triangle],
    winners: &[(u32, u32)],
) {
    let old = a.topology.layout().meshes()[m];
    let d = b.topology.layout().meshes()[m];
    let mut gone_faces = BTreeSet::new();
    let mut erased = BTreeSet::new();
    let mut gone_vertices = BTreeSet::new();
    let mut replacements: Vec<_> = (0..old.vertex_count).collect();
    for &(keep, drop) in winners {
        assert!(gone_vertices.insert(drop));
        replacements[drop as usize] = keep;
        for (f, t) in faces.iter().enumerate() {
            if t.contains(&keep) && t.contains(&drop) {
                assert!(gone_faces.insert(f as u32));
                for &v in t {
                    if v != drop {
                        erased.insert([v.min(drop), v.max(drop)]);
                    }
                }
            }
        }
    }
    let gone_edges: BTreeSet<_> = (0..old.edge_count)
        .filter(|&e| {
            let [u, v] = ends(a, old, e);
            erased.contains(&[u.min(v), u.max(v)])
        })
        .collect();
    assert_eq!(gone_edges.len(), gone_faces.len() + winners.len());
    let expected = MeshDesc {
        vertex_count: old.vertex_count - winners.len() as u32,
        edge_count: old.edge_count - gone_edges.len() as u32,
        face_count: old.face_count - gone_faces.len() as u32,
        revision: old.revision.wrapping_add(1),
        ..old
    };
    assert_eq!(d, expected);
    let vb = a.bases[m] as usize;
    let eb = vb + d.vertex_capacity as usize;
    let fb = eb + d.edge_capacity as usize;
    // Every inverse entry, generation, label and spare row. The host
    // model knows which IDs died but does not assume any move order.
    for (base, capacity, n, before, deleted) in [
        (
            vb,
            d.vertex_capacity,
            d.vertex_count,
            old.vertex_count,
            gone_vertices,
        ),
        (
            eb,
            d.edge_capacity,
            d.edge_count,
            old.edge_count,
            gone_edges,
        ),
        (
            fb,
            d.face_capacity,
            d.face_count,
            old.face_count,
            gone_faces,
        ),
    ] {
        for i in 0..capacity as usize {
            let [id, row, generation] = b.handles[base + i];
            assert!(row < capacity && id < capacity);
            assert_eq!(b.handles[base + id as usize][1], i as u32);
            assert_eq!(b.handles[base + row as usize][0], i as u32);
            let [_, original, old_gen] = a.handles[base + i];
            let dead = deleted.contains(&original);
            assert_eq!(generation, old_gen + u32::from(dead));
            assert_eq!(row < n, original < before && !dead);
            if original >= before {
                assert_eq!(row, original);
            }
            if original < n && !dead {
                assert_eq!(row, original);
            }
            if i >= n as usize && i < before as usize {
                assert_eq!(b.labels[base + i], [INVALID; 4]);
            } else {
                let src = a.handles[base + id as usize][1];
                assert_eq!(b.labels[base + i], a.labels[base + src as usize]);
            }
        }
    }
    let original_row = |base: usize, row: u32| {
        let id = b.handles[base + row as usize][0];
        a.handles[base + id as usize][1]
    };
    let vertex = |v| original_row(vb, v);
    let substitute = |v: u32| replacements[v as usize];
    for e in 0..d.edge_count {
        let original = original_row(eb, e);
        assert_eq!(
            ends(b, d, e).map(vertex),
            ends(a, old, original).map(substitute)
        );
    }
    let words = b.topology.words();
    let mut occupied = BTreeSet::new();
    for f in 0..d.face_count {
        let original = original_row(fb, f);
        let tri = [0, 1, 2].map(|k: u32| {
            let w = words[(d.fe + 3 * f + k) as usize];
            assert!(occupied.insert(w), "two faces targeted the same EF word");
            assert_eq!(words[(d.ef + w) as usize], f);
            vertex(words[(d.ev + w) as usize])
        });
        assert_eq!(tri, faces[original as usize].map(substitute));
    }
    for (at, n, cap, stride) in [
        (d.ev, d.edge_count, d.edge_capacity, 2u32),
        (d.ef, d.edge_count, d.edge_capacity, 2),
        (d.fe, d.face_count, d.face_capacity, 3),
        (d.ve, d.vertex_count, d.vertex_capacity, 1),
    ] {
        assert!(
            words[(at + stride * n) as usize..(at + stride * cap) as usize]
                .iter()
                .all(|&w| w == INVALID)
        );
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn all_directed_edges_match_the_rebuild_and_keep_surviving_ids() {
    let (device, queue) = support::device();
    let cases = cases::inputs();
    let mut requests = vec![];
    let mut inputs = vec![];
    let mut allowed = vec![];
    for faces in &cases {
        let Some(n) = faces.iter().flatten().max().map(|v| v + 1) else {
            continue;
        };
        // No isolated row at the end. The kept endpoint can itself move.
        let input = MeshInput::new(n, faces).with_spare(Counts {
            vertices: 1,
            edges: 2,
            faces: 1,
        });
        let shape = Scene::new(Batch::build(&[input]).unwrap());
        let d = shape.topology.layout().meshes()[0];
        let old = cases::signature(n, faces);
        for e in 0..d.edge_count {
            let [x, y] = ends(&shape, d, e);
            for side in [0, 1] {
                let (u, v) = if side == 0 { (x, y) } else { (y, x) };
                allowed.push(cases::rebuild(n, faces, old, u, v));
                inputs.push(input);
                requests.push([e, 0, 0, side]);
            }
        }
    }
    let input = Scene::new(Batch::build(&inputs).unwrap());
    let mut reference = None;
    for lanes in [1, 3, 64, 128, 256] {
        let (out, results) = run(&device, &queue, &input, &requests, lanes);
        for (m, &report) in results.iter().enumerate() {
            if allowed[m] {
                assert_eq!(report[0], 1, "mesh {m} at {lanes} lanes");
                check_commit(&input, &out, m, inputs[m].triangles, requests[m], report);
            } else {
                assert_eq!(report, [7, 0, 0, 0]);
                check_unchanged(&input, &out, m);
            }
        }
        let words = out.topology.words();
        if let Some(ref first) = reference {
            assert!(words == first, "lane count changed the packed output");
        } else {
            reference = Some(words.to_vec());
        }
    }
    println!(
        "{} requests, {} accepted per lane count",
        requests.len(),
        allowed.iter().filter(|&&ok| ok).count()
    );
}

#[test]
#[ignore = "requires a GPU adapter"]
fn no_writes_on_stale_keys_revisions_or_late_generation_failure() {
    let (device, queue) = support::device();
    let q = MeshInput::new(4, &[[0, 1, 2], [0, 2, 3]]);
    let mut input = Scene::new(Batch::build(&[q; 6]).unwrap());
    // Last preflight fails on the face table after vertex and edge success.
    let d = input.topology.layout().meshes()[4];
    let fb = input.bases[4] + d.vertex_capacity + d.edge_capacity;
    let ef = d.ef as usize;
    let face = *input.topology.words()[ef..ef + 2].iter().min().unwrap();
    assert!(face < d.face_count);
    input.handles[(fb + face) as usize][2] = INVALID;
    let jobs = [
        [INVALID, 0, 0, 0],
        [0, 2, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 2],
        [0, 0, 0, 0],
        [0, 0, 0, 1],
    ];
    let (out, reports) = run(&device, &queue, &input, &jobs, 3);
    for (m, r) in reports.iter().take(5).enumerate() {
        assert_eq!(*r, [[5, 6, 3, 4, 8][m], 0, 0, 0]);
        check_unchanged(&input, &out, m);
    }
    assert_eq!(reports[5][0], 1);
    let (again, replayed) = run(&device, &queue, &out, &jobs, 64);
    assert_eq!(replayed[5], [3, 0, 0, 0]);
    check_unchanged(&out, &again, 5);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn next_request_resolves_an_edge_after_all_three_domains_moved() {
    let (device, queue) = support::device();
    let faces: Vec<_> = (0..8).map(|i| [i, (i + 1) % 8, 8]).collect();
    let input = Scene::new(Batch::build(&[MeshInput::new(9, &faces)]).unwrap());
    let (once, first) = run(&device, &queue, &input, &[[0, 0, 0, 0]], 3);
    assert_eq!(first[0], [1, 1, 0, 0]);
    // Destination row 1 now holds the centre vertex. The last
    // boundary edge (7,0) and its face also moved into the front.
    let d = once.topology.layout().meshes()[0];
    let eb = d.vertex_capacity as usize;
    let fb = eb + d.edge_capacity as usize;
    assert_eq!(once.handles[1][0], 8);
    assert_eq!(once.handles[eb + 1][0], 15);
    assert_eq!(once.handles[fb][0], 7);
    assert_eq!(ends(&once, d, 1), [7, 0]);
    // Stale row 1 as an ID, an old revision, and the wrong generation.
    for request in [[1, 0, 1, 0], [15, 0, 0, 1], [15, 1, 1, 1]] {
        let (same, r) = run(&device, &queue, &once, &[request], 64);
        assert_eq!(r[0], [if request[2] == 0 { 3 } else { 6 }, 0, 0, 0]);
        check_unchanged(&once, &same, 0);
    }
    let (twice, second) = run(&device, &queue, &once, &[[15, 0, 1, 1]], 128);
    assert_eq!(second[0], [1, 2, 0, 0]);
    let d = twice.topology.layout().meshes()[0];
    assert_eq!((d.vertex_count, d.edge_count, d.face_count), (7, 12, 6));
    for (base, n, cap) in [
        (0, d.vertex_count, d.vertex_capacity),
        (eb, d.edge_count, d.edge_capacity),
        (fb, d.face_count, d.face_capacity),
    ] {
        for row in 0..cap as usize {
            let id = twice.handles[base + row][0] as usize;
            assert_eq!(twice.handles[base + id][1], row as u32);
            assert_eq!(twice.handles[base + id][2], u32::from(row >= n as usize));
            if row < n as usize {
                assert_eq!(twice.labels[base + row], input.labels[base + id]);
            }
        }
    }
    // Original vertex 8 is still the centre. Each surviving triangle
    // keeps its winding, with both former rim vertices now replaced by 0.
    for f in 0..d.face_count {
        let original = twice.handles[fb + f as usize][0] as usize;
        assert!((1..=6).contains(&original));
        let words = twice.topology.words();
        let tri = [0, 1, 2].map(|k: u32| {
            let w = words[(d.fe + 3 * f + k) as usize];
            twice.handles[words[(d.ev + w) as usize] as usize][0]
        });
        assert_eq!(
            tri,
            faces[original].map(|v| if v == 1 || v == 7 { 0 } else { v })
        );
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn both_replacements_in_one_face_work_for_all_stored_directions() {
    use mopmesh::workgroup::ValidationRules;
    let (device, queue) = support::device();
    let faces = [[0, 1, 3], [1, 2, 3], [2, 0, 3]];
    let batch = Batch::build(&[MeshInput::new(4, &faces); 64]).unwrap();
    let mut words = batch.words().to_vec();
    let mut jobs = vec![];
    for (mask, d) in batch.layout().meshes().iter().enumerate() {
        assert_eq!(d.edge_count, 6);
        for edge in 0..6 {
            if mask & (1 << edge) == 0 {
                continue;
            }
            for base in [d.ev, d.ef] {
                let i = (base + 2 * edge) as usize;
                words.swap(i, i + 1);
            }
            for (base, n) in [(d.ve, 4), (d.fe, 9)] {
                for word in &mut words[base as usize..][..n] {
                    if *word >> 1 == edge {
                        *word ^= 1;
                    }
                }
            }
        }
        // Contract the centre 3 to vertex 0. The two remaining spokes
        // both occur in face 1 and both are retired.
        jobs.push([2, 0, 0, u32::from(words[(d.ev + 4) as usize] == 3)]);
    }
    let sizes = batch.layout().sizes();
    ValidationRules::simplicial()
        .validate_packed(&words, sizes.claim_words, sizes.edit_words, &[])
        .unwrap();
    let input = Scene::new(Batch::from_words(words).unwrap());
    let (out, reports) = run(&device, &queue, &input, &jobs, 64);
    for (m, &request) in jobs.iter().enumerate() {
        check_commit(&input, &out, m, &faces, request, reports[m]);
    }
    let proposals: Vec<_> = (0..jobs.len())
        .map(|m| super::coarsen_tests::request(&input, m, &[(0, 3)]))
        .collect();
    let (batch, results) = coarsen::run(&device, &queue, &input, &proposals, 3);
    assert!(results.iter().all(|r| *r == [1, 1, 1, 2]));
    assert_eq!(batch.topology.words(), out.topology.words());
    assert_eq!(batch.handles, out.handles);
    assert_eq!(batch.labels, out.labels);
}
