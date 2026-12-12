//! Test individual contraction decisions independently by rebuilding.
#[path = "support/classify.rs"]
mod classify;
#[path = "support/device.rs"]
mod device;

use mopmesh::flat::{Batch, Counts, INVALID, MeshInput, ValidationRules};
use std::collections::BTreeSet;

type Triangle = [u32; 3];

fn grid(nx: u32, ny: u32, wrap_x: bool, wrap_y: bool) -> Vec<Triangle> {
    let id = |x, y| (y % ny) * nx + x % nx;
    let mut faces = vec![];
    for y in 0..ny - u32::from(!wrap_y) {
        for x in 0..nx - u32::from(!wrap_x) {
            let [a, b, c, d] = [id(x, y), id(x + 1, y), id(x + 1, y + 1), id(x, y + 1)];
            faces.extend([[a, b, c], [a, c, d]]);
        }
    }
    faces
}

fn disk(n: u32, close: bool) -> Vec<Triangle> {
    let mut faces = Vec::new();
    for v in 0..n {
        faces.push([v, (v + 1) % n, n]);
        if close {
            faces.push([(v + 1) % n, v, n + 1]);
        }
    }
    faces
}

fn inputs() -> Vec<Vec<Triangle>> {
    let mut cases = vec![
        vec![],
        vec![[0, 1, 2]],
        grid(2, 2, false, false),
        vec![[0, 1, 2], [1, 0, 3], [2, 1, 3], [0, 2, 3]],
        grid(6, 7, false, false),
        grid(3, 5, true, false),
        grid(5, 4, true, false),
        grid(5, 2, true, false), // chords join different boundary loops
        grid(3, 5, true, true),
        grid(7, 6, true, true),
        disk(3, false),
        disk(4, false),
        disk(3, true),
        disk(4, true),
        disk(71, true),
    ];
    // A punctured torus and multiple independent components.
    let mut punctured = grid(5, 5, true, true);
    punctured.remove(13);
    cases.push(punctured);
    let mut two = grid(3, 3, false, false);
    two.extend(disk(7, true).into_iter().map(|t| t.map(|v| v + 9)));
    cases.push(two);
    let mut rotated = cases.clone();
    for faces in &mut rotated {
        faces.reverse();
        for (i, t) in faces.iter_mut().enumerate() {
            t.swap(0, 1);
            t.rotate_left(i % 3);
        }
    }
    cases.extend(rotated);
    cases
}

// For an already validated triangle surface, compare the number of
// non-isolated vertices, surface components, boundary loops and Euler
// characteristic. A previously isolated vertex must remain unused.
fn signature(n: u32, faces: &[Triangle]) -> [i32; 4] {
    let mut adjacency = vec![Vec::new(); n as usize];
    let mut boundary = vec![Vec::new(); n as usize];
    let mut edges = BTreeSet::new();
    let mut border = BTreeSet::new();
    for &[a, b, c] in faces {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let pair = (u.min(v), u.max(v));
            if edges.insert(pair) {
                adjacency[u as usize].push(v);
                adjacency[v as usize].push(u);
                border.insert(pair);
            } else {
                border.remove(&pair);
            }
        }
    }
    for (a, b) in border {
        boundary[a as usize].push(b);
        boundary[b as usize].push(a);
    }
    let components = |graph: &[Vec<u32>]| {
        let mut seen = vec![false; graph.len()];
        let mut count = 0;
        for (i, row) in graph.iter().enumerate() {
            if row.is_empty() || seen[i] {
                continue;
            }
            count += 1;
            let mut stack = vec![i as u32];
            while let Some(v) = stack.pop() {
                if !std::mem::replace(&mut seen[v as usize], true) {
                    stack.extend(&graph[v as usize]);
                }
            }
        }
        count
    };
    let used = adjacency.iter().filter(|r| !r.is_empty()).count() as i32;
    [
        used,
        components(&adjacency),
        components(&boundary),
        used - edges.len() as i32 + faces.len() as i32,
    ]
}

fn rebuild(n: u32, faces: &[Triangle], old: [i32; 4], keep: u32, drop: u32) -> bool {
    let after: Vec<_> = faces
        .iter()
        .filter(|t| !(t.contains(&keep) && t.contains(&drop)))
        .map(|t| t.map(|x| if x == drop { keep } else { x }))
        .collect();
    let mut unique = BTreeSet::new();
    if !after.iter().all(|face| {
        let mut t = *face;
        t.sort_unstable();
        unique.insert(t)
    }) {
        return false;
    }
    if Batch::build(&[MeshInput::new(n, &after)]).is_err() {
        return false;
    }
    let mut want = old;
    want[0] -= 1;
    signature(n, &after) == want
}

#[test]
#[ignore = "requires a GPU adapter"]
fn local_collapse_offers_match_rebuilding_the_entire_surface() {
    let cases = inputs();
    let inputs: Vec<_> = cases
        .iter()
        .map(|f| {
            let n = f.iter().flatten().max().map_or(0, |v| v + 2); // isolated vertex
            MeshInput::new(n, f).with_spare(Counts {
                vertices: 1,
                edges: 3,
                faces: 3,
            })
        })
        .collect();
    let batch = Batch::build(&inputs).unwrap();
    let sizes = batch.layout().sizes();
    ValidationRules::simplicial()
        .validate_packed(batch.words(), sizes.claim_words, sizes.edit_words, &[])
        .unwrap();
    let rows = sizes.rows.edges as usize;
    let run = |read_only| {
        classify::run_sized::<4>(
            "flat_collapse",
            batch.words(),
            rows,
            inputs.len() as u32,
            read_only,
        )
    };
    let results = run(true);
    assert_eq!(results, run(false));
    // Reverse every stored edge without changing triangle winding.
    // The same boundary fan now has opposite packed endpoint bits.
    let mut swapped = batch.words().to_vec();
    for d in batch.layout().meshes() {
        for e in 0..d.edge_count {
            for base in [d.ev, d.ef] {
                let at = (base + 2 * e) as usize;
                swapped.swap(at, at + 1);
            }
        }
        for (at, n) in [(d.ve, d.vertex_count), (d.fe, 3 * d.face_count)] {
            for word in &mut swapped[at as usize..][..n as usize] {
                if *word != INVALID {
                    *word ^= 1;
                }
            }
        }
    }
    ValidationRules::simplicial()
        .validate_packed(&swapped, sizes.claim_words, sizes.edit_words, &[])
        .unwrap();
    let reversed =
        classify::run_sized::<4>("flat_collapse", &swapped, rows, inputs.len() as u32, true);
    for (&[a, b, x, y], &row) in results.iter().zip(&reversed) {
        assert_eq!([a, b, y, x], row);
    }
    let mut counts = [0; 6];
    for (m, (d, input)) in batch.layout().meshes().iter().zip(inputs).enumerate() {
        let old = signature(input.vertex_count, input.triangles);
        let base = d.edge_base as usize;
        for e in 0..d.edge_count {
            let at = (d.ev + 2 * e) as usize;
            let [x, y] = [batch.words()[at], batch.words()[at + 1]];
            let [a, b, kept, other] = results[base + e as usize];
            assert_eq!((kept, other), (x, y));
            assert_eq!(a, b, "direction changed the answer");
            assert!((1..=5).contains(&a));
            counts[a as usize] += 1;
            for (u, v) in [(x, y), (y, x)] {
                let expected = rebuild(input.vertex_count, input.triangles, old, u, v);
                assert_eq!(a == 1, expected, "mesh {m} edge {e} {u} <- {v}, status {a}");
            }
        }
        for e in d.edge_count..d.edge_capacity {
            assert_eq!(results[base + e as usize], [INVALID; 4]);
        }
    }
    assert!(counts[1..].iter().all(|&n| n > 0));
    println!("Decisions by contraction status {counts:?}");
}
