//! Consumer integration tests.

use super::*;
use std::collections::BTreeSet;

type Point = [i32; 3];
type Triangle = [u32; 3];

// Independent CPU triangle list. Rebuild adjacency and rescan every
// sample on every step. Small test domains keep products within i128.
fn det(a: Point, b: Point, c: Point) -> i128 {
    let diff = |p: Point, q: Point, k: usize| i128::from(p[k]) - i128::from(q[k]);
    diff(b, a, 0) * diff(c, a, 1) - diff(b, a, 1) * diff(c, a, 0)
}

fn label(a: Point, b: Point, n: i32) -> u32 {
    if a[0] + a[1] == n && b[0] + b[1] == n {
        return BREAKLINE;
    }
    if (0..2).any(|i| a[i] == b[i] && (a[i] == 0 || a[i] == n)) {
        return 1;
    }
    0
}

fn illegal([a, b, c, d]: [Point; 4]) -> bool {
    if det(a, d, c) <= 0 || det(d, b, c) <= 0 {
        return false;
    }
    let norm = |x: Point| {
        (i128::from(x[0]) - i128::from(d[0])).pow(2) + (i128::from(x[1]) - i128::from(d[1])).pow(2)
    };
    let incircle = norm(a) * det(b, c, d) - norm(b) * det(a, c, d) + norm(c) * det(a, b, d);
    incircle > 0 || incircle == 0 && c.min(d) < a.min(b)
}

fn legalize(points: &[Point], faces: &mut [Triangle], n: i32) {
    for _ in 0..10000 {
        let mut sides = BTreeMap::new();
        for (i, face) in faces.iter().enumerate() {
            for k in 0..3 {
                let [a, b, c] = [0, 1, 2].map(|j| face[(j + k) % 3]);
                assert!(sides.insert((a, b), (i, c)).is_none());
                assert!(det(points[a as usize], points[b as usize], points[c as usize]) > 0);
            }
        }
        let mut changed = false;
        for (&(a, b), &(i, c)) in &sides {
            let Some(&(j, d)) = sides.get(&(b, a)) else {
                continue;
            };
            let quad = [a, b, c, d].map(|v| points[v as usize]);
            if label(quad[0], quad[1], n) == 0 && illegal(quad) {
                faces[i] = [a, d, c];
                faces[j] = [d, b, c];
                changed = true;
                break;
            }
        }
        if !changed {
            return;
        }
    }
    panic!("reference did not settle");
}

#[derive(Debug)]
struct Winner {
    point: Point,
    stencil: Vec<u32>,
    num: i128,
    den: i128,
}

fn maximum(points: &[Point], faces: &[Triangle], tile: &Tile) -> Option<Winner> {
    let mut best: Option<Winner> = None;
    for &p in &tile.samples {
        if points.contains(&p) {
            continue;
        }
        let mut matches = 0;
        for &face in faces {
            let [a, b, c] = face.map(|v| points[v as usize]);
            let weights = [det(p, b, c), det(a, p, c), det(a, b, p)];
            if weights.iter().any(|&w| w < 0) {
                continue;
            }
            matches += 1;
            let den = det(a, b, c);
            let num = (weights[0] * i128::from(a[2])
                + weights[1] * i128::from(b[2])
                + weights[2] * i128::from(c[2])
                - den * i128::from(p[2]))
            .abs();
            if best.as_ref().is_none_or(|q| {
                num * q.den > q.num * den || num * q.den == q.num * den && p < q.point
            }) {
                let mut stencil = face
                    .into_iter()
                    .zip(weights)
                    .filter_map(|(v, w)| (w > 0).then_some(v))
                    .collect::<Vec<_>>();
                stencil.sort_unstable();
                best = Some(Winner {
                    point: p,
                    stencil,
                    num,
                    den,
                });
            }
        }
        assert!((1..=2).contains(&matches), "{p:?}");
    }
    best
}

fn canonical(mut face: Triangle) -> Triangle {
    face.sort_unstable();
    face
}

fn verify(tiles: &[Tile], out: &Output) {
    assert_eq!(out.pending, 0);
    for (m, tile) in tiles.iter().enumerate() {
        let d = out.batch.layout().meshes()[m];
        let s = out.states[m];
        assert_eq!(s.status, DONE, "{s:?}");
        let vertices = &out.vertices[d.vertex_base as usize..][..d.vertex_count as usize];
        let mut sorted = tile.samples.clone();
        sorted.sort_unstable();
        for v in vertices {
            assert_eq!(sorted[v.value.id as usize], v.value.point);
        }
        let mut points = vertices[..4]
            .iter()
            .map(|v| v.value.point)
            .collect::<Vec<_>>();
        let n = tile.side;
        assert_eq!(
            points.iter().map(|p| [p[0], p[1]]).collect::<Vec<_>>(),
            [[0, 0], [n, 0], [n, n], [0, n]]
        );
        let mut faces = vec![[0, 1, 3], [1, 2, 3]]; // initial recovery
        let mut splits = 0;
        for v in &vertices[4..] {
            let best = maximum(&points, &faces, tile).unwrap();
            let p = v.value.point;
            assert_eq!(
                p,
                best.point,
                "mesh {m}, step {}, winner {best:?}",
                points.len()
            );
            assert!(best.num > i128::from(tile.tolerance) * best.den);
            let mut parents = v
                .parents
                .into_iter()
                .filter(|&x| x != INVALID)
                .collect::<Vec<_>>();
            parents.sort_unstable();
            assert_eq!(parents, best.stencil);
            assert_eq!(
                v.level,
                1 + parents
                    .iter()
                    .map(|&k| vertices[k as usize].level)
                    .max()
                    .unwrap()
            );
            splits += u32::from(parents.len() == 2);
            let id = points.len() as u32;
            // Subdivide all containing faces, dropping collinear children.
            let mut next = vec![];
            for face in faces {
                let [a, b, c] = face.map(|k| points[k as usize]);
                let areas = [det(a, b, p), det(b, c, p), det(c, a, p)];
                if areas.iter().any(|&x| x < 0) {
                    next.push(face);
                } else {
                    for i in 0..3 {
                        if areas[i] > 0 {
                            next.push([face[i], face[(i + 1) % 3], id]);
                        }
                    }
                }
            }
            faces = next;
            points.push(p);
            legalize(&points, &mut faces, n);
        }
        assert_eq!(s.splits, splits);
        assert_eq!(s.splits + s.inserted, d.vertex_count - 4);
        let (num, den) = s.peak.parts();
        if let Some(w) = maximum(&points, &faces, tile) {
            assert!(w.num <= w.den * i128::from(tile.tolerance));
            assert_eq!(num * w.den as u128, den * w.num as u128);
            assert_eq!(sorted[s.winner as usize], w.point);
        } else {
            assert_eq!(s.winner, INVALID);
            assert_eq!(num, 0);
        }
        let mut area = 0;
        let actual = (0..d.face_count)
            .map(|f| {
                let ids = [0, 1, 2].map(|k| {
                    let packed = out.batch.words()[(d.fe + 3 * f + k) as usize];
                    out.batch.words()[(d.ev + packed) as usize]
                });
                let [a, b, c] = ids.map(|i| points[i as usize]);
                let twice = det(a, b, c);
                assert!(twice > 0);
                // With one protected diagonal the two half-domains are
                // convex. Test the global empty-circle property against
                // every visible point by expanding the absolute lifts.
                let side = |v: Point| (v[0] + v[1] - n).signum();
                let class = (side(a) + side(b) + side(c)).signum();
                assert_ne!(class, 0);
                assert!([a, b, c].into_iter().all(|v| side(v) * class >= 0));
                let lift = |v: Point| i128::from(v[0]).pow(2) + i128::from(v[1]).pow(2);
                for &v in &points {
                    if side(v) * class < 0 {
                        continue;
                    }
                    let value = lift(a) * det(b, c, v) - lift(b) * det(a, c, v)
                        + lift(c) * det(a, b, v)
                        - lift(v) * twice;
                    assert!(value <= 0, "point {v:?} inside the circle of {ids:?}");
                }
                area += twice;
                canonical(ids)
            })
            .collect::<BTreeSet<_>>();
        assert_eq!(area, 2 * i128::from(n).pow(2));
        assert_eq!(actual, faces.into_iter().map(canonical).collect());
        assert_eq!(d.vertex_count + d.face_count, d.edge_count + 1);
        let mut length = 0;
        for e in 0..d.edge_count {
            let [a, b] =
                [0, 1].map(|k| points[out.batch.words()[(d.ev + 2 * e + k) as usize] as usize]);
            let value = out.labels[(d.edge_base + e) as usize];
            assert_eq!(value, label(a, b, n));
            if value == BREAKLINE {
                length += (a[0] - b[0]).abs();
            }
        }
        assert_eq!(length, n);
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn every_insertion_matches_full_cpu_reevaluation_and_preserves_constraints() {
    let tiles = [terrain(5, 2), terrain(4, 4), terrain(3, 32)];
    let scene = Scene::new(&tiles, 1, 64, false);
    let out = App::new().run(&scene, 64, 8, 128);
    verify(&tiles, &out);
    assert_eq!(out.states[0].pauses, 1);
    assert!(out.states[0].evaluated < out.states[0].full_work / 2);
    assert_eq!(out.states[2].passes, 1);
    assert_eq!(out.states[2].pauses, 0);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn ordering_workgroup_size_and_growth_do_not_change_the_result() {
    let app = App::new();
    let mut plane = terrain(4, 0);
    for [x, y, z] in &mut plane.samples {
        *z = 2 * *x - 3 * *y + 1;
    }
    let mut tied = terrain(4, 0);
    for [x, y, z] in &mut tied.samples {
        *z = if *x == 2 || *y == 2 { 7 } else { 0 };
    }
    let mut tiles = [plane, tied, terrain(5, 1)];
    let full = app.run(&Scene::new(&tiles, 128, 128, true), 64, 0, 160);
    verify(&tiles, &full);
    assert!(full.states.iter().all(|s| s.evaluated == s.full_work));
    assert_eq!(full.states[0].measurements, 1);
    assert_eq!(full.states[0].inserted + full.states[0].splits, 0);
    for (lanes, extra) in [(1, 0), (3, 1), (128, 3), (256, 128)] {
        for tile in &mut tiles {
            tile.samples.rotate_left(3);
            tile.samples.reverse();
        }
        let result = app.run(&Scene::new(&tiles, extra, 128, false), lanes, 6, 160);
        verify(&tiles, &result);
        // Spare relation rows can differ between fresh and grown buffers.
        // Compare all live rows, including slot order and revision.
        for (&d, &expected) in result
            .batch
            .layout()
            .meshes()
            .iter()
            .zip(full.batch.layout().meshes())
        {
            assert_eq!(d, expected);
            for (at, len) in [
                (d.ev, 2 * d.edge_count),
                (d.fe, 3 * d.face_count),
                (d.ef, 2 * d.edge_count),
                (d.ve, d.vertex_count),
            ] {
                let r = at as usize..(at + len) as usize;
                assert_eq!(
                    result.batch.words()[r.clone()],
                    full.batch.words()[r],
                    "lanes {lanes}"
                );
            }
        }
        assert_eq!(result.vertices, full.vertices);
        assert_eq!(result.labels, full.labels);
        for (a, b) in result.states.iter().zip(&full.states) {
            assert_eq!((a.flips, a.winner, a.peak), (b.flips, b.winner, b.peak));
            assert!(a.evaluated <= a.full_work);
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn exhausted_pending_failed_and_converged_are_distinct() {
    let app = App::new();
    let tiles = [terrain(4, 0), terrain(4, 40)];
    let full = app.run(&Scene::new(&tiles, 0, 0, false), 3, 8, 0);
    assert_eq!(full.states[0].status, 3);
    assert_eq!(full.states[0].pauses, 1);
    assert_eq!(full.states[0].passes, 1);
    assert_eq!(full.states[1].status, DONE);
    assert_eq!(full.pending, 0);
    assert_eq!(full.batch.layout().meshes()[0].vertex_count, 4);
    let partial = app.run(&Scene::new(&tiles, 2, 2, false), 3, 1, 0);
    assert_eq!(partial.states[0].status, 0);
    assert_eq!(partial.states[1].status, DONE);
    assert_eq!(partial.pending, 1);
    assert_eq!(partial.batch.layout().meshes()[0].vertex_count, 5);
    let mut bad = Scene::new(&tiles, 2, 2, false);
    bad.states[0].capacity = 1;
    let result = app.run(&bad, 64, 8, 0);
    assert_eq!(result.states[0].status, 4);
    assert_eq!(result.states[1].status, DONE);
    let mut conflict = Scene::new(&tiles, 2, 2, false);
    conflict.samples[0].point[2] += 1;
    let result = app.run(&conflict, 64, 8, 0);
    assert_eq!(result.states[0].status, 6);
    assert_eq!(result.states[1].status, DONE);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn insertion_and_edge_split_keep_exact_integer_extremes() {
    let n = i32::MAX;
    let low = i32::MIN;
    let high = i32::MAX;
    let samples = vec![
        [0, 0, low],
        [n, 0, high],
        [n, n, low],
        [0, n, high],
        [1, 1, high],
        [0, 3, high],
        [3, n - 3, low],
        [n - 2, n - 1, high],
    ];
    let tiles = [Tile {
        side: n,
        samples,
        tolerance: 0,
    }];
    let out = App::new().run(&Scene::new(&tiles, 1, 8, false), 64, 5, 64);
    let state = out.states[0];
    assert_eq!(state.status, DONE);
    assert_eq!(state.peak.parts().0, 0);
    assert_eq!(state.inserted + state.splits, 4);
    assert_eq!(state.splits, 2);
    for v in &out.vertices {
        assert!(tiles[0].samples.contains(&v.value.point));
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn corner_only_and_every_initial_capacity_of_a_small_lattice() {
    let app = App::new();
    let mut lattice = terrain(2, 0);
    for [x, y, z] in &mut lattice.samples {
        *z = (*x).pow(2) + (*y).pow(2);
    }
    let tiles = [terrain(1, 0), lattice];
    let full = app.run(&Scene::new(&tiles, 5, 5, false), 3, 0, 32);
    verify(&tiles, &full);
    assert_eq!(full.states[0].winner, INVALID);
    assert_eq!(full.states[0].peak.parts(), (0, 1));
    assert_eq!(full.batch.layout().meshes()[1].vertex_count, 9);
    for extra in 0..5 {
        // Grow before the first step, during edits or legalization and
        // after the old allocation can no longer admit the winner.
        for budget in [extra, 16] {
            let out = app.run(&Scene::new(&tiles, extra, 5, false), 3, budget, 32);
            verify(&tiles, &out);
            assert_eq!(out.vertices, full.vertices);
            assert_eq!(out.labels, full.labels);
            if budget == 16 {
                assert_eq!(out.states[1].pauses, 1);
            }
        }
    }
}

#[test]
#[should_panic(expected = "one elevation per position")]
fn rejects_conflicting_input_samples() {
    let mut tile = terrain(2, 0);
    tile.samples.push([0, 0, 90]);
    Scene::new(&[tile], 0, 0, false);
}
