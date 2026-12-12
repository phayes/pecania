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

pub(super) fn verify(tiles: &[Tile], out: &Output) {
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
    let out = App::new().prepare(64).run(&scene, 8, 128);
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
    let full = app
        .prepare(64)
        .run(&Scene::new(&tiles, 128, 128, true), 0, 160);
    verify(&tiles, &full);
    assert!(full.states.iter().all(|s| s.evaluated == s.full_work));
    assert_eq!(full.states[0].measurements, 1);
    assert_eq!(full.states[0].inserted + full.states[0].splits, 0);
    for (lanes, extra) in [(1, 0), (3, 1), (128, 3), (256, 128)] {
        for tile in &mut tiles {
            tile.samples.rotate_left(3);
            tile.samples.reverse();
        }
        let result = app
            .prepare(lanes)
            .run(&Scene::new(&tiles, extra, 128, false), 6, 160);
        verify(&tiles, &result);
        same_live(&result, &full);
    }
}

pub(super) fn same_live(result: &Output, full: &Output) {
    assert_eq!(result.pending, 0);
    assert_eq!(result.states.len(), full.states.len());
    assert!(result.states.iter().all(|s| s.status == DONE));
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
            assert_eq!(result.batch.words()[r.clone()], full.batch.words()[r]);
        }
    }
    assert_eq!(result.vertices, full.vertices);
    assert_eq!(result.labels, full.labels);
    for (a, b) in result.states.iter().zip(&full.states) {
        assert_eq!((a.flips, a.winner, a.peak), (b.flips, b.winner, b.peak));
        assert!(a.evaluated <= a.full_work);
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn exhausted_pending_failed_and_converged_are_distinct() {
    let app = App::new();
    let tiles = [terrain(4, 0), terrain(4, 40)];
    let full = app.prepare(3).run(&Scene::new(&tiles, 0, 0, false), 8, 0);
    assert_eq!(full.states[0].status, 3);
    assert_eq!(full.states[0].pauses, 1);
    assert_eq!(full.states[0].passes, 1);
    assert_eq!(full.states[1].status, DONE);
    assert_eq!(full.pending, 0);
    assert_eq!(full.batch.layout().meshes()[0].vertex_count, 4);
    let partial = app.prepare(3).run(&Scene::new(&tiles, 2, 2, false), 1, 0);
    assert_eq!(partial.states[0].status, 0);
    assert_eq!(partial.states[1].status, DONE);
    assert_eq!(partial.pending, 1);
    assert_eq!(partial.batch.layout().meshes()[0].vertex_count, 5);
    let mut bad = Scene::new(&tiles, 2, 2, false);
    bad.states[0].capacity = 1;
    let result = app.prepare(64).run(&bad, 8, 0);
    assert_eq!(result.states[0].status, 4);
    assert_eq!(result.states[1].status, DONE);
    let mut conflict = Scene::new(&tiles, 2, 2, false);
    conflict.samples[0].point[2] += 1;
    let result = app.prepare(64).run(&conflict, 8, 0);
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
    let out = App::new()
        .prepare(64)
        .run(&Scene::new(&tiles, 1, 8, false), 5, 64);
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
    let prepared = app.prepare(3);
    let mut lattice = terrain(2, 0);
    for [x, y, z] in &mut lattice.samples {
        *z = (*x).pow(2) + (*y).pow(2);
    }
    let tiles = [terrain(1, 0), lattice];
    let full = prepared.run(&Scene::new(&tiles, 5, 5, false), 0, 32);
    verify(&tiles, &full);
    assert_eq!(full.states[0].winner, INVALID);
    assert_eq!(full.states[0].peak.parts(), (0, 1));
    assert_eq!(full.batch.layout().meshes()[1].vertex_count, 9);
    for extra in 0..5 {
        // Grow before the first step, during edits or legalization and
        // after the old allocation can no longer admit the winner.
        for budget in [extra, 16] {
            let out = prepared.run(&Scene::new(&tiles, extra, 5, false), budget, 32);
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

fn triangles(out: &Output, m: usize) -> Vec<Triangle> {
    let d = out.batch.layout().meshes()[m];
    let words = out.batch.words();
    (0..d.face_count)
        .map(|f| {
            [0, 1, 2].map(|i| {
                let word = words[(d.fe + f * 3 + i) as usize];
                words[(d.ev + word) as usize]
            })
        })
        .collect()
}

fn endpoints(out: &Output, m: usize, e: u32) -> [u32; 2] {
    let d = out.batch.layout().meshes()[m];
    [0, 1].map(|i| out.batch.words()[(d.ev + e * 2 + i) as usize])
}

fn adjacent(out: &Output, m: usize, e: u32) -> [u32; 2] {
    let d = out.batch.layout().meshes()[m];
    [0, 1].map(|i| out.batch.words()[(d.ef + e * 2 + i) as usize])
}

// Check the partition in XY. Sampled elevations along a coarse segment
// can change, so interpolation in 3D is deliberately not a nesting test.
fn partition(
    parent: &Output,
    fine: &Output,
    m: usize,
    tile: &Tile,
    request: ChildRequest,
) -> usize {
    let p = parent.batch.layout().meshes()[m];
    let d = fine.batch.layout().meshes()[m];
    let state = fine.states[m];
    assert_eq!(state.status, DONE, "{state:?}");
    assert_eq!(state.tolerance, request.tolerance);
    assert_eq!(
        state.splits + state.inserted,
        d.vertex_count - p.vertex_count
    );
    let v = &fine.vertices[d.vertex_base as usize..][..d.vertex_count as usize];
    assert_eq!(
        &v[..p.vertex_count as usize],
        &parent.vertices[p.vertex_base as usize..][..p.vertex_count as usize]
    );
    for (i, vertex) in v.iter().enumerate().skip(p.vertex_count as usize) {
        assert!(
            vertex
                .parents
                .iter()
                .all(|&id| id == INVALID || (id as usize) < i)
        );
        assert!(tile.samples.contains(&vertex.value.point));
    }
    let points = v.iter().map(|v| v.value.point).collect::<Vec<_>>();
    let old = triangles(parent, m);
    let new = triangles(fine, m);
    let tags = &fine.cache[d.face_base as usize..][..d.face_count as usize];
    let mut areas = vec![0i128; old.len()];
    let point = |v: u32| points[v as usize];
    for (child, row) in new.iter().zip(tags) {
        let owner = row.parent as usize;
        let corners = old[owner].map(point);
        let high = corners.map(|p| p[2]).into_iter().max().unwrap();
        assert_eq!(row.material, 1 + u32::from(high >= request.cutoff));
        let [a, b, c] = child.map(point);
        let area = det(a, b, c);
        assert!(area > 0);
        areas[owner] += area;
        for i in 0..3 {
            for x in [a, b, c] {
                assert!(
                    det(corners[i], corners[(i + 1) % 3], x) >= 0,
                    "child {child:?} crosses parent {:?}",
                    old[owner]
                );
            }
        }
    }
    for (f, t) in old.iter().enumerate() {
        let [a, b, c] = t.map(point);
        assert_eq!(areas[f], det(a, b, c), "parent {f}");
    }
    // Every original edge must be tiled by exactly the consecutive
    // subsegments through all collinear vertices, on both incident sides.
    let mut remaining = BTreeMap::new();
    for e in 0..d.edge_count {
        let mut ab = endpoints(fine, m, e);
        ab.sort_unstable();
        assert!(remaining.insert(ab, e).is_none());
    }
    // Rule out crossings and T-junctions directly, even if the
    // overlapping and missing areas would cancel in a sum.
    let segments = remaining
        .keys()
        .map(|ids| ids.map(point))
        .collect::<Vec<_>>();
    for (i, &[a, b]) in segments.iter().enumerate() {
        for &[c, d] in &segments[..i] {
            assert!(det(a, b, c) * det(a, b, d) >= 0 || det(c, d, a) * det(c, d, b) >= 0);
        }
        for &x in &points {
            if x != a && x != b && det(a, b, x) == 0 {
                assert!((0..2).any(|k| x[k] < a[k].min(b[k]) || x[k] > a[k].max(b[k])));
            }
        }
    }
    let mut subdivided = 0;
    for e in 0..p.edge_count {
        let [a, b] = endpoints(parent, m, e).map(point);
        let mut chain = (0..d.vertex_count)
            .filter(|&id| {
                let x = point(id);
                det(a, b, x) == 0
                    && (0..2).all(|k| x[k] >= a[k].min(b[k]) && x[k] <= a[k].max(b[k]))
            })
            .collect::<Vec<_>>();
        chain.sort_by_key(|&id| point(id));
        assert!(chain.len() >= 2);
        let label = parent.labels[(p.edge_base + e) as usize];
        let wanted = if label == 0 { 0x80000000 | e } else { label };
        let mut expected = adjacent(parent, m, e);
        expected.sort_unstable();
        if label == 0 && chain.len() > 2 {
            subdivided += 1;
        }
        for pair in chain.windows(2) {
            let mut key = [pair[0], pair[1]];
            key.sort_unstable();
            let child = remaining.remove(&key).expect("missing edge chain link");
            assert_eq!(fine.labels[(d.edge_base + child) as usize], wanted);
            let mut owners = adjacent(fine, m, child).map(|f| {
                if f == INVALID {
                    INVALID
                } else {
                    tags[f as usize].parent
                }
            });
            owners.sort_unstable();
            assert_eq!(owners, expected);
        }
    }
    for (_, e) in remaining {
        assert_eq!(fine.labels[(d.edge_base + e) as usize], 0);
        let [a, b] = adjacent(fine, m, e);
        assert_eq!(tags[a as usize].parent, tags[b as usize].parent);
    }
    let (num, den) = state.peak.parts();
    if let Some(best) = maximum(&points, &new, tile) {
        assert_eq!(num * best.den as u128, den * best.num as u128);
    } else {
        assert_eq!(num, 0);
    }
    assert!(num <= den * u128::from(request.tolerance));
    subdivided
}

#[test]
#[ignore = "requires a GPU adapter"]
fn nested_refinement_preserves_each_parent_domain_and_both_sides_of_every_split() {
    let app = App::new();
    let mut regular = terrain(6, 9);
    for [x, y, z] in &mut regular.samples {
        *z = (*x - 3).pow(2) + (*y - 3).pow(2);
    }
    let tiles = [regular, terrain(5, 4), terrain(4, 5), terrain(3, 32)];
    let requests = [0, 0, 1, 2].map(|tolerance| ChildRequest {
        tolerance,
        cutoff: 18,
    });
    let run = |lanes, full| {
        app.prepare(lanes).run_levels(
            &Scene::new(&tiles, 1, 64, full),
            8,
            128,
            Some(Child {
                requests: &requests,
                passes: 240,
            }),
        )
    };
    let (coarse, fine) = run(64, false);
    verify(&tiles, &coarse);
    let fine = fine.unwrap();
    assert_eq!(fine.pending, 0);
    let mut split = 0;
    for (m, tile) in tiles.iter().enumerate() {
        split += partition(&coarse, &fine, m, tile, requests[m]);
    }
    assert!(split > 0, "exercise subdivision of formerly free edges");
    let (other, reference) = run(3, true);
    let reference = reference.unwrap();
    assert_eq!(other.batch, coarse.batch);
    assert_eq!(fine.batch, reference.batch);
    assert_eq!(fine.vertices, reference.vertices);
    assert_eq!(fine.labels, reference.labels);
    for (m, tile) in tiles.iter().enumerate() {
        partition(&other, &reference, m, tile, requests[m]);
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn unfinished_parents_and_child_capacity_are_local_failures() {
    let app = App::new();
    let scene = Scene::new(
        &[terrain(3, 0), terrain(3, 30), terrain(1, 0), terrain(3, 30)],
        0,
        0,
        false,
    );
    let requests = [0, 0, 0, 31].map(|tolerance| ChildRequest {
        tolerance,
        cutoff: 5,
    });
    let (parent, fine) = app.prepare(3).run_levels(
        &scene,
        0,
        6,
        Some(Child {
            requests: &requests,
            passes: 8,
        }),
    );
    assert_eq!(
        parent.states.iter().map(|s| s.status).collect::<Vec<_>>(),
        [3, DONE, DONE, DONE]
    );
    let fine = fine.unwrap();
    assert_eq!(
        fine.states.iter().map(|s| s.status).collect::<Vec<_>>(),
        [7, 3, DONE, 7]
    );
    for m in [0, 3] {
        assert!(parent.states[m].passes > 0);
        assert_eq!(fine.states[m].passes, 0);
        assert_eq!(fine.states[m].measurements, 0);
        assert_eq!(fine.states[m].winner, INVALID);
    }
    assert_eq!(fine.vertices, parent.vertices);
    assert_eq!(fine.batch, parent.batch);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn a_breakline_split_inherits_two_different_materials_and_keeps_the_coarse_copy() {
    let tile = Tile {
        side: 2,
        tolerance: 99,
        samples: vec![[0, 0, 20], [2, 0, 0], [2, 2, 0], [0, 2, 0], [1, 1, 99]],
    };
    let tiles = [tile.clone(), tile];
    let scene = Scene::new(&tiles, 1, 1, false);
    let app = App::new();
    let prepared = app.prepare(64);
    let saved = prepared.run(&scene, 0, 4);
    let requests = [0, 99].map(|tolerance| ChildRequest {
        tolerance,
        cutoff: 10,
    });
    let (coarse, child) = prepared.run_levels(
        &scene,
        0,
        4,
        Some(Child {
            requests: &requests,
            passes: 6,
        }),
    );
    assert_eq!(coarse.batch, saved.batch);
    assert_eq!(coarse.vertices, saved.vertices);
    assert_eq!(coarse.labels, saved.labels);
    assert_eq!(coarse.states, saved.states);
    let child = child.unwrap();
    for (m, tile) in tiles.iter().enumerate() {
        partition(&coarse, &child, m, tile, requests[m]);
    }
    assert_eq!(child.states[0].splits, 1);
    assert_eq!(child.states[1].splits, 0);
    let mut materials = child.cache[..4]
        .iter()
        .map(|entry| entry.material)
        .collect::<Vec<_>>();
    materials.sort_unstable();
    assert_eq!(materials, [1, 1, 2, 2]);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn rebinding_the_scheduler_preserves_earlier_bindings() {
    let app = App::new();
    let d = &app.device;
    let schedule = Kernel::new(d, &app.refine, "schedule", None);
    let inputs = |statuses: &[u32]| {
        statuses
            .iter()
            .map(|&status| State {
                status,
                ..State::zeroed()
            })
            .collect::<Vec<_>>()
    };
    let a = inputs(&[DONE, 0]);
    let b = inputs(&[DONE, DONE, 0, DONE]);
    let states_a = storage(d, "first states", &a);
    let states_b = storage(d, "second states", &b);
    let jobs_a = storage(d, "first queue", &[0, 1, 1, INVALID, INVALID, 77]);
    let jobs_b = storage(d, "second queue", &[1u32, 1, 1, 90, INVALID, 91, 92]);
    let first = schedule.bind(&[(4, &states_a), (5, &jobs_a)]);
    let second = schedule.bind(&[(4, &states_b), (5, &jobs_b)]);
    drop(schedule);
    let mut encoder = d.create_command_encoder(&Default::default());
    first.encode(&mut encoder, 2);
    second.encode(&mut encoder, 4);
    first.encode(&mut encoder, 2);
    let words = support::finish(
        d,
        &app.queue,
        encoder,
        &[&jobs_a, &jobs_b, &states_a, &states_b],
    );
    let mut tail = words.as_slice();
    assert_eq!(support::take::<u32>(&mut tail, 6), [2, 1, 1, 1, 1, 77]);
    assert_eq!(support::take::<u32>(&mut tail, 7), [2, 1, 1, 90, 2, 91, 92]);
    assert_eq!(support::take::<State>(&mut tail, a.len()), a);
    assert_eq!(support::take::<State>(&mut tail, b.len()), b);
    assert!(tail.is_empty());
}

#[test]
#[ignore = "requires a GPU adapter"]
fn stale_work_lists_match_fresh_lists_at_every_phase_boundary() {
    let app = App::new();
    let tiles = [terrain(5, 2), terrain(4, 100), terrain(3, 0), terrain(4, 0)];
    let mut scene = Scene::new(&tiles, 1, 64, false);
    // A capacity pause, immediate success, a conflicting elevation at
    // a corner and an invalid dirty list exercise all early exits.
    scene.samples[scene.states[2].first as usize].point[2] += 1;
    scene.states[3].capacity = 1;
    let requests = [ChildRequest {
        tolerance: 0,
        cutoff: 12,
    }; 4];
    for lanes in [3, 64] {
        let mut prepared = app.prepare(lanes);
        let run = |prepared: &Refinement<'_>| {
            let partial = prepared.run(&scene, 5, 2);
            let levels = prepared.run_levels(
                &scene,
                5,
                61,
                Some(Child {
                    requests: &requests,
                    passes: 59,
                }),
            );
            (partial, levels)
        };
        prepared.rounds_per_list = NonZeroU32::MIN;
        let expected = run(&prepared);
        let (partial, (parent, child)) = &expected;
        assert_eq!(partial.pending, 1);
        assert_eq!(partial.states[0].pauses, 1);
        assert_eq!(partial.states[1].passes, 1);
        assert_eq!(partial.states[2].status, 6);
        assert_eq!(partial.states[3].status, 4);
        assert_eq!(parent.pending, 0);
        assert_eq!(parent.states[0].status, DONE);
        let child = child.as_ref().unwrap();
        assert_eq!(child.states[1].status, DONE);
        assert_eq!(child.states[2].status, 7);
        assert_eq!(child.states[3].status, 7);
        // Compare counters, pending count, snapshots, and every cache,
        // attribute and topology row, including after a partial chunk.
        for span in [2, 3, 8, 16, 64, u32::MAX] {
            prepared.rounds_per_list = NonZeroU32::new(span).unwrap();
            assert_eq!(run(&prepared), expected, "lanes {lanes} span {span}");
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn all_paused_jobs_stay_put_until_an_explicit_resize() {
    let app = App::new();
    let mut prepared = app.prepare(64);
    let tiles = [terrain(5, 2), terrain(4, 0), terrain(5, 1)];
    let empty = Scene::new(&tiles, 0, 0, false);
    let once = prepared.run(&empty, 1, 0);
    assert_eq!(once.pending, 0);
    assert!(
        once.states
            .iter()
            .all(|s| s.status == 3 && s.pauses == 1 && s.passes == 1)
    );
    let grow = Scene::new(&tiles, 0, 64, false);
    let reference = prepared.run(&grow, 1, 64);
    verify(&tiles, &reference);
    for span in [1, 16, 64] {
        prepared.rounds_per_list = NonZeroU32::new(span).unwrap();
        assert_eq!(prepared.run(&empty, 16, 17), once);
        assert_eq!(prepared.run(&grow, 17, 64), reference);
        let pending = prepared.run(&grow, 17, 0);
        assert_eq!(pending.pending, 3);
        assert!(
            pending
                .states
                .iter()
                .all(|s| s.status == RUN && s.passes == 1)
        );
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn parent_validation_and_short_child_storage_block_only_the_affected_tiles() {
    // Read the shader reports directly. The deliberately corrupt topology
    // must never be admitted to the example's validated host Batch.
    let app = App::new();
    let d = &app.device;
    let mut scene = Scene::new(&vec![terrain(1, 2); 3], 0, 0, false);
    let desc = scene.batch.layout().meshes();
    let gpu = GpuBatch::upload(d, &scene.batch).unwrap();
    let check = app.validator.for_batch(&gpu).unwrap();
    app.queue.write_buffer(
        gpu.mesh(),
        u64::from(desc[1].ev) * 4,
        bytemuck::bytes_of(&INVALID),
    );
    for s in &mut scene.states {
        s.status = DONE;
        s.passes = 17;
    }
    let states = storage(d, "parent states", &scene.states);
    let labels = storage(d, "parent labels", &scene.labels);
    let cache = storage(
        d,
        "short cache",
        &vec![Cached::zeroed(); desc[2].face_base as usize],
    );
    let promote = app.prepare(3).promote.bind(&[
        (0, gpu.mesh()),
        (1, &storage(d, "vertices", &scene.vertices)),
        (2, &labels),
        (4, &states),
        (8, &cache),
        (11, check.reports()),
        (
            12,
            &storage(
                d,
                "children",
                &[ChildRequest {
                    tolerance: 1,
                    cutoff: 0,
                }; 3],
            ),
        ),
    ]);
    let mut encoder = d.create_command_encoder(&Default::default());
    check.encode(&mut encoder);
    promote.encode(&mut encoder, 3);
    let words = support::finish(
        d,
        &app.queue,
        encoder,
        &[check.reports(), &states, &cache, &labels, gpu.mesh()],
    );
    let mut tail = words.as_slice();
    let reports = support::take::<[u32; ValidationReport::WORDS]>(&mut tail, 3);
    assert_eq!(
        reports
            .iter()
            .map(|r| ValidationReport::from_words(r).unwrap().valid())
            .collect::<Vec<_>>(),
        [true, false, true]
    );
    let result = support::take::<State>(&mut tail, 3);
    assert_eq!(
        result.iter().map(|s| s.status).collect::<Vec<_>>(),
        [RUN, 7, 7]
    );
    assert!(result.iter().all(|s| s.passes == 0));
    let faces = support::take::<Cached>(&mut tail, desc[2].face_base as usize);
    assert_eq!((faces[1].parent, faces[1].material), (1, 2));
    assert!(
        faces[desc[1].face_base as usize..]
            .iter()
            .all(|&row| row == Cached::zeroed())
    );
    let mut expected = scene.labels;
    assert_eq!(expected[2], 0);
    expected[2] = 0x8000_0000 | 2;
    assert_eq!(support::take::<u32>(&mut tail, expected.len()), expected);
    let mut damaged = scene.batch.words().to_vec();
    damaged[desc[1].ev as usize] = INVALID;
    assert_eq!(tail, damaged);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn stale_jobs_do_not_retry_failed_flips() {
    // Invoke legalization before protecting the diagonal. Recovery would
    // reject the out-of-domain points before a normal run reached this pass.
    let app = App::new();
    let d = &app.device;
    let mut scene = Scene::new(&[terrain(1, 0), terrain(1, 0)], 0, 0, false);
    scene.vertices[0].value.point[0] = i32::MIN;
    let gpu = GpuBatch::upload(d, &scene.batch).unwrap();
    let states = storage(d, "states", &scene.states);
    let pass = app.prepare(3).legalize.bind(&[
        (0, gpu.mesh()),
        (1, &storage(d, "vertices", &scene.vertices)),
        (2, &storage(d, "labels", &scene.labels)),
        (3, &storage(d, "dirty list", &vec![0u32; scene.dirty_words])),
        (4, &states),
        (5, &storage(d, "stale jobs", &[2u32, 1, 1, 0, 1])),
        (6, gpu.claims()),
        (7, gpu.edits()),
    ]);
    let mut encoder = d.create_command_encoder(&Default::default());
    for _ in 0..16 {
        pass.encode(&mut encoder, 2);
    }
    let words = support::finish(d, &app.queue, encoder, &[&states, gpu.mesh()]);
    let mut tail = words.as_slice();
    let result = support::take::<State>(&mut tail, 2);
    assert_eq!((result[0].status, result[0].passes), (5, 1));
    assert_eq!((result[1].status, result[1].passes), (MEASURE, 1));
    assert_eq!(tail, scene.batch.words());
}
