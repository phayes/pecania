use super::*;

use std::collections::BTreeSet;

type Point = [i32; 2];

fn orient(a: Point, b: Point, c: Point) -> i128 {
    let diff = |x: i32, y: i32| i128::from(x) - i128::from(y);
    diff(b[0], a[0]) * diff(c[1], a[1]) - diff(b[1], a[1]) * diff(c[0], a[0])
}

// Six times the integral of the linear interpolant. Compare entire
// triangulations without implementing the local GPU selection rule.
fn volume(input: &Input, batch: &Batch, m: usize) -> i128 {
    let d = batch.layout().meshes()[m];
    let [s, t] = input.ends.map(|v| input.points[v as usize]);
    let f = input.faces[0].map(|v| input.points[v as usize]);
    let sign = orient(f[0], f[1], f[2]).signum();
    (0..d.face_count)
        .map(|i| {
            let [a, b, c] = [0, 1, 2].map(|k| {
                let w = batch.words()[(d.fe + 3 * i + k) as usize];
                input.points[batch.words()[(d.ev + w) as usize] as usize]
            });
            let det = orient(a, b, c);
            assert_eq!(det.signum(), sign);
            let h = |p| orient(s, t, p).max(0);
            det.abs() * (h(a) + h(b) + h(c))
        })
        .sum()
}

fn key(mut x: [u32; 2]) -> [u32; 2] {
    x.sort_unstable();
    x
}

fn edges(b: &Batch, m: usize) -> BTreeSet<[u32; 2]> {
    let d = b.layout().meshes()[m];
    (0..d.edge_count).map(|e| key(edge(b, d, e))).collect()
}

fn finished(input: &Input, out: &Output, m: usize) {
    let [status, id, _] = out.results[m];
    assert_eq!(status, 0, "mesh {m}");
    let desc = out.batch.layout().meshes()[m];
    assert!(id < desc.edge_count);
    assert_eq!(key(edge(&out.batch, desc, id)), key(input.ends));
    assert_eq!(out.labels[(desc.edge_base + id) as usize], FEATURE);
    for &(locked, label) in &input.protected {
        assert!(
            (0..desc.edge_count).any(|e| key(edge(&out.batch, desc, e)) == key(locked)
                && out.labels[(desc.edge_base + e) as usize] == label)
        );
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn every_flip_descends_and_no_removed_diagonal_returns() {
    let app = App::new();
    let base = corridor();
    let mut reverse = base.clone();
    reverse.ends.reverse();
    let mut clockwise = base.clone();
    for f in &mut clockwise.faces {
        f.reverse();
    }
    let mut wide = base.clone();
    for p in &mut wide.points {
        p[0] = i32::MIN + p[0] * 200_000_000;
        p[1] *= 107_374_182;
    }
    let inputs = [base, reverse, clockwise, wide];
    let scene = Scene::new(&inputs, 1);
    let steps = app.run(&scene, 3, 5);
    for (m, input) in inputs.iter().enumerate() {
        let mut prev = &scene.batch;
        let mut removed = BTreeSet::new();
        for (i, out) in steps.iter().enumerate() {
            let [status, _, flips] = out.results[m];
            let before = edges(prev, m);
            let after = edges(&out.batch, m);
            assert_eq!(flips, u32::from(i < 4));
            assert_eq!(status, u32::from(i < 3));
            assert_eq!(
                out.batch.layout().meshes()[m].revision,
                (i as u32 + 1).min(4)
            );
            if i < 4 {
                assert!(volume(input, prev, m) > volume(input, &out.batch, m));
                let lost = before.difference(&after).copied().collect::<Vec<_>>();
                assert_eq!(lost.len(), 1);
                assert!(removed.insert(lost[0]));
                if i == 0 {
                    // Replacement still crosses the requested segment.
                    let [s, t] = input.ends.map(|v| input.points[v as usize]);
                    let [a, b] = after
                        .difference(&before)
                        .next()
                        .unwrap()
                        .map(|v| input.points[v as usize]);
                    assert!(
                        orient(s, t, a) * orient(s, t, b) < 0
                            && orient(a, b, s) * orient(a, b, t) < 0
                    );
                }
            } else {
                assert_eq!(&out.batch, prev);
            }
            assert!(after.is_disjoint(&removed));
            if i >= 3 {
                finished(input, out, m);
            }
            prev = &out.batch;
        }
    }
    for lanes in [1, 64, 128, 256] {
        assert_eq!(steps, app.run(&scene, lanes, 5));
    }
    let all = app.run(&Scene::new(&inputs, 32), 64, 1).pop().unwrap();
    for (m, input) in inputs.iter().enumerate() {
        finished(input, &all, m);
        assert_eq!(all.results[m][2], 4);
        assert_eq!(edges(&all.batch, m), edges(&steps[4].batch, m));
    }
}

fn grid(w: u32, h: u32, seed: u32) -> Input {
    let mut points = Vec::new();
    let mut faces = Vec::new();
    let mut bits = seed;
    let row = w + 1;
    for y in 0..=h {
        for x in 0..=w {
            points.push([x as i32, y as i32]);
            if x == w || y == h {
                continue;
            }
            let a = x + y * row;
            let [b, c, d] = [a + 1, a + row + 1, a + row];
            bits = bits.wrapping_mul(1664525).wrapping_add(1013904223);
            if bits >> 31 == 0 {
                faces.extend([[a, b, c], [c, d, a]]);
            } else {
                faces.extend([[a, b, d], [b, c, d]]);
            }
        }
    }
    Input {
        points,
        faces,
        ends: [0, w + h * row],
        protected: vec![([0, 1], 1), ([0, row], 2)],
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn longer_crossings_are_independent_of_lane_count() {
    let app = App::new();
    let mut inputs = Vec::new();
    for (w, h) in [(1, 7), (3, 8), (7, 5), (11, 8), (13, 3), (17, 12)] {
        for seed in 0..4 {
            let mut input = grid(w, h, seed);
            if seed % 2 == 0 {
                input.faces.reverse();
            }
            if seed >= 2 {
                input.ends.reverse();
            }
            inputs.push(input);
        }
    }
    let scene = Scene::new(&inputs, 1024);
    let results = app.run(&scene, 64, 1);
    let out = &results[0];
    for (m, input) in inputs.iter().enumerate() {
        finished(input, out, m);
        assert!(volume(input, &out.batch, m) < volume(input, &scene.batch, m));
    }
    assert_eq!(results, app.run(&scene, 3, 1));
}

#[test]
#[ignore = "requires a GPU adapter"]
fn blocked_segments_are_rejected_before_any_edits() {
    let app = App::new();
    let mut cases = Vec::new();
    for pair in [[2, 4], [3, 4], [3, 5]] {
        let mut bad = corridor();
        bad.protected.push((pair, 8));
        cases.push((bad, 7));
    }
    let mut conflict = corridor();
    conflict.ends = [4, 0];
    cases.push((conflict, 7));
    let mut out_of_range = corridor();
    out_of_range.ends = [0, 6];
    cases.push((out_of_range, 2));
    let mut duplicate = corridor();
    duplicate.ends = [1, 1];
    cases.push((duplicate, 2));
    let mut span = corridor();
    span.points[1][0] = i32::MAX;
    span.points[0][0] = -1;
    cases.push((span, 4));
    cases.push((grid(3, 3, 17), 5)); // passes through two existing vertices
    // Outside with no crossings (the missing side of a concave pocket).
    let mut pocket = corridor();
    pocket.ends = [0, 3];
    cases.push((pocket, 8));
    // A crossing between disconnected components.
    let mut gap = grid(5, 2, 12);
    gap.faces.drain(4..6);
    gap.faces.drain(12..14);
    cases.push((gap, 6));
    // A true enclosed hole in the path from (0,0) to (7,4).
    let mut hole = grid(7, 4, 12);
    hole.faces.drain(20..22);
    cases.push((hole, 6));
    let mut isolated = corridor();
    isolated.points.push([5, 6]);
    isolated.ends = [0, 6];
    cases.push((isolated, 2));
    let mut through = corridor();
    through.points.push([3, 0]);
    cases.push((through, 5));
    let (inputs, statuses): (Vec<_>, Vec<_>) = cases.into_iter().unzip();
    let scene = Scene::new(&inputs, 128);
    let out = app.run(&scene, 64, 2);
    for step in out {
        for (m, &status) in statuses.iter().enumerate() {
            assert_eq!(step.results[m], [status, INVALID, 0], "case {m}");
        }
        assert_eq!(step.batch, scene.batch);
        assert_eq!(step.labels, scene.labels);
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn isolated_endpoints_need_no_edge_labels() {
    use mopmesh::workgroup::HEADER_WORDS;
    let input = Input {
        points: vec![[0, 0], [1, 0]],
        faces: vec![],
        ends: [0, 1],
        protected: vec![],
    };
    let mut scene = Scene::new(&[input], 1);
    let mut words = scene.batch.into_words();
    words[HEADER_WORDS + 10] = u32::MAX; // Arbitrary base for zero edge capacity.
    scene.batch = Batch::from_words(words).unwrap();
    let output = App::new().run(&scene, 3, 1).pop().unwrap();
    assert_eq!(output.results, [[2, INVALID, 0]]); // SEGMENT_TARGET
    assert_eq!(output.labels, scene.labels);
    assert_eq!(output.batch, scene.batch);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn zero_budget_can_label_an_existing_edge_but_cannot_flip() {
    let mut existing = corridor();
    existing.ends = [2, 4];
    let inputs = [existing, corridor()];
    let scene = Scene::new(&inputs, 0);
    let out = App::new().run(&scene, 64, 2);
    assert_eq!(out[0], out[1]);
    assert_eq!(out[0].batch, scene.batch);
    finished(&inputs[0], &out[0], 0);
    assert_eq!(out[0].results[1], [1, INVALID, 0]);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn reversal_on_resume_and_zero_lift_determinant() {
    let app = App::new();
    let mut tied = corridor();
    tied.points = vec![[0, 0], [10, 0], [2, 2], [8, 2], [2, -2], [8, -2]];
    // The four middle corners have only two distinct heights. The lift
    // over them is affine. Give that diagonal the smallest ID.
    tied.faces.swap(0, 1);
    tied.faces[0].rotate_left(1);
    let mut extended = corridor();
    extended.points.extend([[-1, 0], [12, 0]]); // on the line, beyond both ends
    let cases = [tied, extended, corridor()];
    let mut scene = Scene::new(&cases, 1);
    let forward = app.run(&scene, 64, 5);
    assert_eq!(
        key(edge(
            &forward[0].batch,
            forward[0].batch.layout().meshes()[0],
            0
        )),
        [3, 4]
    );
    for (m, input) in cases.iter().enumerate() {
        finished(input, &forward[4], m);
    }
    scene.batch = forward[0].batch.clone();
    scene.labels = forward[0].labels.clone();
    for req in &mut scene.requests {
        req.swap(0, 1);
    }
    let backward = app.run(&scene, 64, 4);
    assert_eq!(backward, &forward[1..]);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn invalid_bindings_and_zero_labels_are_refused() {
    let app = App::new();
    for (kind, status) in [(0, 2), (1, 3), (2, 3)] {
        let mut scene = Scene::new(&[corridor()], 4);
        match kind {
            0 => scene.requests[0][2] = 0,
            1 => {
                scene.points.pop();
            }
            _ => {
                scene.labels.pop();
            }
        }
        let results = app.run(&scene, 3, 1);
        assert_eq!(results[0].batch, scene.batch);
        assert_eq!(results[0].labels, scene.labels);
        assert_eq!(results[0].results, [[status, INVALID, 0]]);
    }
}
