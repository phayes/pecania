//! General 3D simplification. The serial oracle has no GPU dependency.
#[path = "support/collapse_cases.rs"]
mod cases;
#[path = "support/decimate.rs"]
mod decimate;
#[path = "support/deviation.rs"]
mod deviation;
use decimate::{Stop, Surface};

fn sphere() -> Surface {
    let points = [
        [1., 0., 0.],
        [-1., 0., 0.],
        [0., 1., 0.],
        [0., -1., 0.],
        [0., 0., 1.],
        [0., 0., -1.],
    ];
    Surface::new(
        &points,
        &[
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ],
    )
}

#[test]
fn sphere_reaches_an_odd_upper_bound_and_preserves_original_plane_samples() {
    let s = sphere();
    let r = s.simplify(5, 2, 0.).unwrap();
    assert_eq!(r.stop, Stop::Reached);
    assert_eq!(r.faces.len(), 4);
    assert_eq!(r.edits.len(), 2);
    let first = r.edits[0];
    assert_eq!((first.remove, first.keep), (0, 2));
    // Two original planes miss the endpoint by 2/sqrt(3).
    assert!((first.cost - 8. / 3.).abs() < 1e-12);
    // 1→3 ties for cheapest but has an extra common neighbour.
    let second = r.edits[1];
    assert_eq!((second.remove, second.keep), (1, 4));
    assert!((second.cost - 8. / 3.).abs() < 1e-12);
    let end = s.simplify(0, 8, 0.).unwrap();
    assert_eq!(end.stop, Stop::Constrained);
    assert_eq!(end.edits, r.edits);
    assert_eq!(end.faces, r.faces);
    assert_eq!(end.owner, r.owner);
    assert_eq!(s.simplify(8, 0, 0.).unwrap().stop, Stop::Reached);
    assert_eq!(s.simplify(5, 0, 0.).unwrap().stop, Stop::Budget);
    let limited = s.simplify(5, 1, 0.).unwrap();
    assert_eq!(limited.stop, Stop::Budget);
    assert_eq!(limited.faces.len(), 6);
    assert_eq!(limited.edits, [first]);
    let mut translated = s.clone();
    for v in &mut translated.vertices {
        v.position = v.position.map(|x| (x + 1_048_576.) * 0.25);
    }
    let shifted = translated.simplify(5, 2, 0.).unwrap();
    assert_eq!(shifted.stop, r.stop);
    assert_eq!(shifted.faces, r.faces);
    assert_eq!(shifted.edits.len(), r.edits.len());
    for (a, b) in shifted.edits.iter().zip(&r.edits) {
        assert_eq!((a.remove, a.keep), (b.remove, b.keep));
        assert_eq!(a.cost * 16., b.cost);
    }
}

fn asymmetric() -> Surface {
    let mut s = sphere();
    for (v, scale) in s.vertices.iter_mut().zip([4., 1., 2., 1., 3., 2.]) {
        v.position = v.position.map(|x| x * scale);
    }
    s.vertices[3].scalar = 1.;
    s
}

#[test]
fn geometric_ranking_can_outweigh_or_yield_to_the_scalar() {
    let s = asymmetric();
    let first = |weight| s.simplify(6, 1, weight).unwrap().edits[0];
    let a = first(0.);
    // At vertex 1 the planes of [3,0,4] and [0,3,5] have normals
    // (3,-12,4) and (2,-8,-4), with residuals -15 and -10.
    assert_eq!((a.remove, a.keep), (3, 1));
    assert!((a.cost - (225. / 169. + 100. / 84.)).abs() < 1e-12);
    assert_eq!(first(0.5).remove, 3);
    let b = first(1.);
    assert_eq!((b.remove, b.keep), (1, 5));
    assert!((b.cost - (100. / 49. + 25. / 19.)).abs() < 1e-12);
}

#[test]
fn skip_cheaper_duplicate_faces_and_continue_in_another_component() {
    let oct = sphere();
    let mut points = vec![
        [0.25, 0.25, 0.25],
        [-0.25, -0.25, 0.25],
        [-0.25, 0.25, -0.25],
        [0.25, -0.25, -0.25],
    ];
    points.extend(oct.vertices.iter().map(|v| {
        let [x, y, z] = v.position;
        [x + 4., y, z]
    }));
    // Every directed tetrahedron edit costs 1/3 and would leave two
    // copies of the same triangle with opposite winding.
    let mut faces = vec![[0, 1, 2], [1, 0, 3], [2, 1, 3], [0, 2, 3]];
    faces.extend(oct.faces.values().map(|f| f.tri.map(|v| v + 4)));
    let s = Surface::new(&points, &faces);
    let r = s.simplify(10, 1, 0.).unwrap();
    assert_eq!(r.stop, Stop::Reached);
    let e = r.edits[0];
    assert_eq!((e.remove, e.keep), (4, 6));
    for id in 0..4 {
        assert_eq!(r.faces[&id], s.faces[&id]);
    }
}

#[test]
fn weights_change_the_choice_but_never_override_a_lock() {
    let mut s = sphere();
    s.vertices[0].scalar = 1.;
    let first = |s: &Surface, weight| s.simplify(6, 1, weight).unwrap().edits[0];
    assert_eq!(first(&s, 0.).remove, 0);
    assert_eq!(first(&s, 1.).remove, 1);
    s.vertices[0].pinned = true;
    assert_eq!(first(&s, 0.).remove, 1);
    for v in &mut s.vertices {
        v.pinned = true;
    }
    s.vertices[0].pinned = false;
    let edit = first(&s, 1.);
    assert_eq!((edit.remove, edit.keep), (0, 2));
    assert!((edit.cost - 11. / 3.).abs() < 1e-12);
}

#[test]
fn a_later_contraction_retains_both_original_scalar_samples() {
    let mut s = sphere();
    for (i, v) in s.vertices.iter_mut().enumerate() {
        v.pinned = i != 0 && i != 2;
        v.scalar = if i == 0 {
            0.
        } else if i == 2 {
            1.
        } else {
            4.
        };
    }
    let r = s.simplify(4, 2, 100.).unwrap();
    assert_eq!(r.stop, Stop::Reached);
    let a = r.edits[0];
    let b = r.edits[1];
    assert_eq!((a.remove, a.keep), (0, 2));
    assert_eq!(b.remove, 2);
    assert_eq!(r.owner[0], b.keep);
    assert_eq!(r.owner[2], b.keep);
    // Four original plane incidences miss by 2/sqrt(3) for a third axis.
    assert!(
        (b.cost - (100. * (16. + 9.) + 16. / 3.)).abs() < 1e-10,
        "{b:?}"
    );
}

fn folded() -> Surface {
    let points: Vec<_> = (0..5)
        .flat_map(|y| {
            (0..7).map(move |x| {
                let x = x as f32 - 3.;
                [x, y as f32, x.abs()]
            })
        })
        .collect();
    let mut s = Surface::new(&points, &cases::grid(7, 5, false, false));
    for f in s.faces.values_mut() {
        f.uv = f.tri.map(|v| [(v % 7) as f32, (v / 7) as f32]);
    }
    s
}

// This road winds across the *interior* of one material with continuous
// UVs and no geometric crease. Only the explicit pins distinguish it.
const ROAD: [u32; 5] = [8, 9, 17, 24, 25];

fn road_surface(marked: bool) -> Surface {
    let mut s = folded();
    for (id, v) in s.vertices.iter_mut().enumerate() {
        v.position[2] = 0.;
        v.pinned = marked && ROAD.contains(&(id as u32));
    }
    s
}

#[test]
fn road_vertices_and_segments_survive_while_the_rest_simplifies() {
    let free = road_surface(false);
    let marked = road_surface(true);
    for cap in [1, 2, u32::MAX] {
        let run = |s: &Surface| s.parallel(0, 20, 0., cap, false).result;
        let control = run(&free);
        assert!(ROAD.iter().all(|&v| control.owner[v as usize] != v));
        let result = run(&marked);
        assert_eq!(result.stop, Stop::Constrained);
        assert_eq!(result.faces.len(), 28);
        assert_eq!(control.faces.len(), 18);
        for &v in &ROAD {
            assert_eq!(result.owner[v as usize], v);
        }
        for &[a, b] in ROAD.array_windows() {
            assert_eq!(
                result
                    .faces
                    .values()
                    .filter(|f| f.tri.contains(&a) && f.tri.contains(&b))
                    .count(),
                2
            );
        }
        eprintln!(
            "road, cap {cap}: {} faces became {} with pins, {} without",
            marked.faces.len(),
            result.faces.len(),
            control.faces.len()
        );
    }
}

fn seamed(materials: bool) -> Surface {
    let mut s = folded();
    for face in s
        .faces
        .values_mut()
        .filter(|f| f.tri.iter().any(|v| v % 7 > 3))
    {
        if materials {
            face.material = 1;
        } else {
            for (v, uv) in face.tri.into_iter().zip(&mut face.uv) {
                // Only alternating ends disagree across the fold.
                if v % 7 == 3 && v / 7 % 2 == 0 {
                    uv[0] += 10.;
                }
            }
        }
    }
    s
}

#[test]
fn material_and_one_sided_uv_discontinuities_each_protect_the_fold() {
    for materials in [true, false] {
        let s = seamed(materials);
        let r = s.simplify(0, 64, 0.).unwrap();
        assert_eq!(r.stop, Stop::Constrained);
        assert!(!r.edits.is_empty());
        for edit in &r.edits {
            assert_ne!(edit.keep % 7, 3);
            assert_ne!(edit.remove % 7, 3);
        }
        for (v, &owner) in r.owner.iter().enumerate() {
            if matches!(v % 7, 0 | 3 | 6) || matches!(v / 7, 0 | 4) {
                assert_eq!(owner, v as u32);
            }
        }
        let mut transfers = 0;
        for (id, f) in &r.faces {
            let original = s.faces[id];
            assert_eq!(f.material, original.material);
            for (i, v) in f.tri.into_iter().enumerate() {
                assert_eq!(v, r.owner[original.tri[i] as usize]);
                if v == original.tri[i] {
                    assert_eq!(f.uv[i], original.uv[i]);
                } else {
                    assert_eq!(f.uv[i], [(v % 7) as f32, (v / 7) as f32]);
                    transfers += 1;
                }
            }
        }
        assert!(transfers > 0);
    }
}

#[test]
fn one_changed_corner_protects_the_other_end_in_both_directions() {
    let mut s = sphere();
    for v in &mut s.vertices {
        v.pinned = true;
    }
    s.vertices[2].pinned = false;
    // The triangle [0,2,4] differs only at 0. Even though 2 has a
    // single UV, it must not disappear or become a destination.
    assert_eq!(s.simplify(6, 1, 0.).unwrap().edits[0].remove, 2);
    s.faces.get_mut(&0).unwrap().uv[0][0] += 1.;
    assert_eq!(s.simplify(6, 1, 0.).unwrap().stop, Stop::Constrained);
    s.vertices[2].pinned = true;
    s.vertices[1].pinned = false;
    let edit = s.simplify(6, 1, 0.).unwrap().edits[0];
    assert_eq!((edit.remove, edit.keep), (1, 3));
}

#[test]
fn topology_alone_does_not_prevent_a_flat_thin_right_angle_or_reversed_face() {
    for (y, z) in [(1., 0.), (1. - 1. / 8192., 0.), (1., 1.), (1.5, 0.)] {
        let faces = [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5], [0, 5, 1]];
        let mut s = Surface::new(
            &[
                [0., 0., 0.],
                [1., y, z],
                [0., 1., 0.],
                [-1., 1., 0.],
                [-1., -1., 0.],
                [1., -1., 0.],
            ],
            &faces,
        );
        assert!(cases::rebuild(6, &faces, cases::signature(6, &faces), 1, 0));
        // The disallowed 0→1 would be cheapest even on the nonplanar fan.
        for v in &mut s.vertices[2..] {
            v.scalar = 1.;
        }
        let r = s.simplify(3, 1, 100.).unwrap();
        let e = r.edits[0];
        assert_eq!(e.remove, 0);
        assert_ne!(e.keep, 1);
    }
}

#[test]
fn minimum_altitude_is_strict_and_scale_independent() {
    for size in [0.25, 1., 1024.] {
        for (height, valid) in [(1. / 8192., false), (1. / 4096., false), (1. / 2048., true)] {
            let s = Surface::new(
                &[[0.; 3], [size, 0., 0.], [0.5 * size, size * height, 0.]],
                &[[0, 1, 2]],
            );
            assert_eq!(s.simplify(1, 0, 0.).is_ok(), valid);
        }
    }
}

#[test]
fn a_boundary_receiver_supplies_the_new_corner() {
    let mut s = Surface::new(
        &[
            [0., 0., 1.],
            [1., 1., 0.],
            [-1., 1., 0.],
            [-1., -1., 0.],
            [1., -1., 0.],
        ],
        &[[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]],
    );
    for f in s.faces.values_mut() {
        f.uv = f.tri.map(|v| [v as f32, 1.]);
    }
    let r = s.simplify(2, 1, 0.).unwrap();
    let e = r.edits[0];
    assert_eq!((e.remove, e.keep), (0, 1));
    assert!(e.cost > 0.);
    for f in r.faces.values() {
        assert_eq!(f.tri[0], 1);
        assert_eq!(f.uv[0], [1., 1.]);
    }
}

#[test]
fn locked_corpus_including_isolated_vertices_and_multiple_components_stays_intact() {
    for tris in cases::inputs() {
        let n = tris.iter().flatten().max().copied().unwrap_or_default() + 2;
        let points: Vec<_> = (0..n)
            .map(|v| {
                // Keep the moment curve in [0,1] on all axes. Unscaled
                // cubic growth would make the high-index faces too thin.
                let x = v as f32 / n as f32;
                [x, x * x, x * x * x]
            })
            .collect();
        let mut s = Surface::new(&points, &tris);
        for v in &mut s.vertices {
            v.pinned = true;
        }
        let r = s.simplify(0, 1, 0.).unwrap();
        assert_eq!(
            r.stop,
            if tris.is_empty() {
                Stop::Reached
            } else {
                Stop::Constrained
            }
        );
        assert!(r.edits.is_empty());
        assert_eq!(r.owner, (0..n).collect::<Vec<_>>());
        assert_eq!(r.faces, s.faces);
    }
}

#[test]
fn reject_invalid_inputs_even_when_already_at_target() {
    let mut s = sphere();
    for w in [-1., f32::NAN, f32::INFINITY] {
        assert!(s.simplify(8, 0, w).is_err());
    }
    s.vertices[0].position[0] = f32::INFINITY;
    assert!(s.simplify(8, 0, 0.).is_err());
    let mut s = sphere();
    s.faces.get_mut(&0).unwrap().tri[2] = 6;
    assert_eq!(s.simplify(8, 0, 0.).unwrap_err(), "invalid topology");
    let mut s = sphere();
    s.vertices[0].scalar = f32::NAN;
    assert!(s.simplify(8, 0, 0.).is_err());
    let mut s = sphere();
    s.faces.get_mut(&0).unwrap().uv[0][1] = f32::INFINITY;
    assert!(s.simplify(8, 0, 0.).is_err());
    let mut s = sphere();
    s.vertices[0].position = s.vertices[2].position;
    assert_eq!(s.simplify(8, 0, 0.).unwrap_err(), "degenerate face");
    let s = Surface::new(
        &[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
        &[[0, 1, 2], [1, 0, 2]],
    );
    assert_eq!(s.simplify(8, 0, 0.).unwrap_err(), "invalid topology");
}

#[path = "support/classify.rs"]
mod classify;
#[path = "support/device.rs"]
mod device;

#[test]
#[ignore = "requires a GPU adapter"]
fn endpoint_factors_track_direct_distances_after_repeated_merges() {
    let mut trials = vec![];
    for mut s in [sphere(), asymmetric(), folded()] {
        for (i, v) in s.vertices.iter_mut().enumerate() {
            v.scalar += i as f32 * 0.25;
        }
        let r = s.simplify(0, 64, 0.5).unwrap();
        for count in 0..=r.edits.len() {
            let edits: Vec<_> = r.edits[..count]
                .iter()
                .map(|e| (e.remove, e.keep))
                .collect();
            let mut shifted = s.clone();
            for v in &mut shifted.vertices {
                v.position = v.position.map(|x| 262144. + x);
                v.scalar += 262144.;
            }
            let mut large = s.clone();
            for v in &mut large.vertices {
                v.position = v.position.map(|x| 536870912. + x * 1024.);
                v.scalar = 536870912. + v.scalar * 1024.;
            }
            trials.push((s.clone(), edits.clone()));
            trials.push((shifted, edits.clone()));
            trials.push((large, edits));
        }
    }
    // Exercise numeric accumulation independently of edge legality.
    // Each corner has arbitrary 3D incident planes. Include removal of
    // an already merged cluster into another nontrivial cluster.
    for seed in 0..12 {
        let mut s = folded();
        let scale = 2f32.powi(4 * (seed - 6));
        for (i, v) in s.vertices.iter_mut().enumerate() {
            let k = i as i32 + 7 * seed;
            v.position[2] += ((k * k * 17 + 13 * k + 19) % 37) as f32 / 16.;
            v.position = v.position.map(|x| x * scale);
            v.scalar = (((k * 13 + 11) % 31) as f32 - 15.) * scale;
        }
        let mut pairs: Vec<_> = (0..30).map(|i| (i, i + 1)).collect();
        pairs.extend([(31, 32), (32, 33)]);
        trials.push((s.clone(), pairs.clone()));
        // Merge the 31- and 3-member clusters in both directions, with
        // different local origins. Vertex 34 stays live for a fresh score.
        let shift = scale * 32768f32.min(268435456. / scale);
        for v in &mut s.vertices {
            v.position = v.position.map(|x| x + shift);
            v.scalar -= shift;
        }
        for last in [(30, 33), (33, 30)] {
            let mut joined = pairs.clone();
            joined.push(last);
            trials.push((s.clone(), joined));
        }
    }
    let mut input = vec![[0; 4]; 2 * trials.len()];
    let mut reference = vec![];
    for (mesh, (s, edits)) in trials.iter().enumerate() {
        let n = s.vertices.len() as u32;
        assert!(n <= 64);
        input[mesh * 2] = [
            input.len() as u32,
            n,
            s.faces.len() as u32,
            edits.len() as u32,
        ];
        input.extend(s.vertices.iter().map(|v| {
            let [x, y, z] = v.position;
            [x, y, z, v.scalar].map(f32::to_bits)
        }));
        input.extend(s.faces.values().map(|f| {
            let [a, b, c] = f.tri;
            [a, b, c, 0]
        }));
        let mut owner: Vec<_> = (0..n).collect();
        for &(remove, keep) in edits {
            input.push([remove, keep, 0, 0]);
            for v in &mut owner {
                if *v == remove {
                    *v = keep;
                }
            }
        }
        let start = reference.len();
        let live = || (0..n).filter(|&v| owner[v as usize] == v);
        for remove in live() {
            for keep in live().filter(|&v| v != remove) {
                let member = |v: u32| [remove, keep].contains(&owner[v as usize]);
                let vertices = (0..n).filter(|&v| member(v)).count() as u32;
                let planes = s
                    .faces
                    .values()
                    .flat_map(|f| f.tri)
                    .filter(|&v| member(v))
                    .count() as u32;
                for weight in [0., 0.25, 64.0f32] {
                    input.push([remove, keep, weight.to_bits(), 0]);
                    let cost = s.cost(&owner, keep, remove, weight.into());
                    reference.push((mesh, remove, keep, weight, cost, vertices, planes));
                }
            }
        }
        input[mesh * 2 + 1] = [start as u32, (reference.len() - start) as u32, 0, 0];
    }
    let result = classify::run_sized::<4>(
        "flat_endpoint",
        &input,
        reference.len(),
        trials.len() as u32,
        false,
    );
    assert_eq!(reference.len(), result.len());
    let mut worst = 0.0f64;
    for (case, [before, after, vertices, planes]) in reference.iter().zip(result) {
        let &(mesh, _, _, _, expected, nv, np) = case;
        assert_eq!((vertices, planes), (nv, np), "{case:?}");
        let span = trials[mesh]
            .0
            .vertices
            .iter()
            .flat_map(|v| {
                v.position
                    .iter()
                    .zip(trials[mesh].0.vertices[0].position)
                    .map(|(&x, y)| f64::from(x) - f64::from(y))
            })
            .map(f64::abs)
            .fold(0., f64::max);
        for bits in [before, after] {
            let actual = f64::from(f32::from_bits(bits));
            assert!(actual >= 0. && actual.is_finite(), "{case:?}: {actual}");
            let error = (actual - expected).abs();
            // Squaring near-zero residuals leaves an absolute noise floor.
            let limit = 0.00001 * expected + 1e-10 * span * span * f64::from(np);
            assert!(
                error <= limit,
                "{case:?}: actual {actual}, error {error} > {limit}"
            );
            if expected > 1e-5 * span * span {
                worst = worst.max(error / expected);
            }
        }
    }
    eprintln!(
        "{} directed scores in {} snapshots, max relative error above the floor {worst:e}",
        reference.len(),
        trials.len()
    );
}

#[cfg(feature = "workgroup-gpu")]
#[path = "support/greedy.rs"]
mod greedy;

// Four disjoint surfaces guarantee a wide first round. The caps and
// odd target must select a prefix of the ordered winners.
fn disconnected() -> Surface {
    let s = asymmetric();
    let mut points = vec![];
    let mut triangles = vec![];
    for i in 0..4u32 {
        let scale = [3., 1., 4., 2.][i as usize];
        points.extend(s.vertices.iter().map(|v| {
            let [x, y, z] = v.position;
            [x * scale + 50. * (i as f32), y * scale, z * scale]
        }));
        triangles.extend(s.faces.values().map(|f| f.tri.map(|v| v + 6 * i)));
    }
    let mut model = Surface::new(&points, &triangles);
    for (i, v) in model.vertices.iter_mut().enumerate() {
        v.scalar = i as f32 * 0.125;
    }
    for face in model.faces.values_mut() {
        face.material = face.tri[0] / 6;
        face.uv = face.tri.map(|id| [id as f32, 1.0 + id as f32 * 0.25]);
    }
    model
}

#[test]
fn parallel_claims_respect_both_caps_and_an_odd_target() {
    let s = disconnected();
    let rounds = s.parallel(16, 8, 0.125, u32::MAX, false);
    assert_eq!(rounds.result.stop, Stop::Reached);
    assert_eq!(rounds.revisions, [1, 1, 1, 1, 2, 2, 2, 2]);
    assert!(rounds.offered >= rounds.won);
    assert_eq!(rounds.won, 8);
    for (goal, limit, cap, k) in [(31, 8, 4, 1usize), (0, 3, 4, 3), (0, 8, 2, 2)] {
        let early = s.parallel(goal, limit, 0.125, cap, true);
        assert_eq!(early.result.edits, rounds.result.edits[..k]);
        assert_eq!(early.result.faces.len(), 32 - 2 * k);
    }
}
