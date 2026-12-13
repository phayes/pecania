//! General 3D simplification. The serial oracle has no GPU dependency.
#[path = "support/collapse_cases.rs"]
mod cases;
#[path = "support/decimate.rs"]
mod decimate;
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

#[test]
fn material_and_one_sided_uv_discontinuities_each_protect_the_fold() {
    for materials in [true, false] {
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
fn topology_alone_does_not_prevent_a_flat_right_angle_or_reversed_face() {
    for (y, z) in [(1., 0.), (1., 1.), (1.5, 0.)] {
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
                let x = v as f32;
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
