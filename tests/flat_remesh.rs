//! Independent uniform remeshing reference. These tests need no adapter.
#[path = "support/collapse_cases.rs"]
#[allow(dead_code)]
mod cases;
#[path = "support/closest.rs"]
mod closest;
#[path = "support/remesh.rs"]
mod remesh;
use mopmesh::workgroup::Counts;
use remesh::{Edits, Mesh, Reference, Stop, edge};

const ROOM: Counts = Counts {
    vertices: 256,
    edges: 768,
    faces: 512,
};

fn square() -> Mesh {
    Mesh::new(
        &[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]],
        &cases::grid(2, 2, false, false),
    )
}

#[test]
fn grow_then_retry_and_keep_the_new_diagonal_halves() {
    let mesh = square();
    let input = mesh.counts();
    let original = Reference::new(mesh.clone(), &[], &[]).unwrap();
    let need = Counts {
        vertices: 5,
        edges: 8,
        faces: 4,
    };
    // The diagonal is too long. Its halves are above the low threshold.
    for capacity in [
        input,
        Counts {
            vertices: 4,
            ..need
        },
        Counts { edges: 7, ..need },
        Counts { faces: 3, ..need },
    ] {
        let blocked = original.run(1., capacity, 8).unwrap();
        assert_eq!(blocked.stop, Stop::NeedCapacity(need));
        assert_eq!(blocked.mesh, mesh);
        assert_eq!(blocked.edits, Edits::default());
        assert_eq!(blocked.steps, 0);
        assert_eq!(blocked.before, blocked.after);
        assert_eq!(blocked.after.long, 1);
    }
    let grown = original.run(1., need, 8).unwrap();
    assert_eq!(grown, original.run(1., ROOM, 8).unwrap());
    assert_eq!(grown.stop, Stop::Stationary);
    assert_eq!(grown.mesh.counts(), need);
    assert_eq!(grown.mesh.points[&4], [0.5, 0.5, 0.]);
    assert_eq!(
        grown.edits,
        Edits {
            splits: 1,
            ..Default::default()
        }
    );
    assert_eq!(grown.after.long + grown.after.short, 0);
    assert!(grown.after.max_distance < 1e-12);
}

#[test]
fn protected_diagonal_is_a_reported_violation() {
    let mesh = square();
    let reference = Reference::new(mesh.clone(), &[], &[[3, 0]]).unwrap();
    let result = reference.run(1., ROOM, 100).unwrap();
    assert_eq!(result.mesh, mesh);
    assert_eq!(result.stop, Stop::Stationary);
    assert_eq!(result.steps, 1);
    assert_eq!(result.after.long, 1);
    assert_eq!(result.after.protected_outside, 1);
    // Position pins alone leave the diagonal eligible to split.
    let pins = Reference::new(mesh, &[0, 3], &[]).unwrap();
    assert_eq!(pins.run(1., ROOM, 1).unwrap().edits.splits, 1);
}

#[test]
fn planar_grid_keeps_the_rim_and_a_pinned_interior_vertex() {
    let mut points: Vec<_> = (0..25)
        .map(|i| [f64::from(i % 5), f64::from(i / 5), 0.])
        .collect();
    points[6] = [0.18, 0.27, 0.];
    points[13] = [2.32, 2.04, 0.];
    points[18] = [3.33, 3.26, 0.];
    let mesh = Mesh::new(&points, &cases::grid(5, 5, false, false));
    let reference = Reference::new(mesh.clone(), &[12], &[]).unwrap();
    let outcome = reference.run(1.1, ROOM, 24).unwrap();
    eprintln!(
        "plane {:?} {:?} {:?} {:?}",
        outcome.stop, outcome.edits, outcome.before, outcome.after
    );
    assert!(reference.preserved(&outcome.mesh));
    assert_eq!(outcome.mesh.points[&12], points[12]);
    assert_eq!(outcome.mesh.topology()[1..], [1, 1, 1]);
    assert!(
        outcome
            .after
            .max_distance
            .max(outcome.after.reverse_distance)
            < 1e-12
    );
    assert!((outcome.after.area - outcome.before.area).abs() < 1e-12);
    assert!(outcome.after.worst_quality > outcome.before.worst_quality);
    assert!(outcome.edits.collapses > 0);
    assert!(outcome.edits.splits > 0);
    assert!(outcome.edits.flips > 0);
    assert!(outcome.after.short + outcome.after.long < outcome.before.short + outcome.before.long);
    assert_eq!(outcome, reference.run(1.1, ROOM, 24).unwrap());
}

fn closed() -> Mesh {
    Mesh::new(
        &[
            [1.55, 0., 0.],
            [-1., 0., 0.],
            [0., 1., 0.],
            [0., -1., 0.],
            [0., 0., 1.],
            [0., 0., -1.],
        ],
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
fn closed_surface_preserves_topology_and_projects_every_new_point() {
    let original = closed();
    let reference = Reference::new(original.clone(), &[1], &[]).unwrap();
    let out = reference.run(1., ROOM, 12).unwrap();
    eprintln!(
        "closed {:?} {:?} {:?} {:?}",
        out.stop, out.edits, out.before, out.after
    );
    assert_eq!(out.mesh.topology()[1..], [1, 0, 2]);
    assert!(out.edits.splits > 0);
    assert!(out.mesh.points.len() > original.points.len());
    assert_eq!(out.mesh.points[&1], original.points[&1]);
    for &[x, y, z] in out.mesh.points.values() {
        let radius = if x >= 0. { 1.55 } else { 1. };
        assert!((x.abs() / radius + y.abs() + z.abs() - 1.).abs() < 1e-10);
    }
    // Even exact vertex projection loses a substantial part of this surface.
    assert!(out.after.max_distance > 0.3);
    assert!(out.after.reverse_distance > 0.9);
}

#[test]
fn preserve_chart_seams_and_explicit_creases() {
    let points: Vec<_> = (0..20)
        .map(|i| {
            let x = f64::from(i % 5) - 2.;
            [x, f64::from(i / 5), x.abs() * 0.6]
        })
        .collect();
    let mut fold = Mesh::new(&points, &cases::grid(5, 4, false, false));
    let ridge = [edge(2, 7), edge(7, 12), edge(12, 17)];
    let crease = Reference::new(fold.clone(), &[], &ridge).unwrap();
    for f in &mut fold.faces {
        f.chart = u32::from(f.v.iter().any(|v| v % 5 > 2));
    }
    let seam = Reference::new(fold, &[], &[]).unwrap();
    let first = crease.run(1., ROOM, 10).unwrap();
    let second = seam.run(1., ROOM, 10).unwrap();
    eprintln!(
        "fold {:?} {:?} {:?} {:?}",
        second.stop, second.edits, second.before, second.after
    );
    assert!(first.edits.splits > 0);
    assert!(crease.preserved(&first.mesh));
    assert!(seam.preserved(&second.mesh));
    assert_eq!(first.mesh.points, second.mesh.points);
    assert_eq!(first.mesh.triangles(), second.mesh.triangles());
    assert!(second.after.max_distance.max(second.after.reverse_distance) < 1e-10);
    let mut swapped = second.mesh;
    for face in &mut swapped.faces {
        face.chart ^= 1;
    }
    assert!(!seam.preserved(&swapped));
}

#[test]
fn reject_invalid_inputs_and_bound_each_run() {
    let mesh = square();
    assert!(Reference::new(mesh.clone(), &[4], &[]).is_none());
    assert!(Reference::new(mesh.clone(), &[], &[[1, 2]]).is_none());
    let mut invalid = mesh.clone();
    invalid.points.insert(0, [f64::NAN; 3]);
    assert!(Reference::new(invalid, &[], &[]).is_none());
    let reference = Reference::new(mesh.clone(), &[], &[]).unwrap();
    assert!(reference.run(1., Counts::default(), 2).is_none());
    for bad in [-1., 0., f64::INFINITY, f64::NAN] {
        assert!(reference.run(bad, ROOM, 1).is_none());
    }
    let zero = reference.run(1., ROOM, 0).unwrap();
    assert_eq!(zero.steps, 0);
    assert_eq!(zero.stop, Stop::Budget);
    assert_eq!(zero.mesh, mesh);
    let one = reference.run(1., ROOM, 1).unwrap();
    assert_eq!(one.steps, 1);
    assert_eq!(one.stop, Stop::Budget);
    assert_eq!(one.edits.splits, 1);
}

#[test]
fn checked_iterations_limit_both_sampled_errors() {
    let reference = Reference::new(closed(), &[1], &[]).unwrap();
    for tolerance in [0.01, 0.125, 0.25, 0.4] {
        let r = reference
            .run_checked(1., ROOM, 12, Some(tolerance))
            .unwrap();
        eprintln!(
            "tol {tolerance} {:?} steps {} {:?} {:?}",
            r.stop, r.steps, r.edits, r.after
        );
        assert_eq!(r.stop, Stop::Deviation);
        assert!(r.steps > 0 && r.steps < 12 && r.edits.splits > 0);
        assert!(r.after.max_distance <= tolerance && r.after.reverse_distance <= tolerance);
        let mut prefix = reference
            .run_checked(1., ROOM, r.steps, Some(tolerance))
            .unwrap();
        assert_eq!(prefix.stop, Stop::Budget);
        prefix.stop = Stop::Deviation;
        assert_eq!(r, prefix);
        if tolerance == 0.25 {
            assert!(r.after.long < r.before.long);
            assert!(r.after.reverse_distance > r.after.max_distance);
        }
    }
    for bad in [0., -0.5, f64::NAN, f64::INFINITY] {
        assert!(reference.run_checked(1., ROOM, 3, Some(bad)).is_none());
    }
}

#[test]
fn preserve_an_isolate_and_rollback_a_cancelling_normal() {
    let mut points = square().points.into_values().collect::<Vec<_>>();
    points.push([0.5, 0.5, 11.]);
    let isolated = Mesh::new(&points, &square().triangles());
    let reference = Reference::new(isolated, &[], &[]).unwrap();
    let out = reference.run(1., ROOM, 8).unwrap();
    assert_eq!(out.mesh.points[&4], points[4]);
    assert_eq!(out.edits.splits, 1);

    // A bow-tie in space, but a simplicial disk in topology. Around
    // the central point the four signed area vectors sum to zero.
    let mesh = Mesh::new(
        &[
            [0., 0., 1.],
            [-1., -1., 0.],
            [1., 1., 0.],
            [-1., 1., 0.],
            [1., -1., 0.],
            // This component's overlong diagonal splits before relaxation.
            [0., 4., 0.],
            [2., 4., 0.],
            [0., 6., 0.],
            [2., 6., 0.],
        ],
        &[
            [0, 1, 2],
            [0, 2, 3],
            [0, 3, 4],
            [0, 4, 1],
            [5, 6, 8],
            [5, 8, 7],
        ],
    );
    for offset in [0., 1e-6] {
        let mut mesh = mesh.clone();
        mesh.points.get_mut(&1).unwrap()[2] = offset;
        let r = Reference::new(mesh.clone(), &[], &[]).unwrap();
        let tight = r.run(2., mesh.counts(), 1).unwrap();
        assert!(matches!(tight.stop, Stop::NeedCapacity(_)));
        let stopped = r.run(2., ROOM, 1).unwrap();
        assert_eq!(stopped.stop, Stop::UnsafeProjection);
        assert_eq!(stopped.steps, 0);
        assert_eq!(stopped.edits, Edits::default());
        assert_eq!(stopped.mesh, mesh);
        let pinned = Reference::new(mesh, &[0], &[]).unwrap();
        assert_eq!(pinned.run(2., ROOM, 1).unwrap().edits.splits, 1);
    }
}

#[test]
fn a_rounded_midpoint_must_not_reverse_a_child() {
    // The first parent's signed doubled area is +1 in local units.
    // The nearest representable midpoint (5, 2) makes it -1 and -3.
    let s = 2f64.powi(-23);
    let base = 2f64.powi(29) + 4. * s;
    let p = |x: f64, y: f64| [base + s * x, base + s * y, 0.];
    let mesh = Mesh::new(
        &[p(0., 0.), p(10., 3.), p(3., 1.), p(5., -3.)],
        &[[0, 1, 2], [1, 0, 3]],
    );
    let reference = Reference::new(mesh.clone(), &[], &[]).unwrap();
    let outcome = reference.run(7.5 * s, ROOM, 1).unwrap();
    assert_eq!(outcome.edits.splits, 0);
    assert_eq!(outcome.mesh, mesh);
}

#[test]
fn projection_preserves_a_plane_at_the_coordinate_limit() {
    let b = 2f64.powi(30);
    let mesh = Mesh::new(
        &[[b, 0., 0.], [b, 3., 0.], [b, -1., 5.], [b, -4., -1.]],
        &[[0, 1, 2], [0, 2, 3], [0, 3, 1]],
    );
    let r = Reference::new(mesh, &[], &[])
        .unwrap()
        .run(4., ROOM, 1)
        .unwrap();
    assert_eq!(r.steps, 1);
    let [x, y, z] = r.mesh.points[&0];
    assert_eq!(x, b);
    assert!((y + 1. / 3.).abs() < 1e-14);
    assert!((z - 2. / 3.).abs() < 1e-14);
}

#[test]
fn exhausting_space_after_a_split_retains_the_accepted_prefix() {
    let r = Reference::new(closed(), &[1], &[]).unwrap();
    let one = Counts {
        vertices: 7,
        edges: 15,
        faces: 10,
    };
    let two = Counts {
        vertices: 8,
        edges: 18,
        faces: 12,
    };
    let blocked = r.run_checked(1., one, 12, Some(0.25)).unwrap();
    let mut first = r.run_checked(1., ROOM, 1, Some(0.25)).unwrap();
    assert_eq!(first.stop, Stop::Budget);
    assert_eq!(first.mesh.counts(), one);
    first.stop = Stop::NeedCapacity(two);
    assert_eq!(blocked, first);
}

#[test]
fn a_guard_blocking_smoothing_does_not_imply_convergence() {
    let mesh = closed();
    // Only the upper apex is free. Its first nonzero step cuts a corner.
    let r = Reference::new(mesh.clone(), &[0, 1, 2, 3, 5], &[]).unwrap();
    let free = r.run(1.5, ROOM, 1).unwrap();
    assert_eq!(free.edits, Edits::default());
    assert_ne!(free.mesh.points[&4], mesh.points[&4]);
    let checked = r.run_checked(1.5, ROOM, 4, Some(1e-5)).unwrap();
    assert_eq!(checked.stop, Stop::Deviation);
    assert_eq!(checked.steps, 0);
    assert_eq!(checked.mesh, mesh);
}

#[test]
fn reject_duplicate_faces_conflicting_winding_and_disjoint_fans() {
    let points: Vec<_> = closed().points.into_values().collect();
    for second in [[4, 2, 0], [0, 2, 5], [0, 3, 5]] {
        let mesh = Mesh::new(&points, &[[0, 2, 4], second]);
        assert!(Reference::new(mesh, &[], &[]).is_none());
    }
}

#[cfg(feature = "workgroup-gpu")]
#[path = "support/remesh_gpu.rs"]
mod gpu;
