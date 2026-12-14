//! Check one or several properties of arbitrary indexed meshes.
use super::{app, pairs::Shape};
use mopmesh::workgroup::{CheckResult::*, Checks as C, MeshCheckReport, gpu::Runtime};

#[test]
fn flags_are_composable() {
    let mask = C::MANIFOLD | C::CLOSED | C::SELF_INTERSECTION;
    assert_eq!(mask.bits(), 11);
    assert!(mask.contains(C::SELF_INTERSECTION | C::CLOSED));
    assert!(!mask.intersects(C::QUALITY));
    assert!(C::from_bits(128).is_none());
    assert!(MeshCheckReport::from_bytes(&[0; MeshCheckReport::BYTES]).is_none());
    assert_eq!(C::ALL, C::from_bits(127).unwrap());
}

#[test]
#[ignore = "strict Metal"]
fn independent_properties() {
    let (d, q) = app::device();
    let rt = Runtime::new(&d);
    let cube = Shape::default().block([0.; 3], [1.; 3], false);
    let mut cavity = cube.clone().block([0.25; 3], [0.75; 3], false);
    let inverted = cavity.clone();
    for tri in &mut cavity.faces[12..] {
        tri.swap(1, 2);
    }
    let disk = Shape {
        xyz: vec![
            [0., 0., 0., 1.],
            [1., 0., 0., 1.],
            [0., 1., 0., 1.],
            [1., 1., 0., 1.],
        ],
        faces: vec![[0, 1, 2], [2, 1, 3]],
    };
    let mut overlap = disk.clone();
    overlap.xyz[3] = [0.25, 0.25, 0., 1.];
    let mut unwound = disk.clone();
    unwound.faces[1].swap(0, 1);
    let mut bowtie = cube.clone().block([1.; 3], [2.; 3], false);
    bowtie.xyz.remove(8);
    for tri in &mut bowtie.faces[12..] {
        for p in tri {
            *p -= 1;
        }
    }
    let mut bad = disk.clone();
    bad.faces[1][1] = u32::MAX;
    let mut thin = disk.clone();
    thin.xyz.truncate(3);
    thin.faces.truncate(1);
    thin.xyz[2][1] = 1. / 8192.;
    let mut flat = thin.clone();
    flat.xyz[2] = [0.25, 0., 0., 1.];
    let mut invalid = thin.clone();
    invalid.xyz[2][0] = f32::NAN;
    let mut duplicate = thin.clone();
    duplicate.faces.push([2, 1, 0]);
    let mut repeated = thin.clone();
    repeated.faces[0] = [0, 0, 1];
    let mut coincident = disk.clone();
    coincident.xyz.extend([disk.xyz[1], disk.xyz[2]]);
    coincident.faces[1] = [5, 4, 3];
    let mut joined = overlap.clone();
    joined.faces.push([0, 0, 2]);
    let mut triple = disk.clone();
    triple.xyz.push([0., 0., 1., 1.]);
    triple.faces.push([1, 2, 4]);
    let mut tail = cube.clone();
    tail.xyz.extend([[-1., 0., 0., 1.], [0., -1., 0., 1.]]);
    tail.faces.push([0, 8, 9]);
    let shapes = [
        cube,
        disk,
        overlap,
        unwound,
        bowtie,
        cavity,
        inverted,
        bad,
        thin,
        flat,
        invalid,
        duplicate,
        repeated,
        coincident,
        Shape::default(),
        Shape {
            xyz: vec![[0.; 4]],
            faces: vec![],
        },
        joined,
        triple,
        tail,
        Shape {
            xyz: vec![[f32::INFINITY, 0., 1., 1.]],
            faces: vec![],
        },
    ];
    let n = shapes.len();
    let mut points = vec![[0f32; 4]; 16 * n];
    let mut faces = vec![[0u32; 3]; 24 * n];
    let mut sizes = Vec::new();
    for (m, s) in shapes.iter().enumerate() {
        points[m * 16..][..s.xyz.len()].copy_from_slice(&s.xyz);
        faces[m * 24..][..s.faces.len()].copy_from_slice(&s.faces);
        sizes.push([s.xyz.len() as u32, s.faces.len() as u32]);
    }
    let points = app::storage(&d, "indexed positions", &points);
    let faces = app::storage(&d, "indexed triangles", &faces);
    let sizes = app::storage(&d, "live counts", &sizes);
    assert!(
        rt.indexed_mesh(&points, &faces, &sizes, n as u32, 17, 24)
            .is_err()
    );
    assert!(
        rt.indexed_mesh(&points, &faces, &sizes, n as u32, 0, 24)
            .is_err()
    );
    let mesh = rt
        .indexed_mesh(&points, &faces, &sizes, n as u32, 16, 24)
        .unwrap();
    let run = |mask| {
        let pass = mesh.validate(mask).unwrap();
        let mut e = d.create_command_encoder(&Default::default());
        pass.encode(&mut e);
        let raw = app::finish(&d, &q, e, &[pass.reports()]);
        raw.as_chunks::<26>()
            .0
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let r = MeshCheckReport::from_bytes(bytemuck::cast_slice(row)).unwrap();
                assert_eq!(
                    (r.slot, r.generation, r.requested),
                    (i as u32, mesh.generation(), mask)
                );
                r
            })
            .collect::<Vec<_>>()
    };
    let r = run(C::ALL);
    assert_eq!(r[0].passed(), C::ALL, "{:?}", r[0]);
    assert_eq!(r[0].shortest_edge, Some(1.));
    assert_eq!(r[1].result(C::MANIFOLD | C::WINDING), Passed);
    assert_eq!(r[1].result(C::CLOSED), Failed);
    assert_eq!(r[1].result(C::ORIENTATION), Unresolved);
    assert_eq!(r[2].result(C::SELF_INTERSECTION), Failed);
    assert_eq!(
        (r[2].witness(C::SELF_INTERSECTION), r[2].other_face),
        (Some(0), Some(1))
    );
    assert_eq!(r[3].result(C::MANIFOLD), Passed);
    assert_eq!(r[3].result(C::WINDING), Failed);
    assert_eq!(r[4].result(C::MANIFOLD), Failed);
    assert_eq!(r[4].witness(C::MANIFOLD), Some(7));
    assert_eq!(r[4].result(C::CLOSED), Passed);
    assert_eq!(r[5].passed(), C::ALL, "{:?}", r[5]);
    assert_eq!(r[6].failed, C::ORIENTATION);
    assert_eq!(r[7].unresolved, C::ALL);
    assert_eq!(r[7].bad_face, Some(1));
    assert_eq!(r[8].result(C::NONDEGENERATE | C::SELF_INTERSECTION), Passed);
    assert_eq!(r[8].result(C::QUALITY), Failed);
    assert_eq!(r[8].violations(C::QUALITY), Some(1));
    assert_eq!(r[9].result(C::NONDEGENERATE), Failed);
    assert_eq!(r[9].result(C::SELF_INTERSECTION), Unresolved);
    assert_eq!(r[10].result(C::QUALITY), Unresolved);
    assert_eq!(r[10].result(C::MANIFOLD), Passed);
    assert_eq!(r[11].result(C::MANIFOLD), Failed);
    assert_eq!(r[11].result(C::SELF_INTERSECTION), Failed);
    assert_eq!(r[12].result(C::NONDEGENERATE), Failed);
    assert_eq!(r[12].result(C::MANIFOLD), Failed);
    assert_eq!(r[13].result(C::SELF_INTERSECTION), Failed);
    assert_eq!(r[14].issues, MeshCheckReport::EMPTY);
    assert_eq!(r[14].unresolved, C::QUALITY | C::ORIENTATION);
    assert_eq!(r[15].issues, MeshCheckReport::PREREQUISITE);
    assert_eq!(r[15].failed, C::MANIFOLD);
    assert_eq!(r[15].unresolved, C::QUALITY | C::ORIENTATION);
    assert_eq!(r[16].result(C::SELF_INTERSECTION), Failed);
    assert_eq!(r[16].result(C::NONDEGENERATE), Failed);
    assert_eq!(r[16].other_face, Some(1));
    assert_eq!(r[17].result(C::MANIFOLD), Failed);
    assert_eq!(r[17].result(C::CLOSED), Failed);
    assert_eq!(r[17].result(C::WINDING), Unresolved);
    assert_eq!(r[18].witness(C::MANIFOLD), Some(0));
    // Publication has to distinguish a failed build from an empty
    // slot. The use of unequal vertex and face strides is intentional.
    use mopmesh::workgroup::{PreparedReport, QueryStatus as Q};
    for required in [C::empty(), C::CLOSED, C::SELF_INTERSECTION, C::SOLID] {
        let plan = mesh.prepare_geometry_with_checks(required).unwrap();
        assert_eq!(plan.checks().is_none(), required == C::empty());
        let reports = plan.checks().map(|p| p.reports().clone());
        let mut e = d.create_command_encoder(&Default::default());
        let snapshot = plan.encode(&mut e);
        let mut buffers = vec![snapshot.surface().descriptors()];
        buffers.extend(reports.as_ref());
        let data = app::finish(&d, &q, e, &buffers);
        let (slots, checks) = data.split_at(16 * n);
        let states = slots
            .as_chunks::<16>()
            .0
            .iter()
            .map(|row| {
                PreparedReport::from_bytes(bytemuck::cast_slice(row))
                    .unwrap()
                    .status
            })
            .collect::<Vec<_>>();
        for (i, row) in checks.as_chunks::<26>().0.iter().enumerate() {
            let check = MeshCheckReport::from_bytes(bytemuck::cast_slice(row)).unwrap();
            assert_eq!(check.result(required), r[i].result(required));
            if check.result(required) != Passed {
                assert!(!matches!(states[i], Q::Hit | Q::Empty), "{i} {required:?}");
            }
        }
        assert_eq!(states[0], Q::Hit);
        assert_eq!(states[5], Q::Hit);
        for i in [3, 4, 7, 12] {
            assert!(!matches!(states[i], Q::Hit | Q::Empty), "{i} {required:?}");
        }
        if required == C::empty() {
            assert_eq!(states[1], Q::Hit);
            assert_eq!(states[14], Q::Empty);
            assert_eq!(states[19], Q::Resource);
        }
    }
    for check in [
        C::MANIFOLD,
        C::CLOSED,
        C::NONDEGENERATE,
        C::SELF_INTERSECTION,
        C::WINDING,
        C::ORIENTATION,
        C::QUALITY,
        C::MANIFOLD | C::CLOSED | C::SELF_INTERSECTION,
        C::empty(),
        C::SOLID,
        C::ALL,
    ] {
        let result = run(check);
        for (i, row) in result.iter().enumerate() {
            assert_eq!(
                row.result(check),
                r[i].result(check),
                "{i} {check:?} {row:?}"
            );
            for k in 0..7 {
                let flag = C::from_bits(1 << k).unwrap();
                assert_eq!(
                    row.result(flag),
                    if check.contains(flag) {
                        r[i].result(flag)
                    } else {
                        Unrequested
                    },
                    "{i} {check:?} {row:?}"
                );
            }
        }
    }
}

#[test]
#[ignore = "strict Metal"]
fn independent_visit_budgets() {
    let (d, q) = app::device();
    let rt = Runtime::new(&d);
    // The Metal runtime assigns the two apex vertices to separate lanes.
    // Apex fans of a bipyramid. Counting incidence and walking the link
    // together at n=450 would exhaust a lane before the next ring vertex.
    for n in [450u32, 520] {
        let mut faces = vec![];
        for i in 0..n {
            let (a, b) = (2 + i, 2 + (i + 1) % n);
            faces.extend([[0, a, b], [1, b, a]]);
        }
        let vertices = app::storage(
            &d,
            "unused on topology path",
            &vec![[0f32; 4]; (n + 2) as usize],
        );
        let indices = app::storage(&d, "faces", &faces);
        let sizes = app::storage(&d, "counts", &[n + 2, n * 2]);
        let mesh = rt
            .indexed_mesh(&vertices, &indices, &sizes, 1, n + 2, 2 * n)
            .unwrap();
        let edge = C::CLOSED | C::WINDING;
        for mask in [edge, edge | C::MANIFOLD] {
            let pass = mesh.validate(mask).unwrap();
            let mut e = d.create_command_encoder(&Default::default());
            pass.encode(&mut e);
            let raw = app::finish(&d, &q, e, &[pass.reports()]);
            let row = MeshCheckReport::from_bytes(bytemuck::cast_slice(&raw)).unwrap();
            if n == 450 {
                assert_eq!(row.passed(), mask, "{row:?}");
            } else {
                assert_eq!(row.unresolved, mask, "{row:?}");
                assert_eq!(row.issues, MeshCheckReport::WORK_LIMIT);
            }
        }
    }
}
