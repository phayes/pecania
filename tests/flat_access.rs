//! Checked, public CPU access without a wgpu dependency.
use mopmesh::{
    ElementKind,
    workgroup::{AccessError, Batch, BatchLayout, Counts, DESC_WORDS, HEADER_WORDS, MeshInput},
};

const FACES: [[u32; 3]; 2] = [[0, 1, 2], [0, 2, 3]];
const SPARE: Counts = Counts {
    vertices: 2,
    edges: 3,
    faces: 2,
};

#[test]
fn live_ids_exclude_spares_and_keep_corner_order() {
    let empty = MeshInput::new(0, &[]).with_spare(SPARE);
    let mut rotated = FACES;
    for _ in 0..3 {
        for _ in 0..3 {
            let batch =
                Batch::build(&[empty, MeshInput::new(5, &rotated).with_spare(SPARE)]).unwrap();
            let mesh = batch.mesh(1).unwrap();
            assert_eq!(mesh.edges().len(), 5);
            for (e, &[a, b]) in mesh.edges().iter().enumerate() {
                assert_eq!(mesh.edge_between(a, b).unwrap(), e as u32);
                assert_eq!(mesh.edge_between(b, a).unwrap(), e as u32);
            }
            for (f, face) in rotated.iter().enumerate() {
                assert_eq!(&mesh.face_vertices(f as u32).unwrap(), face);
                let sides = mesh.face_edges(f as u32).unwrap();
                for i in 0..3 {
                    assert_eq!(
                        sides[i],
                        mesh.edge_between(face[i], face[(i + 1) % 3]).unwrap()
                    );
                }
            }
            for (a, b) in [(1, 3), (1, 4), (0, 0)] {
                assert_eq!(
                    mesh.edge_between(a, b),
                    Err(AccessError::NoEdge { mesh: 1, a, b })
                );
            }
            assert_eq!(
                mesh.edge_between(0, 5),
                Err(AccessError::ElementOutOfRange {
                    mesh: 1,
                    kind: ElementKind::Vertex,
                    id: 5,
                    limit: 5,
                })
            );
            assert!(mesh.face_vertices(2).is_err());
            assert!(batch.mesh(0).unwrap().edges().is_empty());
            assert!(batch.mesh(0).unwrap().face_vertices(0).is_err());
            assert!(matches!(
                batch.mesh(usize::MAX),
                Err(AccessError::MeshOutOfRange { .. })
            ));
            rotated[1].rotate_left(1);
        }
        rotated[0].rotate_left(1);
    }
}

#[test]
fn attribute_arrays_outlive_the_plan_and_preserve_capacity_boundaries() {
    let quad = MeshInput::new(4, &FACES);
    let plan = Batch::plan(&[quad.with_spare(SPARE), quad]).unwrap();
    let mut labels = plan.layout().vertex_values(String::from("unset")).unwrap();
    let mut flags = plan.layout().edge_values(0u32).unwrap();
    let mut material = plan.layout().face_values(0u8).unwrap();
    let mut uv = plan.layout().corner_values([0i32; 2]).unwrap();
    let cpu = plan.build().unwrap();
    let layout = cpu.layout();
    let d = layout.meshes()[1];
    let e = cpu.mesh(1).unwrap().edge_between(0, 2).unwrap();
    flags.set(1, e, 7).unwrap();
    assert_eq!(*flags.get(0, e).unwrap(), 0);
    assert_eq!(flags.as_slice()[(d.edge_base + e) as usize], 7);
    assert_eq!(layout.edge_row(1, e).unwrap(), (d.edge_base + e) as usize);
    labels.set(1, 0, "second".to_string()).unwrap();
    material.set(1, 0, 3).unwrap();
    uv.set_face(1, 0, [[2, 0], [1, 1], [4, 2]]).unwrap();
    uv.set(1, 1, 1, [9, 8]).unwrap();
    assert_eq!(uv.get(1, 1, 1).unwrap(), &[9, 8]);
    assert_eq!(uv.as_slice()[layout.corner_row(1, 1, 1).unwrap()], [9, 8]);
    layout
        .check_attributes(&[
            labels.binding(),
            flags.binding(),
            material.binding(),
            uv.binding(),
        ])
        .unwrap();

    // Initialize the last spare rows. An off-by-one would overwrite mesh 1.
    labels.set(0, 5, "spare".to_string()).unwrap();
    flags.set(0, 7, 58).unwrap();
    material.set(0, 3, 27).unwrap();
    uv.set(0, 3, 2, [1, 2]).unwrap();
    assert!(labels.set(0, 6, String::new()).is_err());
    assert!(flags.set(0, 8, 99).is_err());
    assert!(material.set(0, 4, 99).is_err());
    assert!(uv.set_face(0, 4, [[42, 42]; 3]).is_err());
    assert!(uv.set(0, 3, 3, [42, 42]).is_err());
    assert!(uv.get(1, 0, u32::MAX).is_err());
    assert!(layout.corner_row(1, 2, 0).is_err());
    assert!(layout.vertex_row(usize::MAX, 0).is_err());
    assert!(layout.edge_row(0, u32::MAX).is_err());
    assert!(layout.face_row(1, 2).is_err());
    assert_eq!(labels.get(1, 0).unwrap(), "second");
    assert_eq!(*flags.get(1, 0).unwrap(), 0);
    assert_eq!(*material.get(1, 0).unwrap(), 3);
    assert_eq!(&uv.as_slice()[11..15], &[[1, 2], [2, 0], [1, 1], [4, 2]]);
    let grown = layout
        .grow_to(&[
            Counts {
                vertices: 9,
                edges: 9,
                faces: 9,
            },
            Counts {
                vertices: 4,
                edges: 5,
                faces: 2,
            },
        ])
        .unwrap();
    assert_eq!(grown.vertex_row(1, 0).unwrap(), 9);
    assert_eq!(layout.vertex_row(1, 0).unwrap(), 6);
    assert_eq!(labels.into_vec()[6], "second");
    assert_eq!(uv.into_vec().len(), 18);
}

#[test]
fn imported_attribute_bases_can_have_gaps_and_different_orders() {
    let quad = MeshInput::new(4, &FACES);
    let mut words = Batch::build(&[quad, quad, MeshInput::new(0, &[])])
        .unwrap()
        .into_words();
    for (m, bases) in [[17, 2, 12], [2, 14, 6], [u32::MAX; 3]]
        .into_iter()
        .enumerate()
    {
        let at = HEADER_WORDS + DESC_WORDS * m + 9;
        words[at..at + 3].copy_from_slice(&bases);
    }
    let batch = Batch::from_words(words).unwrap();
    let layout = batch.layout();
    let mut marks = batch.constraints().unwrap();
    marks.protect_face(0, 0).unwrap();
    assert_eq!(&marks.pinned_vertices().as_slice()[17..], &[1, 1, 1, 0]);
    assert_eq!(marks.protected_faces().as_slice()[12], 1);
    for e in batch.mesh(0).unwrap().face_edges(0).unwrap() {
        assert_eq!(marks.protected_edges().as_slice()[2 + e as usize], 1);
    }
    assert!(marks.protect_polyline(2, &[0, 1]).is_err());
    let mut v = layout.vertex_values(0).unwrap();
    let mut e = layout.edge_values(0).unwrap();
    let mut f = layout.face_values(0).unwrap();
    let mut c = layout.corner_values(0).unwrap();
    assert_eq!(
        [
            v.as_slice().len(),
            e.as_slice().len(),
            f.as_slice().len(),
            c.as_slice().len()
        ],
        [21, 19, 14, 42]
    );
    for m in 0..2 {
        let diagonal = batch.mesh(m).unwrap().edge_between(2, 0).unwrap();
        v.set(m, 1, 1 + m).unwrap();
        e.set(m, diagonal, 1 + m).unwrap();
        f.set(m, 1, 1 + m).unwrap();
        c.set(m, 1, 2, 1 + m).unwrap();
    }
    for (values, i, j) in [
        (v.as_slice(), 18, 3),
        (e.as_slice(), 4, 16),
        (f.as_slice(), 13, 7),
        (c.as_slice(), 41, 23),
    ] {
        let mut expected = vec![0; values.len()];
        expected[i] = 1;
        expected[j] = 2;
        assert_eq!(values, expected);
    }
    assert!(c.set(2, 0, 0, 3).is_err());
    assert!(e.set(2, 0, 3).is_err());
    assert!(e.mesh_mut(2).unwrap().is_empty());
    assert!(c.mesh(2).unwrap().is_empty());
    assert!(v.mesh_mut(3).is_err());
    c.mesh_mut(0).unwrap()[1] = [4, 5, 6];
    assert_eq!(&c.mesh(0).unwrap()[1], &[4, 5, 6]);
    assert_eq!(&c.as_slice()[39..42], &[4, 5, 6]);
    assert_eq!(c.get(1, 1, 2).unwrap(), &2);
}

#[test]
fn corner_overflow_is_rejected_before_allocation() {
    let mut words = Batch::build(&[MeshInput::new(4, &FACES)])
        .unwrap()
        .into_words();
    words[HEADER_WORDS + 11] = u32::MAX / 3;
    let batch = Batch::from_words(words).unwrap();
    let layout = batch.layout();
    assert_eq!(layout.face_row(0, 0).unwrap(), (u32::MAX / 3) as usize);
    assert!(matches!(
        layout.corner_row(0, 0, 0),
        Err(AccessError::TooManyCorners { .. })
    ));
    assert!(matches!(
        layout.corner_values(0u32),
        Err(AccessError::TooManyCorners { .. })
    ));

    let empty = BatchLayout::empty(&[]).unwrap();
    assert!(empty.vertex_values(0u8).unwrap().as_slice().is_empty());
    assert!(empty.corner_values(0u8).unwrap().as_slice().is_empty());
    assert!(empty.corner_row(0, 0, 0).is_err());
    empty
        .check_attributes(&[empty.corner_values(0u8).unwrap().binding()])
        .unwrap();
}

#[test]
fn same_length_can_hide_swapped_meshes() {
    let quad = MeshInput::new(4, &FACES);
    let empty = MeshInput::new(0, &[]);
    let batch = Batch::build(&[quad, empty, quad]).unwrap();
    let layout = batch.layout();
    let mut flags = layout.edge_values(0u32).unwrap();
    flags.mesh_mut(2).unwrap().fill(1);
    let uv = layout.corner_values([0u32; 2]).unwrap();
    assert_eq!(flags.as_slice_for(layout).unwrap(), flags.as_slice());
    let mut words = batch.words().to_vec();
    let a = HEADER_WORDS;
    let b = a + 2 * DESC_WORDS;
    words.swap(a + 10, b + 10);
    words[a + DESC_WORDS + 11] = u32::MAX;
    words[b + 12] = 9; // revision
    let swapped = BatchLayout::from_words(&words).unwrap();
    swapped
        .check_attributes(&[flags.binding(), uv.binding()])
        .unwrap();
    assert_eq!(
        flags.as_slice_for(&swapped),
        Err(AccessError::IncompatibleLayout {
            mesh: 0,
            kind: ElementKind::Edge,
        })
    );
    // Unrelated bases, revisions and unused zero-capacity bases are immaterial.
    assert!(uv.as_slice_for(&swapped).is_ok());
    words.swap(a + 11, b + 11);
    let swapped = BatchLayout::from_words(&words).unwrap();
    assert!(uv.as_slice_for(&swapped).is_err());
    let shorter = Batch::build(&[quad, empty]).unwrap();
    assert_eq!(
        flags.as_slice_for(shorter.layout()),
        Err(AccessError::IncompatibleLayout {
            mesh: 2,
            kind: ElementKind::Edge,
        })
    );
}

#[test]
fn imported_edge_order_need_not_follow_face_order() {
    let batch = Batch::build(&[MeshInput::new(4, &FACES)]).unwrap();
    let d = batch.layout().meshes()[0];
    let mut words = batch.into_words();
    // Swap the first edge and the diagonal, including every oriented reference.
    for start in [d.ev, d.ef] {
        let start = start as usize;
        words.swap(start, start + 4);
        words.swap(start + 1, start + 5);
    }
    for (start, count) in [(d.fe, 3 * d.face_count), (d.ve, d.vertex_count)] {
        for word in &mut words[start as usize..][..count as usize] {
            if matches!(*word >> 1, 0 | 2) {
                *word ^= 4;
            }
        }
    }
    let imported = Batch::from_words(words).unwrap();
    let mesh = imported.mesh(0).unwrap();
    assert_eq!(mesh.edge_between(0, 2).unwrap(), 0);
    assert_eq!(mesh.edge_between(0, 1).unwrap(), 2);
    let mut marks = imported.constraints().unwrap();
    marks.protect_polyline(0, &[2, 0, 1]).unwrap();
    assert_eq!(marks.protected_edges().as_slice(), &[1, 0, 1, 0, 0]);
    assert_eq!(mesh.face_vertices(0).unwrap(), FACES[0]);
    assert_eq!(mesh.face_vertices(1).unwrap(), FACES[1]);
}

#[test]
fn protection_marks_only_live_rows_and_validates_the_entire_path_first() {
    let quad = MeshInput::new(5, &FACES).with_spare(SPARE);
    let batch = Batch::build(&[quad, quad]).unwrap();
    let mut marks = batch.constraints().unwrap();
    let view = batch.mesh(1).unwrap();
    let edge = |a, b| view.edge_between(a, b).unwrap();
    marks.pin_vertex(1, 4).unwrap(); // isolated
    marks.protect_edge(1, edge(0, 3)).unwrap();
    assert!(matches!(
        marks.pin_vertex(2, 0),
        Err(AccessError::MeshOutOfRange { mesh: 2 })
    ));
    assert!(marks.pin_vertex(1, 5).is_err());
    assert!(marks.protect_edge(1, 5).is_err());
    assert!(marks.protect_face(1, 2).is_err());
    for path in [&[][..], &[0]] {
        assert_eq!(
            marks.protect_polyline(1, path),
            Err(AccessError::PolylineTooShort {
                mesh: 1,
                vertices: path.len()
            })
        );
    }
    for path in [&[0, 1, 3][..], &[1, 3]] {
        assert_eq!(
            marks.protect_polyline(1, path),
            Err(AccessError::NoEdge {
                mesh: 1,
                a: 1,
                b: 3
            })
        );
    }
    assert_eq!(
        marks.protect_polyline(1, &[3, 2, 2]),
        Err(AccessError::NoEdge {
            mesh: 1,
            a: 2,
            b: 2
        })
    );
    assert!(marks.protect_polyline(1, &[2, 1, 5]).is_err());
    assert_eq!(
        marks.pinned_vertices().mesh(1).unwrap(),
        &[1, 0, 0, 1, 1, 0, 0]
    );
    let mut edges = [0; 8];
    edges[edge(0, 3) as usize] = 1;
    assert_eq!(marks.protected_edges().mesh(1).unwrap(), &edges);
    assert_eq!(marks.protected_faces().mesh(1).unwrap(), &[0; 4]);

    // A closed loop in reverse winding, an overlapping segment and a retrace.
    marks.protect_polyline(1, &[0, 2, 1, 0]).unwrap();
    marks.protect_polyline(1, &[1, 2]).unwrap();
    marks.protect_polyline(1, &[0, 1, 0]).unwrap();
    assert_eq!(
        marks.pinned_vertices().mesh(1).unwrap(),
        &[1, 1, 1, 1, 1, 0, 0]
    );
    for e in [edge(2, 0), edge(1, 2), edge(0, 1)] {
        edges[e as usize] = 1;
    }
    assert_eq!(marks.protected_edges().mesh(1).unwrap(), &edges);
    assert_eq!(marks.protected_faces().mesh(1).unwrap(), &[0; 4]);
    assert_eq!(marks.pinned_vertices().mesh(0).unwrap(), &[0; 7]);
    assert_eq!(marks.protected_edges().mesh(0).unwrap(), &[0; 8]);

    marks.protect_face(0, 1).unwrap();
    assert_eq!(marks.protected_faces().mesh(0).unwrap(), &[0, 1, 0, 0]);
    assert_eq!(
        marks.pinned_vertices().mesh(0).unwrap(),
        &[1, 0, 1, 1, 0, 0, 0]
    );
    let mut sides = [0; 8];
    for e in [edge(0, 2), edge(2, 3), edge(3, 0)] {
        sides[e as usize] = 1;
    }
    assert_eq!(marks.protected_edges().mesh(0).unwrap(), &sides);
    assert_eq!(marks.protected_edges().mesh(1).unwrap(), &edges);
}
