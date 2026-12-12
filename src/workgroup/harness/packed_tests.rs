//! Independent examples for the CPU and GPU validators. Deliberately
//! change only the buffer, leaving the builder's descriptor cache stale.
use super::layout::{
    DESC_WORDS, FlatBatch, HEADER_WORDS, INVALID, LayoutError, MeshDesc, MeshInput,
};
use super::packed::{AttributeBinding, FaultKind, ValidationError, validate_packed};
use super::tests::{build, mixed};
use crate::ElementKind;

fn validate(batch: &FlatBatch) -> Result<Vec<MeshDesc>, ValidationError> {
    validate_packed(&batch.words, batch.claim_words, batch.edit_words, &[])
}

pub(super) fn samples() -> FlatBatch {
    let mut b = FlatBatch::build(&[
        MeshInput::new(&[], &[]),
        MeshInput {
            positions: &[[0.; 3]; 4],
            triangles: &[[0, 1, 2]],
            spare: [2, 3, 3],
        },
        MeshInput {
            spare: [0, 0, 2],
            ..MeshInput::new(&[[0.; 3]; 6], &[[0, 1, 2], [3, 4, 5]])
        },
        MeshInput::new(&[[0.; 3]; 3], &[[0, 1, 2], [1, 0, 2]]),
    ])
    .unwrap();
    let d = b.descs[1];
    for (start, used, size) in [(d.ev, 6, 12), (d.fe, 3, 12), (d.ef, 6, 12), (d.ve, 4, 6)] {
        b.words[(start + used) as usize..(start + size) as usize].fill(0xdead_beef);
    }
    b.words.extend([1, 2, 3]); // extra binding space after total_words
    b
}

pub(super) struct Fault {
    pub name: &'static str,
    pub mesh: usize,
    pub kind: FaultKind,
    pub element: u32,
    pub words: Vec<u32>,
}

pub(super) fn faults() -> Vec<Fault> {
    use FaultKind::*;
    let b = samples();
    let d = b.descs[1];
    let mut cases = vec![];
    for (name, offset, value, kind, element) in [
        ("EV past count", d.ev + 3, d.vertex_count, EdgeVertex, 1),
        ("EV missing", d.ev, INVALID, EdgeVertex, 0),
        ("FE past count", d.fe + 2, 2 * d.edge_count, FaceEdge, 0),
        ("FE missing", d.fe, INVALID, FaceEdge, 0),
        ("EF past count", d.ef + 4, d.face_count, EdgeFace, 2),
        ("inverted corner", d.fe, 1, FaceCycle, 0),
        ("self edge", d.ev, 1, FaceCycle, 0),
        ("missing side", d.ef + 2, INVALID, FaceBacklink, 0),
        ("extra side", d.ef + 3, 0, EdgeBacklink, 1),
        ("missing VE", d.ve + 2, INVALID, VertexEdge, 2),
        ("wrong end", d.ve + 1, 3, VertexEdge, 1),
        ("VE past count", d.ve, 2 * d.edge_count, VertexEdge, 0),
        ("incoming boundary", d.ve, 5, VertexEdge, 0),
        ("isolated VE", d.ve + 3, 1, VertexEdge, 3),
    ] {
        let mut words = b.words.clone();
        words[offset as usize] = value;
        cases.push(Fault {
            name,
            mesh: 1,
            kind,
            element,
            words,
        });
    }

    let desc = HEADER_WORDS + DESC_WORDS;
    let mut words = b.words.clone();
    words[desc + 4] = 4;
    words[d.ev as usize + 6..][..2].copy_from_slice(&[2, 3]);
    words[d.ef as usize + 6..][..2].fill(INVALID);
    cases.push(Fault {
        name: "orphan edge",
        mesh: 1,
        kind: EdgeBacklink,
        element: 3,
        words,
    });

    // Two open fans touch only at their common vertex. Both have legal
    // boundary starts, but neither walk covers all four incident edges.
    let mut words = b.words.clone();
    let separate = b.descs[2];
    for v in &mut words[separate.ev as usize..][..12] {
        if *v == 3 {
            *v = 0;
        }
    }
    words[separate.ve as usize + 3] = INVALID;
    let pinch = |name, words| Fault {
        name,
        mesh: 2,
        kind: VertexFan,
        element: 0,
        words,
    };
    cases.push(pinch("pinched boundary", words.clone()));
    // Close first the second triangle, then both, with reverse faces.
    // A walk can now close cleanly without visiting the other fan.
    for (f, corners, name) in [
        (2, [11, 9, 7], "open and closed fans"),
        (3, [5, 3, 1], "two closed fans"),
    ] {
        words[HEADER_WORDS + 2 * DESC_WORDS + 5] = f + 1;
        words[(separate.fe + 3 * f) as usize..][..3].copy_from_slice(&corners);
        for word in corners {
            words[(separate.ef + word) as usize] = f;
        }
        cases.push(pinch(name, words.clone()));
    }

    // A closed four-face surface with consistent links and one fan at
    // each vertex. Only edges 0 and 3 violate the unique-pair rule.
    let mut words = b.words.clone();
    words[desc + 4] = 6;
    words[desc + 5] = 4;
    words[d.ev as usize..][..12].copy_from_slice(&[0, 1, 1, 2, 2, 0, 0, 1, 1, 3, 3, 0]);
    words[d.fe as usize..][..12].copy_from_slice(&[0, 2, 4, 7, 5, 3, 6, 8, 10, 1, 11, 9]);
    words[d.ef as usize..][..12].copy_from_slice(&[0, 3, 0, 1, 0, 1, 2, 1, 2, 3, 2, 3]);
    words[d.ve as usize..][..4].copy_from_slice(&[0, 1, 4, 10]);
    cases.push(Fault {
        name: "parallel edges",
        mesh: 1,
        kind: DuplicateEdge,
        element: 3,
        words,
    });
    cases
}

#[test]
fn packed_validates_empty_padded_spare_and_mixed_surfaces() {
    for b in [build(&[]), samples(), build(&mixed())] {
        assert_eq!(validate(&b).unwrap(), b.descs);
    }
}

#[test]
fn packed_reports_each_invariant_from_the_words() {
    let mut b = samples();
    for Fault {
        name,
        mesh,
        kind,
        element,
        words,
    } in faults()
    {
        b.words = words;
        assert_eq!(
            validate(&b),
            Err(ValidationError::Topology {
                mesh,
                kind,
                element
            }),
            "{name}"
        );
    }
}

#[test]
fn packed_chooses_layout_then_mesh_then_kind_then_lowest_id() {
    let mut b = samples();
    let d = b.descs[2];
    b.words[d.ev as usize + 8] = INVALID;
    b.words[d.ev as usize + 3] = INVALID;
    b.words[d.fe as usize] = INVALID;
    let expected = |mesh, kind, element| {
        Err(ValidationError::Topology {
            mesh,
            kind,
            element,
        })
    };
    assert_eq!(validate(&b), expected(2, FaultKind::EdgeVertex, 1));
    b.words[b.descs[1].ve as usize + 2] = INVALID;
    assert_eq!(validate(&b), expected(1, FaultKind::VertexEdge, 2));
    b.words[HEADER_WORDS + 3 * DESC_WORDS] = INVALID;
    assert!(matches!(
        validate(&b),
        Err(ValidationError::Layout(LayoutError::BadDescriptor {
            mesh: 3,
            ..
        }))
    ));
}

#[test]
fn packed_checks_each_attribute_binding_at_capacity_and_scaled_stride() {
    let mut b = samples();
    let d = b.descs[3];
    let check = |b: &FlatBatch, attrs: &[AttributeBinding]| {
        validate_packed(&b.words, b.claim_words, b.edit_words, attrs)
    };
    let mut attrs = [
        AttributeBinding {
            kind: ElementKind::Vertex,
            len: d.vertex_base + d.vertex_capacity,
            stride: 1,
        },
        AttributeBinding {
            kind: ElementKind::Edge,
            len: d.edge_base + d.edge_capacity,
            stride: 1,
        },
        AttributeBinding {
            kind: ElementKind::Face,
            len: 3 * (d.face_base + d.face_capacity),
            stride: 3,
        },
    ];
    assert_eq!(check(&b, &attrs).unwrap(), b.descs);
    let expected = |mesh, binding| {
        Err(ValidationError::Layout(LayoutError::AttributeRange {
            mesh,
            binding,
        }))
    };
    for i in 0..attrs.len() {
        attrs[i].len -= 1;
        assert_eq!(check(&b, &attrs), expected(3, i));
        attrs[i].len += 1;
    }
    let zero_stride = AttributeBinding {
        stride: 0,
        ..attrs[1]
    };
    for batch in [&b, &build(&[])] {
        assert_eq!(
            check(batch, &[zero_stride]),
            Err(ValidationError::Layout(LayoutError::ZeroStride {
                binding: 0
            }))
        );
    }
    attrs[2].len = 3;
    assert_eq!(check(&b, &attrs), expected(1, 2)); // live faces fit, spare ones do not
    attrs[2].len = u32::MAX;
    b.words[HEADER_WORDS + 3 * DESC_WORDS + 11] = u32::MAX / 3;
    assert_eq!(check(&b, &attrs), expected(3, 2));
    b.words[HEADER_WORDS + 3 * DESC_WORDS + 11] = u32::MAX;
    assert!(matches!(
        validate(&b),
        Err(ValidationError::Layout(LayoutError::BadDescriptor {
            mesh: 3,
            ..
        }))
    ));
}

#[test]
fn packed_handles_truncations_and_arbitrary_single_word_replacements() {
    let mut b = samples();
    for i in 0..b.words[2] as usize {
        assert!(matches!(
            validate_packed(&b.words[..i], b.claim_words, b.edit_words, &[]),
            Err(ValidationError::Layout(_))
        ));
        let original = b.words[i];
        for word in [0, 1, 2, 0x8000_0000, INVALID - 1, INVALID] {
            b.words[i] = word;
            let _ = validate(&b);
        }
        b.words[i] = original;
    }
}
