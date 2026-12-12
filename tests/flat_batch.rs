//! Public API only. The application chooses both position and corner formats.
use mopmesh::ElementKind;
use mopmesh::workgroup::{
    AttributeBinding, Batch, BatchPlan, Counts, FaultKind, INVALID, LayoutError, MeshInput,
    ValidationError, check_layout, validate_packed,
};

const TRIANGLE: [[u32; 3]; 1] = [[0, 1, 2]];

#[test]
fn plan_a_mixed_batch_and_bind_caller_arrays() {
    let spare = Counts {
        vertices: 1,
        edges: 3,
        faces: 2,
    };
    let plan = BatchPlan::new(&[
        MeshInput::new(0, &[]),
        MeshInput::new(3, &TRIANGLE).with_spare(spare),
        MeshInput::new(4, &TRIANGLE),
    ])
    .unwrap();
    let layout = plan.layout().clone();
    let sizes = layout.sizes();
    assert_eq!(
        sizes.rows,
        Counts {
            vertices: 8,
            edges: 9,
            faces: 4
        }
    );
    let d = layout.meshes()[2];
    assert_eq!((d.vertex_base, d.edge_base, d.face_base), (4, 6, 3));
    assert_eq!((d.vertex_count, d.edge_count, d.face_count), (4, 3, 1));
    let mut points = vec![[0i32; 2]; sizes.rows.vertices as usize];
    let mut uv = vec![[0f32; 2]; 3 * sizes.rows.faces as usize];
    points[d.vertex_base as usize] = [10, 11];
    uv[3 * d.face_base as usize + 2] = [1., 0.];
    let mut arrays = [
        AttributeBinding {
            kind: ElementKind::Vertex,
            len: points.len() as u32,
            stride: 1,
        },
        AttributeBinding {
            kind: ElementKind::Face,
            len: uv.len() as u32,
            stride: 3,
        },
    ];
    layout.check_attributes(&arrays).unwrap();
    arrays[1].len -= 1;
    assert_eq!(
        layout.check_attributes(&arrays),
        Err(LayoutError::AttributeRange {
            mesh: 2,
            binding: 1
        })
    );
    arrays[1].len += 1;
    let batch = plan.pack().unwrap();
    assert_eq!(&layout, batch.layout());
    assert_eq!(batch.words().len(), sizes.mesh_words as usize);
    assert_eq!(batch.words()[d.ve as usize + 3], INVALID);
    assert_eq!(
        validate_packed(batch.words(), sizes.claim_words, sizes.edit_words, &arrays).unwrap(),
        layout.meshes()
    );
    assert!(check_layout(batch.words(), sizes.claim_words - 1, sizes.edit_words).is_err());
    assert!(check_layout(batch.words(), sizes.claim_words, sizes.edit_words - 1).is_err());
    assert_eq!(batch, Batch::from_words(batch.words().to_vec()).unwrap());
}

#[test]
fn packed_import_validates_before_exposing_descriptors() {
    let batch = Batch::build(&[MeshInput::new(3, &TRIANGLE)]).unwrap();
    let mut words = batch.words().to_vec();
    let d = batch.layout().meshes()[0];
    words[d.ev as usize] = INVALID;
    assert_eq!(
        Batch::from_words(words),
        Err(ValidationError::Topology {
            mesh: 0,
            kind: FaultKind::EdgeVertex,
            element: 0
        })
    );
    let mut words = batch.into_words();
    words.extend([1, 2, 3]);
    let imported = Batch::from_words(words.clone()).unwrap();
    assert_eq!(imported.words(), words);
    assert!(matches!(
        Batch::from_words(vec![]),
        Err(ValidationError::Layout(LayoutError::BadHeader { .. }))
    ));
}

#[test]
fn plan_rejects_impossible_topology_and_scratch_before_packing() {
    let huge = MeshInput::new(u32::MAX, &[]);
    assert_eq!(BatchPlan::new(&[huge]).unwrap_err(), LayoutError::TooLarge);
    for spare in [
        Counts {
            vertices: u32::MAX,
            ..Counts::default()
        },
        Counts {
            edges: 800_000_000,
            ..Counts::default()
        }, // topology fits, edit scratch does not
        Counts {
            faces: u32::MAX,
            ..Counts::default()
        },
    ] {
        let mesh = MeshInput::new(3, &TRIANGLE).with_spare(spare);
        assert_eq!(BatchPlan::new(&[mesh]).unwrap_err(), LayoutError::TooLarge);
    }
    // No positions or vertex-indexed temporaries needed to size this batch.
    let plan = BatchPlan::new(&[MeshInput::new(1_000_000_000, &TRIANGLE)]).unwrap();
    assert_eq!(plan.layout().sizes().rows.vertices, 1_000_000_000);
}

#[test]
fn builder_and_import_share_the_surface_contract() {
    let pillow = [[0, 1, 2], [1, 0, 2]];
    for input in [MeshInput::new(3, &pillow), MeshInput::new(5, &[])] {
        let batch = Batch::build(&[input]).unwrap();
        assert_eq!(batch, Batch::from_words(batch.words().to_vec()).unwrap());
    }
    let empty = Batch::build(&[]).unwrap();
    assert!(empty.layout().meshes().is_empty());
    assert_eq!(empty.layout().validation_claim_words(), 0);
    assert_eq!(empty.layout().sizes().rows, Counts::default());
    assert_eq!(
        Batch::build(&[MeshInput::new(2, &TRIANGLE)]),
        Err(LayoutError::VertexOutOfRange { mesh: 0, face: 0 })
    );
    for faces in [
        &[[0, 1, 2], [0, 3, 4]],
        &[[0, 1, 2], [0, 1, 3]],
        &[[0, 1, 2], [0, 0, 1]],
    ] {
        assert!(matches!(
            Batch::build(&[MeshInput::new(5, faces)]),
            Err(LayoutError::NotManifold { mesh: 0, .. })
        ));
    }
}

/// External producers can place disjoint ranges in a different order
/// and leave gaps. Requirements are maximum endpoints, not sums.
#[test]
fn imported_sizes_include_padding_and_sparse_bases() {
    let mesh = MeshInput::new(3, &TRIANGLE);
    let mut words = Batch::build(&[mesh, mesh]).unwrap().into_words();
    let first = words[4] as usize;
    words[first + 9] = 40;
    words[first + 13] = 50;
    words[first + 14] = 100;
    words.extend([0; 8]);
    let n = words.len();
    let imported = Batch::from_words(words).unwrap();
    let sizes = imported.layout().sizes();
    assert_eq!(sizes.rows.vertices, 43);
    assert_eq!(sizes.mesh_words as usize, n);
    assert_eq!(sizes.claim_words, 54);
    assert_eq!(imported.layout().validation_claim_words(), 53);
    assert_eq!(sizes.edit_words, 134);
    validate_packed(imported.words(), sizes.claim_words, sizes.edit_words, &[]).unwrap();
    for (claims, edits) in [(53, 134), (54, 133)] {
        assert!(check_layout(imported.words(), claims, edits).is_err());
    }
}

#[test]
fn each_mesh_fits_but_aggregate_storage_overflows() {
    for spare in [
        Counts {
            vertices: 2_200_000_000,
            ..Counts::default()
        }, // topology
        Counts {
            vertices: 2_100_000_000,
            ..Counts::default()
        }, // claims
        Counts {
            edges: 400_000_000,
            ..Counts::default()
        }, // edits
    ] {
        let input = MeshInput::new(0, &[]).with_spare(spare);
        BatchPlan::new(&[input]).unwrap();
        assert_eq!(
            BatchPlan::new(&[input, input]).unwrap_err(),
            LayoutError::TooLarge
        );
    }
}

#[test]
fn import_checks_shifted_descriptor_table_and_aliasing() {
    use mopmesh::workgroup::{DESC_WORDS, HEADER_WORDS, MAX_EDGE_CAPACITY};
    let mut words = Batch::build(&[MeshInput::new(3, &TRIANGLE); 2])
        .unwrap()
        .into_words();
    words.insert(HEADER_WORDS, 123);
    words[2] += 1;
    words[4] += 1;
    let first = HEADER_WORDS + 1;
    for at in [first, first + DESC_WORDS] {
        for relation in [0, 1, 2, 15] {
            words[at + relation] += 1;
        }
    }
    let batch = Batch::from_words(words.clone()).unwrap();
    assert_eq!(
        batch.layout().check_attributes(&[AttributeBinding {
            kind: ElementKind::Vertex,
            len: u32::MAX,
            stride: 0
        }]),
        Err(LayoutError::ZeroStride { binding: 0 })
    );
    let mut aliased = words.clone();
    aliased[first + DESC_WORDS] = aliased[first];
    assert!(matches!(
        Batch::from_words(aliased),
        Err(ValidationError::Layout(LayoutError::Overlap {
            first: 0,
            second: 1,
            ..
        }))
    ));
    words[first + 7] = MAX_EDGE_CAPACITY + 1;
    assert!(matches!(
        Batch::from_words(words),
        Err(ValidationError::Layout(LayoutError::BadDescriptor {
            mesh: 0,
            ..
        }))
    ));
}

#[test]
fn growth_planning_preserves_the_upload_snapshot_and_checks_every_capacity() {
    let old = Counts {
        vertices: 5,
        edges: 6,
        faces: 3,
    };
    let mesh = MeshInput::new(3, &TRIANGLE).with_spare(Counts {
        vertices: 2,
        edges: 3,
        faces: 2,
    });
    let plan = BatchPlan::new(&[mesh, mesh]).unwrap();
    let layout = plan.layout();
    assert_eq!(layout.grow_to(&[old, old]).unwrap(), *layout);
    for (kind, shrink) in [
        (ElementKind::Vertex, Counts { vertices: 4, ..old }),
        (ElementKind::Edge, Counts { edges: 5, ..old }),
        (ElementKind::Face, Counts { faces: 2, ..old }),
    ] {
        assert_eq!(
            layout.grow_to(&[old, shrink]),
            Err(LayoutError::Shrink { mesh: 1, kind })
        );
    }
    assert_eq!(
        layout.grow_to(&[old]),
        Err(LayoutError::MeshCount {
            expected: 2,
            actual: 1
        })
    );
    for huge in [
        Counts {
            vertices: u32::MAX,
            ..old
        },
        Counts {
            edges: u32::MAX,
            ..old
        },
        Counts {
            faces: u32::MAX,
            ..old
        },
    ] {
        assert_eq!(layout.grow_to(&[huge, old]), Err(LayoutError::TooLarge));
    }
    let large = Counts {
        vertices: 150,
        edges: 350,
        faces: 200,
    };
    let grown = layout.grow_to(&[large, old]).unwrap();
    assert_eq!(
        grown.sizes().rows,
        Counts {
            vertices: 155,
            edges: 356,
            faces: 203
        }
    );
    let d = grown.meshes()[1];
    assert_eq!((d.vertex_base, d.edge_base, d.face_base), (150, 350, 200));
    assert_eq!((d.vertex_count, d.edge_count, d.face_count), (3, 3, 1));
    assert_eq!(d.vertex_capacity, 5);
    assert_eq!(d.claim_base, 155);
    assert_eq!(grown.validation_claim_words(), 160);
    assert_eq!(d.edit_base, 16 + 6 * 350);
}

#[test]
fn summary_decoding_checks_slots_and_accounts_for_isolated_vertices() {
    use mopmesh::workgroup::SummaryReport;
    let Some(SummaryReport::Ready(s)) = SummaryReport::from_words(&[1, 0, 37, 3, 2, 3, 1, 3])
    else {
        panic!("summary")
    };
    assert_eq!(
        s.counts,
        Counts {
            vertices: 5,
            edges: 3,
            faces: 1
        }
    );
    assert_eq!(s.isolated_vertices, 2);
    assert_eq!(s.boundary_edges, 3);
    assert_eq!(s.revision, 37);
    assert_eq!(s.euler_characteristic(), 1);
    assert_eq!(
        SummaryReport::from_words(&[2, 0, 0, 0, 0, 0, 0, 0]),
        Some(SummaryReport::Refused)
    );
    assert_eq!(
        SummaryReport::from_words(&[3, 5, 0, 0, 0, 0, 0, 0]),
        Some(SummaryReport::InsufficientScratch { missing_words: 5 })
    );
    assert_eq!(SummaryReport::from_words(&[0; 7]), None);
    assert_eq!(SummaryReport::from_words(&[0; 9]), None);
    for bad in [
        [0; 8],
        [2, 0, 1, 0, 0, 0, 0, 0],
        [3, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0, 0],
        [1, 0, 1, u32::MAX, 1, 0, 0, 0],
        [1, 0, 1, 3, 0, 3, 1, 4],
        [u32::MAX; 8],
    ] {
        assert_eq!(SummaryReport::from_words(&bad), None);
    }
}

#[test]
fn mapped_report_bytes_are_little_endian_and_need_one_complete_slot() {
    use mopmesh::workgroup::{FlipReport, SummaryReport, ValidationReport};
    fn check<T: std::fmt::Debug + Eq>(words: &[u32], result: T, decode: fn(&[u8]) -> Option<T>) {
        let mut bytes = vec![0xff]; // No alignment assumption on mapped bytes.
        bytes.extend(words.iter().flat_map(|w| w.to_le_bytes()));
        assert_eq!(decode(&bytes[1..]), Some(result));
        assert_eq!(decode(&bytes[2..]), None);
        assert_eq!(decode(&bytes[..]), None);
        assert_eq!(decode(&[]), None);
        assert_eq!(decode(&bytes[5..]), None);
        bytes.extend([0; 4]);
        assert_eq!(decode(&bytes[1..]), None);
        bytes.truncate(bytes.len() - 4);
        bytes.fill(0);
        // The status and sentinel fields reject unwritten records.
        assert_eq!(decode(&bytes[1..]), None);
    }
    let flip = [1, 0x1234_5678, 10, 1, 2, 3, 4];
    check(
        &flip,
        FlipReport::from_words(&flip).unwrap(),
        FlipReport::from_bytes,
    );
    let summary = [1, 0, 0x1234_5678, 3, 1, 3, 1, 3];
    check(
        &summary,
        SummaryReport::from_words(&summary).unwrap(),
        SummaryReport::from_bytes,
    );
    let mut validation = [0; ValidationReport::WORDS];
    validation[0] = 3;
    validation[1] = 9;
    validation[2 + FaultKind::ALL.len()..].fill(u32::MAX);
    check(
        &validation,
        ValidationReport::from_words(&validation).unwrap(),
        ValidationReport::from_bytes,
    );
}

#[test]
fn flip_reports_distinguish_a_noop_from_refusal_and_reject_wrapping_totals() {
    use mopmesh::workgroup::FlipReport;
    for slot in [
        [0; 7],
        [1, 0, 0, u32::MAX, 1, 0, 0],
        [1, 0, 1, 0, 1, 0, 0],
        [1, 0, 0x8000_0000, 0, 0, 0x8000_0000, 0],
        [1, 0, 5, 1, 1, 1, 1],
        [2, 0, 1, 0, 0, 1, 0],
        [3, 1, 0, 0, 0, 0, 0],
        [4, 0, 0, 0, 0, 0, 0],
    ] {
        assert_eq!(FlipReport::from_words(&slot), None);
    }
    let decode = |status| FlipReport::from_words(&[status, 0, 0, 0, 0, 0, 0]);
    assert!(matches!(decode(1), Some(FlipReport::Committed(r)) if r.flips == 0));
    assert_eq!(decode(2), Some(FlipReport::RefusedLayout));
    assert_eq!(decode(3), Some(FlipReport::Stale));
    let no_rounds = FlipReport::from_words(&[1, 0, 6, 0, 0, 6, 0]);
    assert!(matches!(no_rounds, Some(FlipReport::Committed(r)) if r.undecided == 6));
}

#[test]
fn legalization_reports_distinguish_refusal_progress_and_convergence() {
    use mopmesh::workgroup::{GridError, LegalizationReport as Report};
    for slot in [
        [0; 6],
        [4, 1, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 1],
        [2, 0, 1, 1, 0, 0],
        [1, 0, 2, 1, 0, 0],
        [3, 0, 0, 1, 0, 1],
        [10, 0, 0, 0, 0, 0],
    ] {
        assert_eq!(Report::from_words(&slot), None);
    }
    assert_eq!(
        Report::from_words(&[5, 0, 0, 0, 0, 0]),
        Some(Report::Refused(GridError::Bindings))
    );
    assert_eq!(Report::from_words(&[3, 0, 512, 513, 1, 2]), None);
    assert_eq!(Report::from_words(&[3, 0, 512, u32::MAX, 2, 2]), None);
    let slot = [3u32, 0, 512, u32::MAX, 1, 2];
    let bytes: Vec<_> = slot.into_iter().flat_map(u32::to_le_bytes).collect();
    let Some(Report::Blocked(progress)) = Report::from_bytes(&bytes) else {
        panic!()
    };
    assert_eq!(progress.flips, u32::MAX);
    assert!(progress.saturated);
    assert_eq!(progress.remaining, 2);
    assert!(Report::from_bytes(&bytes[1..]).is_none());
}

#[test]
fn empty_build_plan_and_report_decoding_do_not_require_wgpu() {
    use mopmesh::workgroup::{BatchLayout, BuildReport};
    let caps = Counts {
        vertices: 4,
        edges: 5,
        faces: 2,
    };
    let plan = BatchLayout::empty(&[caps, Counts::default()]).unwrap();
    assert_eq!(plan.sizes().rows, caps);
    assert_eq!(plan.meshes()[0].vertex_count, 0);
    let raw = [1u32, 0, 1, 4, 5, 2];
    let bytes: Vec<_> = raw.into_iter().flat_map(u32::to_le_bytes).collect();
    assert_eq!(
        BuildReport::from_bytes(&bytes),
        Some(BuildReport::Built {
            counts: caps,
            revision: 1
        })
    );
    for slot in [
        [0; 6],
        [1, 0, 1, 2, 3, 1],
        [1, 0, 1, 4, 4, 1],
        [1, 0, 1, 4, 1, 1],
        [7, 0, 0, 1, 0, 0],
        [9, INVALID, 0, 0, 0, 0],
        [10, 0, 0, 0, 0, 0],
        [11, 0, 0, 0, 0, 0],
    ] {
        assert_eq!(BuildReport::from_words(&slot), None);
    }
}

#[test]
fn optional_simplicial_rule_reports_the_lower_face_and_respects_precedence() {
    use mopmesh::workgroup::ValidationRules;
    let rules = ValidationRules::simplicial();
    for forward in [[0, 1, 2], [1, 2, 0], [2, 0, 1]] {
        for reverse in [[2, 1, 0], [1, 0, 2], [0, 2, 1]] {
            // Two disconnected pillows and a singleton boundary face.
            let faces = [[3, 4, 5], forward, [6, 7, 8], [8, 7, 6], reverse];
            let batch =
                Batch::build(&[MeshInput::new(1, &[]), MeshInput::new(10, &faces)]).unwrap();
            let sizes = batch.layout().sizes();
            let check = |rules: ValidationRules, words: &[u32]| {
                rules.validate_packed(words, sizes.claim_words, sizes.edit_words, &[])
            };
            assert!(check(ValidationRules::default(), batch.words()).is_ok());
            assert_eq!(
                check(rules, batch.words()),
                Err(ValidationError::Topology {
                    mesh: 1,
                    kind: FaultKind::Pillow,
                    element: 1,
                })
            );
            let mut bad = batch.words().to_vec();
            bad[batch.layout().meshes()[1].fe as usize + 12] = INVALID;
            assert_eq!(
                check(rules, &bad),
                Err(ValidationError::Topology {
                    mesh: 1,
                    kind: FaultKind::FaceEdge,
                    element: 4,
                })
            );
        }

        assert!(Batch::build(&[MeshInput::new(3, &[forward, forward])]).is_err());
        assert!(Batch::build(&[MeshInput::new(3, &[forward, [0, 2, 1], forward])]).is_err());
    }
}

#[test]
fn validation_claims_include_the_base_of_an_empty_import() {
    let mut words = Batch::build(&[MeshInput::new(0, &[])])
        .unwrap()
        .into_words();
    let start = words[4] as usize;
    // Even with no live rows the shader checks the start of the range.
    words[start + 13] = u32::MAX;
    let imported = Batch::from_words(words).unwrap();
    assert_eq!(imported.layout().validation_claim_words(), u32::MAX);
}
