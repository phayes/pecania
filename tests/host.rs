use pecania::workgroup::{BatchLayout, Counts, FaultKind, INVALID};
#[test]
fn summary_decoding_checks_slots_and_accounts_for_isolated_vertices() {
    use pecania::workgroup::SummaryReport;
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
    use pecania::workgroup::{FlipReport, SummaryReport, ValidationReport};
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
    use pecania::workgroup::FlipReport;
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
    use pecania::workgroup::{GridError, LegalizationReport as Report};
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
fn empty_layout_and_build_report_decoding() {
    use pecania::workgroup::{BatchLayout, BuildReport};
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
fn preflight_checks_the_actual_binding_and_dispatch_limits() {
    use pecania::{
        wgpu,
        workgroup::gpu::{GpuBatch, SetupError},
    };
    let caps = Counts {
        vertices: 3,
        edges: 3,
        faces: 1,
    };
    let layout = &BatchLayout::empty(&[caps, caps]).unwrap();
    let mut limits = wgpu::Limits::default();
    GpuBatch::check_limits(layout, &limits).unwrap();
    limits.max_compute_workgroups_per_dimension = 1;
    assert!(matches!(
        GpuBatch::check_limits(layout, &limits),
        Err(SetupError::Limit {
            needed: 2,
            limit: 1,
            ..
        })
    ));
    limits.max_compute_workgroups_per_dimension = 2;
    let needed = u64::from(layout.sizes().mesh_words) * 4;
    limits.max_storage_buffer_binding_size = needed - 4;
    assert!(
        matches!(GpuBatch::check_limits(layout,&limits),Err(SetupError::Limit{needed:n,..}) if n==needed)
    );
    limits.max_storage_buffer_binding_size = needed;
    GpuBatch::check_limits(layout, &limits).unwrap();
    limits.max_buffer_size = needed - 4;
    assert!(
        matches!(GpuBatch::check_limits(layout,&limits),Err(SetupError::Limit{needed:n,..}) if n==needed)
    );

    let large = BatchLayout::empty(&[Counts {
        edges: 100_000_000,
        ..Counts::default()
    }])
    .unwrap();
    let limits = wgpu::Limits {
        max_buffer_size: 2_000_000_000,
        max_storage_buffer_binding_size: 2_000_000_000,
        ..Default::default()
    };
    assert!(matches!(
        GpuBatch::check_limits(&large, &limits),
        Err(SetupError::Limit {
            resource: "edit bytes",
            ..
        })
    ));
}

#[test]
fn seam_and_cleanup_wire_records_keep_their_field_order() {
    use pecania::workgroup::gpu::{CleanupReport, SeamReport, SeamStatus};
    let wire = |words: [u32; 16]| words.map(u32::to_le_bytes).as_flattened().to_vec();
    let seam = wire([
        7, 31, 12, 15, 10, 13, 19, 9, 2, 1, 6, 23, 0x3f000000, 3, 4, 0,
    ]);
    assert_eq!(
        SeamReport::from_bytes(&seam),
        Some(SeamReport {
            status: SeamStatus::Contact,
            candidates: 31,
            faces: [12, 15],
            retained: [10, 13],
            contacts: 19,
            paired: 9,
            short_collapses: 2,
            simplifications: 1,
            changed_faces: 6,
            contact_checks: 23,
            max_move: 0.5,
            inserted: 3,
            attribute_vetoes: 4,
        })
    );
    let cleanup = wire([
        44,
        30,
        17,
        13,
        0,
        u32::MAX,
        6,
        15,
        7,
        0,
        1,
        2,
        3,
        4,
        5,
        0x3e800000,
    ]);
    assert_eq!(
        CleanupReport::from_bytes(&cleanup),
        Some(CleanupReport {
            input_faces: 44,
            input_vertices: 30,
            cut_edges: 17,
            new_edges: 13,
            unmatched: 0,
            first_unmatched: u32::MAX,
            locked: 6,
            attempted: 15,
            below_spacing: 7,
            short_collapses: 1,
            simplifications: 2,
            geometry_rejections: 3,
            attribute_rejections: 4,
            conflicts: 5,
            max_move: 0.25,
        })
    );
}
