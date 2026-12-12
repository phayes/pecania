use super::*;

#[test]
fn only_current_edges_with_missing_rows_need_space() {
    let full = Junctions::paired();
    let tight = Junctions::paired_compact();
    let q = full.request([6, 4], [6, 6], 7).unwrap();
    let requests = [
        q,
        SplitRequest { revision: 1, ..q },
        SplitRequest {
            edge: INVALID - 1,
            ..q
        },
    ];
    for (grid, expected) in [(&full, 0), (&tight, 3)] {
        let fp = footprints(
            &grid.snapshot,
            std::slice::from_ref(&grid.reference),
            &requests,
        );
        assert_eq!(fp[0].changes.len(), expected);
        assert!(fp[1].changes.is_empty() && fp[2].changes.is_empty());
    }
}

#[test]
#[ignore = "needs a GPU"]
fn readback_narrows_growth_and_replays_only_the_unchanged_surface() {
    let surfaces = [Surface::grid(3, 2, 0), Surface::grid(3, 2, 0)];
    let refs = surfaces.each_ref().map(Reference::new);
    let snapshot = Snapshot::pack(&surfaces, |_, patch, p| match patch {
        0 => p.spare.vertices = 0,
        1 => p.spare.edges = 2,
        2 => p.spare.faces = 0,
        _ => {}
    });
    let [a, b, c] = jobs(&surfaces[0]).map(|job| job[0]);
    let q = |surface, edge, tag| SplitRequest {
        surface,
        edge,
        revision: 0,
        tag,
    };
    // Only surface 0 also has a disjoint winner.
    let requests = [q(1, a, 7), q(0, b, 8), q(0, c, 9), q(1, b, 10)];
    let (device, queue) = support::device();
    let op = Splits::prepare(&device, &snapshot, &refs, &requests, 3).unwrap();
    let reserve = op.reserve_retry().unwrap().unwrap();
    assert_eq!(reserve.additional().len(), 6);
    let mut encoder = device.create_command_encoder(&Default::default());
    op.encode(&mut encoder);
    let first = support::finish(&device, &queue, encoder, &[op.reports()]);
    let rows = first.as_chunks::<{ SplitReport::WORDS }>().0;
    let report = |i: usize| SplitReport::for_request(requests[i], &rows[i]).unwrap();
    assert!(report(0).can_retry() && report(3).can_retry());
    assert_eq!(report(1).outcome, Outcome::NeedsCapacity);
    assert!(!report(1).can_retry());
    assert!(matches!(report(2).outcome, Outcome::Applied { .. }));

    assert_eq!(
        op.retry_plan(&first[1..]).err(),
        Some(RetryError::WrongLength)
    );
    let mut tampered = first.clone();
    tampered[3] ^= 1;
    assert_eq!(
        op.retry_plan(&tampered).err(),
        Some(RetryError::InvalidReport(0))
    );
    let mut reversed = rows.to_vec();
    reversed.swap(0, 3);
    assert_eq!(
        op.retry_plan(reversed.as_flattened()).err(),
        Some(RetryError::InvalidReport(0))
    );

    let exact = op.retry_plan(&first).unwrap().unwrap();
    assert_eq!(exact.additional(), &reserve.additional()[3..]);
    for (patch, [vertices, edges, faces]) in
        [[1, 0, 0], [0, 1, 0], [0, 0, 2]].into_iter().enumerate()
    {
        assert_eq!(
            exact.additional()[patch],
            PatchGrowth {
                surface: 1,
                patch: patch as u32,
                additional: Counts {
                    vertices,
                    edges,
                    faces
                },
            }
        );
    }
    // Even a plausible forged refusal on surface 0 cannot authorize a replay.
    let mut forged = first.clone();
    forged[SplitReport::WORDS + 5] = 0;
    assert_eq!(
        op.retry_plan(&forged).err(),
        Some(RetryError::InvalidReport(2))
    );
    let offset = 2 * SplitReport::WORDS;
    forged[offset + 4..offset + 8].copy_from_slice(&[5, 0, INVALID, INVALID]);
    let excessive = op.retry_plan(&forged).unwrap().unwrap();
    assert_eq!(excessive.additional().len(), 6);
    let mut encoder = device.create_command_encoder(&Default::default());
    let retry = exact.encode_with_midpoints(&mut encoder);
    let extra = excessive.encode_with_midpoints(&mut encoder);
    let words = support::finish(
        &device,
        &queue,
        encoder,
        &[
            op.reports(),
            retry.reports(),
            retry.vertices(),
            extra.reports(),
            extra.vertices(),
        ],
    );
    let (original, both) = words.split_at(first.len());
    assert_eq!(original, first);
    let (result, overallocated) = both.split_at(both.len() / 2);
    assert_eq!(result, overallocated);
    let (reports, samples) = result.split_at(first.len());
    let reports = reports.as_chunks::<{ SplitReport::WORDS }>().0;
    let samples = samples.as_chunks::<{ Midpoint::WORDS }>().0;
    for i in [1, 2] {
        assert_eq!(reports[i], [0; SplitReport::WORDS]);
        assert_eq!(samples[i], [0; Midpoint::WORDS]);
    }
    let winner = SplitReport::for_request(requests[0], &reports[0]).unwrap();
    assert_eq!(winner.midpoint(&samples[0]).unwrap().xy, [6, 5]);
    let loser = SplitReport::for_request(requests[3], &reports[3]).unwrap();
    assert_eq!(loser.outcome, Outcome::Contended);
    assert_eq!(samples[3], [0; Midpoint::WORDS]);
}

#[test]
#[ignore = "needs a GPU"]
fn a_misreported_sibling_cannot_leave_half_a_surface_underfunded() {
    let grid = Junctions::paired_compact();
    let a = grid.request([6, 4], [6, 6], 15).unwrap();
    let c = grid.request([18, 4], [18, 6], 16).unwrap();
    let unsupported = grid.request([0, 0], [2, 0], 17).unwrap();
    let (device, queue) = support::device();
    let op = grid.prepare(&device, &[a, c, unsupported]).unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    op.encode(&mut encoder);
    let mut words = support::finish(&device, &queue, encoder, &[op.reports()]);
    let rows = words.as_chunks_mut::<{ SplitReport::WORDS }>().0;
    let old = SplitReport::for_request(unsupported, &rows[2]).unwrap();
    assert_eq!(old.outcome, Outcome::Unsupported);
    assert_eq!(old.revision, Some(0));
    assert!(SplitReport::for_request(c, &rows[1]).unwrap().can_retry());
    // Hide a genuine shortage behind a well-shaped unsupported result.
    rows[1][4] = rows[2][4];
    let plan = op.retry_plan(&words).unwrap().unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    let retry = plan.encode(&mut encoder);
    let second = support::finish(&device, &queue, encoder, &[&retry]);
    let rows = second.as_chunks::<{ SplitReport::WORDS }>().0;
    for (i, request) in [a, c].into_iter().enumerate() {
        let applied = SplitReport::for_request(request, &rows[i]).unwrap();
        assert!(
            matches!(applied.outcome, Outcome::Applied { .. }),
            "{applied:?}"
        );
        assert_eq!(applied.revision, Some(1));
    }
    // The original unsupported result describes the first attempt only.
    assert_eq!(rows[2], [0; SplitReport::WORDS]);
}
