use super::*;
use gpu::edit::{self, PUBLISHED, WON};
use reference::Report;

const DISABLED: u32 = 0;
const BAD_INPUT: u32 = 1;
const STALE: u32 = 2;
const UNSUPPORTED: u32 = 3;
const SHORTAGE: u32 = 4;
const LOST: u32 = 5;

#[test]
#[ignore = "needs a GPU"]
fn conflicts_disjoint_splits_and_unchanged_patches_publish_one_revision() {
    let specs = [
        (3, 1, 0, [LOST, WON, DISABLED]),
        (4, 1, 0, [LOST, WON, DISABLED]),
        (3, 2, 0, [LOST, WON, WON]),
        (3, 2, 0, [LOST, WON, WON]), // same input with a different local numbering
        (4, 2, 2, [LOST, WON, WON]), // change which patch owns each feature
        (3, 2, 0, [WON, LOST, WON]), // maximum priority tie
        (3, 2, 0, [SHORTAGE, SHORTAGE, WON]),
        (3, 2, 0, [LOST, WON, DISABLED]), // second junction unchanged
        (3, 2, 0, [BAD_INPUT; 3]),
        (3, 1, 0, [WON, STALE, DISABLED]),
        (3, 1, 0, [STALE, UNSUPPORTED, DISABLED]),
        (4, 1, 0, [UNSUPPORTED, UNSUPPORTED, DISABLED]),
    ];
    let surfaces = specs.map(|(arity, tiles, rotate, _)| Surface::grid(arity, tiles, rotate));
    let references = surfaces.each_ref().map(Reference::new);
    let mut original = Snapshot::pack(&surfaces, |s, i, p| {
        if s == 3 {
            p.vertices.reverse();
            p.faces.reverse();
            for (_, t) in &mut p.faces {
                *t = t.map(|v| p.vertices.len() as u32 - 1 - v);
                t.rotate_right(1);
            }
        }
        if s == 6 && i == 2 {
            p.spare.edges = 2;
        }
    });
    let bad: usize = surfaces[..8].iter().map(|s| s.patches).sum();
    let first = surface::bases(original.topology.layout().meshes()[bad + 2])[VERTEX];
    original.rows[first][2] = 1;
    let mut jobs = surfaces.each_ref().map(edit::jobs);
    jobs[5][0][2] = (1 << 30) - 1;
    jobs[5][1][2] = (1 << 30) - 1;
    jobs[7][2] = [INVALID; 4];
    jobs[9][1][1] = 1;
    jobs[10][0][1] = 1;
    jobs[10][1][0] = INVALID - 1;
    jobs[11][0][0] = 0; // physical boundary
    jobs[11][1][2] = 1 << 30;
    let (device, queue) = support::device();
    for lanes in [1, 3, 64, 128, 256] {
        let trial = edit::round(&device, &queue, &original, &references, &jobs, lanes);
        strict(&trial.snapshot.topology);
        assert_eq!(trial.plans[2], trial.plans[3]);
        assert_eq!(trial.plans[6][0].missing, [0, 4, 0, 0]);
        assert_eq!(trial.plans[6][1].missing, [0, 4, 0, 0]);
        let mut start = 0;
        for (i, &(arity, _, _, statuses)) in specs.iter().enumerate() {
            let s = &surfaces[i];
            let plans = trial.plans[i];
            assert_eq!(
                plans.map(|p| p.status),
                statuses,
                "surface {i} at {lanes} lanes"
            );
            let p = trial.snapshot.patches(start, s.patches);
            start += s.patches;
            if i == 8 {
                assert_eq!(trial.decisions[i], [INVALID, INVALID, 4, 1 << 4]);
                continue;
            }
            let mut winners = vec![];
            let [v, e, f] = references[i].elements.each_ref().map(|t| t.len() as u32);
            for (slot, plan) in plans.iter().enumerate() {
                if plan.status == UNSUPPORTED {
                    assert_eq!(plan.missing, [0; 4]);
                    assert_eq!(plan.participants, 0);
                }
                if matches!(plan.status, WON | LOST | SHORTAGE) {
                    let mask = (1 << arity) - 1;
                    assert_eq!(
                        plan.participants,
                        if slot == 2 { mask << arity } else { mask }
                    );
                }
                if plan.status == WON {
                    let rank = winners.len() as u32;
                    assert_eq!(plan.ids, [v + rank, e + 3 * rank, f + 2 * rank, 1]);
                    winners.push(jobs[i][slot][0]);
                } else {
                    assert_eq!(plan.ids, [INVALID; 4]);
                }
            }
            let n = winners.len() as u32;
            let rev = u32::from(n != 0);
            assert_eq!(trial.surfaces[i][1], [v + n, e + 3 * n, f + 2 * n, 0]);
            let decision = if rev == 1 {
                [1, 1, PUBLISHED, 0]
            } else {
                [0, 0, 1, 0]
            };
            assert_eq!(trial.decisions[i], decision, "surface {i} at {lanes} lanes");
            let expected = split::reference(s, &winners, rev);
            trial.check_table(i, &expected);
            assert_eq!(
                expected.inspect(p),
                Report::clean(),
                "surface {i} at {lanes} lanes"
            );
            expected.reconstruct(p);
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn overlapping_claims_require_every_copy_and_allow_disjoint_neighbors() {
    let surfaces = std::array::from_fn::<_, 3, _>(|_| Surface::grid(4, 1, 0));
    let refs = surfaces.each_ref().map(Reference::new);
    let b = Snapshot::pack(&surfaces, |_, _, _| {});
    let [a, both, c] = [[3, 10], [17, 24], [38, 45]].map(|pair| surfaces[0].ids[&pair]);
    // The middle offer touches four patches and conflicts with either
    // two-patch offer. A lost bid can block another bid for this round.
    let jobs = [
        [[a, 0, 30, 0], [both, 0, 10, 0], [c, 0, 20, 0]],
        [[a, 0, 30, 0], [both, 0, 20, 0], [c, 0, 10, 0]],
        [[a, 0, 20, 0], [both, 0, 30, 0], [c, 0, 10, 0]],
    ];
    let (device, queue) = support::device();
    let trial = edit::round(&device, &queue, &b, &refs, &jobs, 64);
    for (i, expected) in [[WON, LOST, WON], [WON, LOST, LOST], [LOST, WON, LOST]]
        .iter()
        .enumerate()
    {
        let plans = trial.plans[i];
        assert_eq!(plans.map(|p| p.participants), [3, 15, 12]);
        assert_eq!(plans.map(|p| p.status), *expected, "{plans:?}");
        assert_eq!(trial.decisions[i], [1, 1, PUBLISHED, 0]);
        let ids: Vec<_> = jobs[i]
            .iter()
            .zip(expected)
            .filter(|&(_, status)| *status == WON)
            .map(|(job, _)| job[0])
            .collect();
        let r = split::reference(&surfaces[i], &ids, 1);
        trial.check_table(i, &r);
        let p = trial.snapshot.patches(4 * i, 4);
        assert_eq!(r.inspect(p), Report::clean());
        r.reconstruct(p);
    }
}

#[test]
#[ignore = "needs a GPU"]
fn shortage_on_an_early_copy_cannot_make_a_later_ribbon_cut_retryable() {
    let mut s = Surface::grid(4, 1, 0);
    let r = Reference::new(&s);
    let (&pair, &id) = s
        .ids
        .iter()
        .find(|&(_, &id)| {
            let e = &r.elements[EDGE][id as usize];
            e.owner == 0
                && e.incident.len() == 2
                && e.incident
                    .iter()
                    .any(|&f| r.elements[FACE][f as usize].copies != e.copies)
        })
        .unwrap();
    s.features.insert(pair, 42);
    let refs = [Reference::new(&s)];
    let b = Snapshot::pack(&[s], |_, i, p| {
        if i == 0 {
            p.spare = Counts::default();
        }
    });
    let (device, queue) = support::device();
    let trial = edit::round(
        &device,
        &queue,
        &b,
        &refs,
        &[[[id, 0, 20, 0], [INVALID; 4], [INVALID; 4]]],
        64,
    );
    let plan = trial.plans[0][0];
    assert_eq!(plan.status, UNSUPPORTED);
    assert_eq!(
        (plan.ticket, plan.participants, plan.missing),
        (0, 0, [0; 4])
    );
    assert_eq!(trial.decisions[0], [0, 0, 1, 0]);
    assert_eq!(trial.snapshot.topology, b.topology);
    assert_eq!(trial.snapshot.rows, b.rows);
}

pub(crate) fn same_live_rows(a: &Snapshot, b: &Snapshot) {
    assert_eq!(a.topology.layout(), b.topology.layout());
    for &d in a.topology.layout().meshes() {
        for (start, len) in [
            (d.ve, d.vertex_count),
            (d.ev, 2 * d.edge_count),
            (d.ef, 2 * d.edge_count),
            (d.fe, 3 * d.face_count),
        ] {
            let range = start as usize..(start + len) as usize;
            assert_eq!(
                &a.topology.words()[range.clone()],
                &b.topology.words()[range]
            );
        }
        for (start, len) in
            surface::bases(d)
                .into_iter()
                .zip([d.vertex_count, d.edge_count, d.face_count])
        {
            let range = start..start + len as usize;
            assert_eq!(&a.rows[range.clone()], &b.rows[range]);
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn retry_after_growth_matches_starting_with_sufficient_space_on_every_copy() {
    let surfaces: Vec<_> = [3, 4]
        .into_iter()
        .flat_map(|arity| (0..arity * 3).map(move |_| Surface::grid(arity, 1, 0)))
        .collect();
    let refs: Vec<_> = surfaces.iter().map(Reference::new).collect();
    let requests: Vec<_> = surfaces.iter().map(edit::jobs).collect();
    let original = Snapshot::pack(&surfaces, |s, side, p| {
        let id = if s < 9 { s } else { s - 9 };
        if side == id / 3 {
            match id % 3 {
                VERTEX => p.spare.vertices = 0,
                EDGE => p.spare.edges = 2,
                _ => p.spare.faces = 1,
            }
        }
    });
    let full = Snapshot::pack(&surfaces, |_, _, _| {});
    let (device, queue) = support::device();
    let direct = edit::round(&device, &queue, &full, &refs, &requests, 64);
    let retry = edit::retry(
        &device,
        &queue,
        &original,
        &refs,
        &requests,
        &capacities(&full),
        64,
    );
    assert_eq!(retry.scheduled, requests);
    assert_eq!(retry.second.plans, direct.plans);
    assert_eq!(retry.second.decisions, direct.decisions);
    assert_eq!(retry.second.surfaces, direct.surfaces);
    same_live_rows(&retry.relocated, &full);
    same_live_rows(&retry.second.snapshot, &direct.snapshot);
    strict(&retry.relocated.topology);
    strict(&retry.second.snapshot.topology);
    let mut start = 0;
    for (i, s) in surfaces.iter().enumerate() {
        assert_eq!(retry.first.decisions[i], [0, 0, 1, 0]);
        assert_eq!(
            retry.first.plans[i].map(|p| p.status),
            [SHORTAGE, SHORTAGE, DISABLED]
        );
        assert_eq!(
            refs[i].inspect(retry.relocated.patches(start, s.patches)),
            Report::clean()
        );
        assert_eq!(retry.second.decisions[i], [1, 1, PUBLISHED, 0]);
        let expected = split::reference(s, &[requests[i][1][0]], 1);
        for trial in [&direct, &retry.second] {
            let p = trial.snapshot.patches(start, s.patches);
            trial.check_table(i, &expected);
            assert_eq!(expected.inspect(p), Report::clean());
            expected.reconstruct(p);
        }
        start += s.patches;
    }
}

#[test]
#[ignore = "needs a GPU"]
fn mixed_retry_carries_published_banks_and_never_replays_expired_work() {
    // 0 retries, 1 already published, 2 published only a disjoint winner,
    // 3 refuses twice, 4 has a stale job, 5 is invalid, 6 has no requests.
    let surfaces: Vec<_> = [1, 2, 2, 1, 1, 1, 1]
        .into_iter()
        .map(|n| Surface::grid(3, n, 0))
        .collect();
    let mut refs: Vec<_> = surfaces.iter().map(Reference::new).collect();
    let mut requests: Vec<_> = surfaces.iter().map(edit::jobs).collect();
    let mut b = Snapshot::pack(&surfaces, |s, side, p| {
        if side == 2 && matches!(s, 0 | 2 | 3 | 4) {
            p.spare.edges = 2;
        }
    });
    let revs = [4, 19, 8, 11, 14, 3, 2];
    crate::gpu_tests::set_revisions(&mut b, &mut refs, &revs);
    for (jobs, rev) in requests.iter_mut().zip(revs) {
        for r in jobs.iter_mut().filter(|r| r[0] != INVALID) {
            r[1] = rev;
        }
    }
    requests[4][0][1] -= 1;
    requests[6] = [[INVALID; 4]; 3];
    let mut room = capacities(&b);
    let mut start = 0;
    for (i, s) in surfaces.iter().enumerate() {
        if i != 3 {
            room[start + 2].edges += 3;
        }
        if i == 5 {
            b.rows[surface::bases(b.topology.layout().meshes()[start])[VERTEX]][2] = 0;
        }
        start += s.patches;
    }
    let (device, queue) = support::device();
    for lanes in [1, 3, 128, 256] {
        let result = edit::retry(&device, &queue, &b, &refs, &requests, &room, lanes);
        let mut scheduled = vec![[[INVALID; 4]; 3]; surfaces.len()];
        for i in [0, 3] {
            scheduled[i] = requests[i];
        }
        scheduled[4][1] = requests[4][1];
        assert_eq!(result.scheduled, scheduled);
        assert_eq!(
            result.first.plans[2].map(|p| p.status),
            [SHORTAGE, SHORTAGE, WON]
        );
        assert_eq!(result.second.plans[2].map(|p| p.status), [DISABLED; 3]);
        assert_eq!(
            result.second.plans[3].map(|p| p.status),
            [SHORTAGE, SHORTAGE, DISABLED]
        );
        assert_eq!(
            result.second.plans[4].map(|p| p.status),
            [DISABLED, WON, DISABLED]
        );
        let mut start = 0;
        for (i, s) in surfaces.iter().enumerate() {
            let grown = result.relocated.patches(start, s.patches);
            let p = result.second.snapshot.patches(start, s.patches);
            start += s.patches;
            if i == 5 {
                assert_eq!(result.first.decisions[i][0], INVALID);
                assert_eq!(result.second.decisions[i][0], INVALID);
                assert!(grown.meshes.iter().all(|d| d.vertex_count == 0));
                continue;
            }
            let slots: &[usize] = match i {
                0 | 4 => &[1],
                1 => &[1, 2],
                2 => &[2],
                _ => &[],
            };
            let edges: Vec<_> = slots.iter().map(|&slot| requests[i][slot][0]).collect();
            let rev = revs[i] + u32::from(!edges.is_empty());
            let expected = split::reference(s, &edges, rev);
            let retried = matches!(i, 0 | 4);
            let previous = if retried { &refs[i] } else { &expected };
            assert_eq!(
                previous.inspect(grown),
                Report::clean(),
                "surface {i}, {lanes} lanes"
            );
            previous.reconstruct(grown);
            let choice = if retried {
                [1, rev, PUBLISHED, 0]
            } else {
                [0, rev, 1, 0]
            };
            assert_eq!(result.second.decisions[i], choice);
            assert_eq!(expected.inspect(p), Report::clean());
            expected.reconstruct(p);
            result.second.check_table(i, &expected);
        }
    }
}
