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
