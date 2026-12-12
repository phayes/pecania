//! Test individual contraction decisions independently by rebuilding.
#[path = "support/classify.rs"]
mod classify;
#[path = "support/device.rs"]
mod device;

use mopmesh::workgroup::{Batch, Counts, INVALID, MeshInput, ValidationRules};
use std::collections::BTreeSet;

#[path = "support/collapse_cases.rs"]
mod cases;
use cases::{inputs, rebuild, signature};

#[test]
#[ignore = "requires a GPU adapter"]
fn local_collapse_offers_match_rebuilding_the_entire_surface() {
    let cases = inputs();
    let inputs: Vec<_> = cases
        .iter()
        .map(|f| {
            let n = f.iter().flatten().max().map_or(0, |v| v + 2); // isolated vertex
            MeshInput::new(n, f).with_spare(Counts {
                vertices: 1,
                edges: 3,
                faces: 3,
            })
        })
        .collect();
    let batch = Batch::build(&inputs).unwrap();
    let sizes = batch.layout().sizes();
    ValidationRules::simplicial()
        .validate_packed(batch.words(), sizes.claim_words, sizes.edit_words, &[])
        .unwrap();
    let rows = sizes.rows.edges as usize;
    let run = |read_only| {
        classify::run_sized::<4>(
            "flat_collapse",
            batch.words(),
            rows,
            inputs.len() as u32,
            read_only,
        )
    };
    let results = run(true);
    assert_eq!(results, run(false));
    // Reverse every stored edge without changing triangle winding.
    // The same boundary fan now has opposite packed endpoint bits.
    let mut swapped = batch.words().to_vec();
    for d in batch.layout().meshes() {
        for e in 0..d.edge_count {
            for base in [d.ev, d.ef] {
                let at = (base + 2 * e) as usize;
                swapped.swap(at, at + 1);
            }
        }
        for (at, n) in [(d.ve, d.vertex_count), (d.fe, 3 * d.face_count)] {
            for word in &mut swapped[at as usize..][..n as usize] {
                if *word != INVALID {
                    *word ^= 1;
                }
            }
        }
    }
    ValidationRules::simplicial()
        .validate_packed(&swapped, sizes.claim_words, sizes.edit_words, &[])
        .unwrap();
    let reversed =
        classify::run_sized::<4>("flat_collapse", &swapped, rows, inputs.len() as u32, true);
    for (&[a, b, x, y], &row) in results.iter().zip(&reversed) {
        assert_eq!([a, b, y, x], row);
    }
    let mut counts = [0; 6];
    for (m, (d, input)) in batch.layout().meshes().iter().zip(inputs).enumerate() {
        let old = signature(input.vertex_count, input.triangles);
        let base = d.edge_base as usize;
        for e in 0..d.edge_count {
            let at = (d.ev + 2 * e) as usize;
            let [x, y] = [batch.words()[at], batch.words()[at + 1]];
            let [a, b, kept, other] = results[base + e as usize];
            assert_eq!((kept, other), (x, y));
            assert_eq!(a, b, "direction changed the answer");
            assert!((1..=5).contains(&a));
            counts[a as usize] += 1;
            for (u, v) in [(x, y), (y, x)] {
                let expected = rebuild(input.vertex_count, input.triangles, old, u, v);
                assert_eq!(a == 1, expected, "mesh {m} edge {e} {u} <- {v}, status {a}");
            }
        }
        for e in d.edge_count..d.edge_capacity {
            assert_eq!(results[base + e as usize], [INVALID; 4]);
        }
    }
    assert!(counts[1..].iter().all(|&n| n > 0));
    println!("Decisions by contraction status {counts:?}");
}

#[test]
#[ignore = "requires a GPU adapter"]
fn retirements_match_full_permutations_for_every_small_deletion_set() {
    let mut cases = vec![[0, 0, INVALID, INVALID], [0, INVALID, INVALID, INVALID]];
    for n in 1..=12u32 {
        // All choices and orders, including duplicate requests, unused
        // components between valid IDs and one past the live prefix.
        let indices = (0..=n).chain([INVALID]).collect::<Vec<_>>();
        for &i in &indices {
            for &j in &indices {
                for &k in &indices {
                    cases.push([n, i, j, k]);
                }
            }
        }
    }
    // Deterministic Fisher-Yates shuffles, then every permutation and
    // every nonempty deletion set of size <=3 on up to six live rows.
    let mut seed = 42u32;
    let mut trials: Vec<[[u32; 4]; 4]> = cases
        .into_iter()
        .map(|request| {
            let mut case = [[0u32; 4]; 4];
            case[0] = request;
            let ids = case[1..].as_flattened_mut();
            for (i, id) in ids.iter_mut().enumerate() {
                *id = i as u32;
            }
            for i in (1..ids.len()).rev() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ids.swap(i, (seed >> 8) as usize % (i + 1));
            }
            case
        })
        .collect();
    for n in 1..=6usize {
        for mut rank in 0..(1..=n).product::<usize>() {
            let mut ids: [u32; 12] = std::array::from_fn(|i| i as u32);
            for i in (1..=n).rev() {
                ids.swap(i - 1, rank % i);
                rank /= i;
            }
            for mask in 1u32..(1 << n) {
                if mask.count_ones() > 3 {
                    continue;
                }
                let mut case = [[INVALID; 4]; 4];
                case[0][0] = n as u32;
                for (slot, i) in (0..n).filter(|&i| mask & (1 << i) != 0).enumerate() {
                    case[0][slot + 1] = i as u32;
                }
                case[1..].as_flattened_mut().copy_from_slice(&ids);
                trials.push(case);
            }
        }
    }
    let gpu = classify::run::<64>("flat_retire", &trials);
    println!("{} deletion requests", trials.len());
    for (idx, (trial, r)) in trials.into_iter().zip(gpu).enumerate() {
        let [n, a, b, c] = trial[0];
        let requested: Vec<_> = [a, b, c]
            .into_iter()
            .filter(|&row| row != INVALID)
            .collect();
        let deleted: BTreeSet<_> = requested.iter().copied().collect();
        let ok = !deleted.is_empty()
            && requested.len() == deleted.len()
            && deleted.iter().all(|&row| row < n);
        assert_eq!(r[38], u32::from(ok), "{idx}");
        let after = if ok { n - deleted.len() as u32 } else { 0 };
        assert_eq!(r[39], after);
        assert_eq!(r[0], INVALID);
        assert_eq!(r[37], INVALID);

        let mut sources: [u32; 12] = std::array::from_fn(|i| i as u32);
        let mut generations: [u32; 12] = std::array::from_fn(|i| i as u32 + 11);
        let key = |row: u32| trial[1..].as_flattened()[row as usize];
        if ok {
            let mut available = (after..n).filter(|i| !deleted.contains(i));
            for &row in &deleted {
                generations[key(row) as usize] += 1;
                if row < after {
                    sources.swap(row as usize, available.next().unwrap() as usize);
                }
            }
            assert!(available.next().is_none());
        }
        let mut forward = [INVALID; 12];
        for (row, source) in sources.into_iter().enumerate() {
            let id = key(source) as usize;
            assert_eq!(r[1 + 3 * row], id as u32);
            assert_eq!(r[1 + 3 * id + 1], row as u32);
            assert_eq!(r[1 + 3 * id + 2], generations[id]);
            if row < after as usize {
                forward[source as usize] = row as u32;
                assert_eq!(r[52 + row], source);
            } else {
                assert_eq!(r[52 + row], INVALID);
            }
        }
        assert_eq!(&r[40..52], &forward);
    }
}

// One independently checked candidate per edge. Use triangle incidence
// to find every neighbour, then compare the complete bid table, including
// losing bids. A greedy maximal independent set would give different flags.
#[test]
#[ignore = "requires a GPU adapter"]
fn claims_cover_the_closed_neighbourhood_and_winners_commute() {
    let mut surfaces = vec![
        cases::grid(4, 3, true, false),
        cases::grid(4, 2, false, false),
        cases::grid(4, 2, false, false),
    ];
    surfaces.extend(inputs());
    surfaces.push(cases::grid(11, 11, false, false));
    let inputs: Vec<_> = surfaces
        .iter()
        .map(|faces| {
            let n = faces.iter().flatten().max().map_or(0, |x| x + 2);
            MeshInput::new(n, faces).with_spare(Counts {
                vertices: 3,
                edges: 4,
                faces: 1,
            })
        })
        .collect();
    let batch = Batch::build(&inputs).unwrap();
    let sizes = batch.layout().sizes();
    let rows = sizes.claim_words.max(sizes.rows.edges) as usize;
    let run = |read_only| {
        classify::run_sized::<1>(
            "flat_select",
            batch.words(),
            2 * rows,
            inputs.len() as u32,
            read_only,
        )
    };
    let gpu = run(true);
    assert_eq!(gpu, run(false));
    let mut expected = vec![[INVALID]; 2 * rows];
    let mut maximum = 0;
    let mut total = 0;
    for (m, (d, input)) in batch.layout().meshes().iter().zip(inputs).enumerate() {
        let n = input.vertex_count;
        let old = signature(n, input.triangles);
        let mut bids = vec![];
        let mut slots = BTreeSet::new();
        for e in 0..d.edge_count {
            let at = (d.ev + 2 * e) as usize;
            let mut pair = [batch.words()[at], batch.words()[at + 1]];
            let keep_second = match m {
                1 => pair[1] == 1,
                2 => matches!(pair[1], 1 | 2),
                _ => (e + m as u32) % 2 == 1,
            };
            if keep_second {
                pair.swap(0, 1);
            }
            let [keep, drop] = pair;
            let sorted = [keep.min(drop), keep.max(drop)];
            let slot = match m {
                0 => {
                    if matches!(sorted, [4, 5] | [6, 7]) {
                        e
                    } else {
                        INVALID
                    }
                }
                1 => {
                    if matches!(sorted, [0, 1] | [1, 2]) {
                        e
                    } else {
                        INVALID
                    }
                }
                2 => {
                    if matches!(sorted, [0, 1] | [2, 3]) {
                        e
                    } else {
                        INVALID
                    }
                }
                _ if m % 3 == 0 => e,
                _ if m % 3 == 1 && e % 3 == 0 => INVALID,
                _ => e.wrapping_mul(2654435769),
            };
            let flag = rows + (d.edge_base + e) as usize;
            expected[flag] = [0];
            if slot == INVALID || !rebuild(n, input.triangles, old, keep, drop) {
                continue;
            }
            assert!(slots.insert(slot));
            let touched: BTreeSet<_> = input
                .triangles
                .iter()
                .filter(|t| t.contains(&drop))
                .flatten()
                .map(|&v| (d.claim_base + v) as usize)
                .collect();
            for &v in &touched {
                expected[v][0] = expected[v][0].min(slot);
            }
            bids.push((pair, flag, slot, touched));
        }
        if m < 3 {
            assert_eq!(bids.len(), 2);
        }
        let mut winners = vec![];
        let mut taken = BTreeSet::new();
        for (pair, flag, slot, touched) in bids {
            if touched.iter().all(|&v| expected[v] == [slot]) {
                expected[flag] = [1];
                assert!(touched.iter().all(|&v| taken.insert(v)));
                winners.push(pair);
            }
        }
        if m < 3 {
            assert_eq!(winners.len(), if m == 2 { 2 } else { 1 });
        }
        let replay = |order: &[[u32; 2]]| {
            let mut faces = input.triangles.to_vec();
            for &[keep, drop] in order {
                assert!(rebuild(n, &faces, signature(n, &faces), keep, drop));
                faces.retain(|t| !(t.contains(&keep) && t.contains(&drop)));
                for x in faces.iter_mut().flatten() {
                    if *x == drop {
                        *x = keep;
                    }
                }
            }
            faces
        };
        let first = replay(&winners);
        if winners.len() <= 5 {
            for mut rank in 0..(1..=winners.len()).product::<usize>() {
                let mut order = winners.clone();
                for i in (1..=order.len()).rev() {
                    order.swap(i - 1, rank % i);
                    rank /= i;
                }
                assert_eq!(first, replay(&order));
            }
        }
        winners.reverse();
        assert_eq!(first, replay(&winners));
        if old[1] == 1 {
            maximum = maximum.max(winners.len());
        }
        total += winners.len();
    }
    for (i, (a, b)) in gpu.iter().zip(expected).enumerate() {
        assert_eq!(*a, b, "claim/flag word {i}");
    }
    assert!(maximum >= 3);
    println!("{total} winners, up to {maximum} on a connected surface");
}

#[test]
fn claiming_only_incident_triangles_misses_a_collision_on_a_cylinder() {
    let cylinder = cases::grid(4, 3, true, false);
    let old = signature(12, &cylinder);
    let quad = |u, v| {
        cylinder
            .iter()
            .filter(|t| t.contains(&u) && t.contains(&v))
            .flatten()
            .copied()
            .collect::<BTreeSet<_>>()
    };
    assert!(quad(4, 5).is_disjoint(&quad(6, 7)));
    assert!(rebuild(12, &cylinder, old, 4, 5));
    assert!(rebuild(12, &cylinder, old, 6, 7));
    let next: Vec<_> = cylinder
        .iter()
        .filter(|t| !(t.contains(&4) && t.contains(&5)))
        .map(|t| t.map(|v| if v == 5 { 4 } else { v }))
        .collect();
    assert!(!rebuild(12, &next, signature(12, &next), 6, 7));
}
