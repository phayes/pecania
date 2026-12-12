//! Independent bid and rebuild oracle for multiple winners per mesh.
use super::*;
use coarsen::{Job, run};
use mopmesh::workgroup::{Counts, INVALID};
use std::collections::BTreeSet;
use tests::{cases, check_round, check_unchanged, ends};

fn permute(scene: &mut Scene) {
    for (m, d) in scene.topology.layout().meshes().iter().enumerate() {
        let mut start = scene.bases[m] as usize;
        for capacity in [d.vertex_capacity, d.edge_capacity, d.face_capacity] {
            for i in 0..capacity {
                let id = capacity - 1 - i;
                scene.handles[start + i as usize] = [id, id, 20 + i];
            }
            start += capacity as usize;
        }
    }
}

pub(super) fn request(scene: &Scene, m: usize, directed: &[(u32, u32)]) -> Job {
    let d = scene.topology.layout().meshes()[m];
    let mut proposals = vec![[0; 4]; d.edge_count as usize];
    for (e, p) in proposals.iter_mut().enumerate() {
        let [a, b] = ends(scene, d, e as u32);
        for &(keep, drop) in directed {
            if (a, b) == (keep, drop) || (a, b) == (drop, keep) {
                *p = [1, 0, u32::from(b == keep), 1];
            }
        }
    }
    assert_eq!(
        proposals.iter().filter(|p| p[3] == 1).count(),
        directed.len()
    );
    Job {
        revision: d.revision,
        proposals,
    }
}

fn select(scene: &Scene, m: usize, faces: &[cases::Triangle], job: &Job) -> Vec<(u32, u32)> {
    let d = scene.topology.layout().meshes()[m];
    let signature = cases::signature(d.vertex_count, faces);
    let mut best = vec![None; d.vertex_count as usize];
    let mut bids = vec![];
    for (e, &[priority, tie, side, enabled]) in job.proposals.iter().enumerate() {
        if enabled != 1 || side > 1 {
            continue;
        }
        let [a, b] = ends(scene, d, e as u32);
        let (keep, drop) = if side == 0 { (a, b) } else { (b, a) };
        if !cases::rebuild(d.vertex_count, faces, signature, keep, drop) {
            continue;
        }
        let touched: BTreeSet<_> = faces
            .iter()
            .filter(|f| f.contains(&drop))
            .flatten()
            .copied()
            .collect();
        let key = Some((priority, tie, e));
        for &v in &touched {
            best[v as usize] = best[v as usize].max(key);
        }
        bids.push(((keep, drop), key, touched));
    }
    bids.into_iter()
        .filter_map(|(pair, key, touched)| {
            touched
                .iter()
                .all(|&v| best[v as usize] == key)
                .then_some(pair)
        })
        .collect()
}

#[test]
#[ignore = "requires a GPU adapter"]
fn many_contractions_match_rebuilt_triangles_across_workgroup_sizes() {
    let (device, queue) = support::device();
    // Both kept vertices move from the tail after removing 0 and 3.
    let strip = cases::grid(4, 2, false, false)
        .into_iter()
        .map(|t| t.map(|v| [0, 7, 6, 3, 4, 5, 2, 1][v as usize]))
        .collect();
    let mut shapes = vec![strip, cases::grid(9, 9, false, false)];
    shapes.extend(cases::inputs());
    let large = cases::grid(17, 17, false, false);
    shapes.extend([large.clone(), large]);
    let inputs: Vec<_> = shapes
        .iter()
        .enumerate()
        .map(|(m, f)| {
            let extra = u32::from(m != 0);
            let n = f.iter().flatten().max().map_or(0, |v| v + 1) + extra;
            MeshInput::new(n, f).with_spare(Counts {
                vertices: 3,
                edges: 4,
                faces: 2,
            })
        })
        .collect();
    let mut scene = Scene::new(Batch::build(&inputs).unwrap());
    permute(&mut scene);
    let mut jobs = vec![
        request(&scene, 0, &[(7, 0), (6, 3)]),
        request(&scene, 1, &[(1, 0), (41, 40)]),
    ];
    for (m, d) in scene.topology.layout().meshes().iter().enumerate().skip(2) {
        let proposals = (0..d.edge_count)
            .map(|e| {
                let seed = m.min(shapes.len() - 2) as u32;
                let hash = (e + seed).wrapping_mul(2654435769);
                if m + 1 == shapes.len() {
                    // Mix row order so unrelated regions have local maxima.
                    let score = (hash ^ (hash >> 16)).wrapping_mul(0x85ebca6b);
                    [score, 0, hash & 1, 1]
                } else if m % 4 == 0 || m + 2 == shapes.len() {
                    [INVALID, INVALID, hash & 1, 1]
                } else {
                    [hash % 11, hash % 7, hash & 1, u32::from(hash % 5 != 0)]
                }
            })
            .collect();
        jobs.push(Job {
            revision: d.revision,
            proposals,
        });
    }
    let winners: Vec<_> = jobs
        .iter()
        .enumerate()
        .map(|(m, job)| select(&scene, m, &shapes[m], job))
        .collect();
    assert_eq!((winners[0].len(), winners[1].len()), (2, 2));
    let maximum = winners.last().unwrap().len();
    let tied = winners[winners.len() - 2].len();
    assert!(tied > 0 && tied < maximum);
    println!("Connected grid with all equal bids selected {tied}");
    assert!(maximum >= 8, "expected simultaneous edits, got {maximum}");
    let total = winners.iter().map(Vec::len).sum::<usize>();
    let mut reference = None;
    for lanes in [1, 3, 64, 128, 256] {
        let (out, reports) = run(&device, &queue, &scene, &jobs, lanes);
        let sizes = out.topology.layout().sizes();
        ValidationRules::simplicial()
            .validate_packed(
                out.topology.words(),
                sizes.claim_words,
                sizes.edit_words,
                &[],
            )
            .unwrap();
        for (m, pairs) in winners.iter().enumerate() {
            let d = out.topology.layout().meshes()[m];
            let removed = shapes[m].len() as u32 - d.face_count;
            assert_eq!(
                reports[m],
                [1, u32::from(!pairs.is_empty()), pairs.len() as u32, removed],
                "mesh {m}"
            );
            if pairs.is_empty() {
                check_unchanged(&scene, &out, m);
            } else {
                check_round(&scene, &out, m, &shapes[m], pairs);
            }
        }
        assert_eq!(reports[1], [1, 1, 2, 3]); // one boundary and one interior
        for &kept in &[6u32, 7] {
            let id = scene.handles[kept as usize][0];
            assert!(out.handles[id as usize][1] < 6);
        }
        let snapshot = (
            out.topology.words().to_vec(),
            out.handles,
            out.labels,
            reports,
        );
        if let Some(first) = &reference {
            assert_eq!(first, &snapshot);
        } else {
            reference = Some(snapshot);
        }
    }
    println!("{total} simultaneous contractions per lane count, {maximum} on a connected grid");
}

#[test]
#[ignore = "requires a GPU adapter"]
fn refuse_entire_round_without_leaking_changes_between_meshes() {
    let (device, queue) = support::device();
    let grid = cases::grid(9, 9, false, false);
    let mut scene = Scene::new(Batch::build(&[MeshInput::new(81, &grid); 5]).unwrap());
    permute(&mut scene);
    let mut jobs: Vec<_> = (0..5)
        .map(|m| request(&scene, m, &[(1, 0), (41, 40)]))
        .collect();
    jobs[0].revision = 9;
    jobs[1].proposals.fill([INVALID, INVALID, 2, 1]); // invalid direction
    jobs[2].proposals.fill([INVALID, INVALID, 0, 0]); // disabled
    let d = scene.topology.layout().meshes()[3];
    let fb = (scene.bases[3] + d.vertex_capacity + d.edge_capacity) as usize;
    let id = scene.handles[fb + d.face_count as usize - 1][0];
    scene.handles[fb + id as usize][2] = INVALID;
    let (out, reports) = run(&device, &queue, &scene, &jobs, 3);
    assert_eq!(
        reports,
        [
            [3, 0, 0, 0],
            [1, 0, 0, 0],
            [1, 0, 0, 0],
            [5, 0, 0, 0],
            [1, 1, 2, 3]
        ]
    );
    for m in 0..4 {
        check_unchanged(&scene, &out, m);
    }
    check_round(&scene, &out, 4, &grid, &[(1, 0), (41, 40)]);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn two_ears_on_a_six_cycle_and_a_new_boundary_vertex() {
    let (device, queue) = support::device();
    let ring = [[0, 1, 5], [2, 3, 4], [1, 2, 4], [1, 4, 5]];
    let fan = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]];
    let inputs = [MeshInput::new(6, &ring), MeshInput::new(5, &fan)];
    let mut scene = Scene::new(Batch::build(&inputs).unwrap());
    permute(&mut scene);
    let ears = [(1, 0), (2, 3)];
    let centre = [(4, 0)];
    let jobs = [request(&scene, 0, &ears), request(&scene, 1, &centre)];
    let (out, reports) = run(&device, &queue, &scene, &jobs, 64);
    assert_eq!(reports, [[1, 1, 2, 2], [1, 1, 1, 2]]);
    check_round(&scene, &out, 0, &ring, &ears);
    check_round(&scene, &out, 1, &fan, &centre);
    // Vertex 4 moved into row 0. Its new seed leaves along the
    // boundary with a face on its left and none on its right.
    let d = out.topology.layout().meshes()[1];
    let words = out.topology.words();
    let seed = words[d.ve as usize];
    assert_eq!(words[(d.ev + seed) as usize], 0);
    assert!(words[(d.ef + seed) as usize] < d.face_count);
    assert_eq!(words[(d.ef + (seed ^ 1)) as usize], INVALID);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn bad_job_ranges_and_short_scratch_never_publish() {
    let (device, queue) = support::device();
    let grid = cases::grid(4, 4, false, false);
    let scene = Scene::new(Batch::build(&[MeshInput::new(16, &grid)]).unwrap());
    let job = request(&scene, 0, &[(1, 0)]);
    let base = 3 * scene.handles.len() as u32;
    let words = base as usize + 4 * job.proposals.len();
    // A short table, the first header mistaken for a proposal, a base
    // whose tripled address wraps, and one missing order word.
    for (rows, first, length) in [
        (0, 2, words),
        (0, 0, words),
        (0x5555_5556, 1, words),
        (INVALID - 2, 1, words),
        (0, 1, words - 1),
    ] {
        let mut records = vec![[rows, 0, first, base]];
        records.extend_from_slice(&job.proposals);
        let (out, reports) = execute(
            &device,
            &queue,
            &scene,
            &records,
            3,
            "coarsen",
            Some(length),
        );
        assert_eq!(reports, [[4, 0, 0, 0]]);
        check_unchanged(&scene, &out, 0);
    }
    let (out, reports) = run(&device, &queue, &scene, &[job], 3);
    assert_eq!(reports[0][2], 1);
    check_round(&scene, &out, 0, &grid, &[(1, 0)]);
}
