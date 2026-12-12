//! Check every placement verdict on disks with an independently built
//! ordered boundary. The shader walks the packed fan in stored order.
use super::*;
use mopmesh::workgroup::{Counts, INVALID};
use tests::ends;

fn inspect(scene: &Scene, lanes: u32) -> Vec<[u32; 4]> {
    inspect_with_revision_offset(scene, lanes, 0)
}

fn inspect_with_revision_offset(scene: &Scene, lanes: u32, offset: u32) -> Vec<[u32; 4]> {
    let (device, queue) = support::device();
    let gpu = GpuBatch::upload(&device, &scene.topology).unwrap();
    let attributes = storage(&device, "projected coordinates and locks", &scene.labels);
    let mut rows = vec![[0; 4]; scene.bases.len()];
    for (m, d) in scene.topology.layout().meshes().iter().enumerate() {
        rows[m] = [
            scene.bases[m],
            d.revision.wrapping_add(offset),
            rows.len() as u32,
            0,
        ];
        rows.resize(rows.len() + d.edge_count as usize, [70, 11, 1, 1]);
    }
    let proposals = storage(&device, "diagnostics", &rows);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("projected locks and winding"),
        source: wgpu::ShaderSource::Wgsl(support::shader("simplify").into()),
    });
    let inspect = Kernel::new(
        &device,
        &module,
        "inspect",
        Some(WorkgroupConfig::linear(lanes)),
    )
    .bind(&[(0, gpu.mesh()), (1, &attributes), (2, &proposals)]);
    let mut encoder = device.create_command_encoder(&Default::default());
    inspect.encode(&mut encoder, scene.bases.len() as u32);
    let words = support::finish(&device, &queue, encoder, &[&proposals]);
    let result = take::<[u32; 4]>(&mut words.as_slice(), rows.len());
    assert_eq!(&result[..scene.bases.len()], &rows[..scene.bases.len()]);
    result
}

#[test]
#[ignore = "requires a GPU adapter"]
fn stale_diagnostic_request_invalidates_every_old_proposal() {
    let scene = Scene::new(Batch::build(&[MeshInput::new(3, &[[0, 1, 2]])]).unwrap());
    let results = inspect_with_revision_offset(&scene, 3, 1);
    assert_eq!(&results[1..], &[[INVALID; 4]; 3]);
}

fn orient([x, y]: [i32; 2], [u, v]: [i32; 2], [p, q]: [i32; 2]) -> i128 {
    (u as i128 - x as i128) * (q as i128 - y as i128)
        - (v as i128 - y as i128) * (p as i128 - x as i128)
}

fn check(b: [i32; 2], x: [i32; 2], y: [i32; 2], a: [i32; 2]) -> u32 {
    for axis in 0..2 {
        let values = [b, x, y, a].map(|p| i64::from(p[axis]));
        if values.iter().max().unwrap() - values.iter().min().unwrap() > i64::from(i32::MAX) {
            return 64;
        }
    }
    let old = orient(b, x, y);
    let next = orient(a, x, y);
    if old == 0 || next == 0 {
        128
    } else if old.signum() != next.signum() {
        256
    } else {
        0
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn projected_placement_checks_the_whole_fan_and_preserves_features() {
    // Directions from the centre to a convex corner can degenerate or
    // invert another triangle. Moving to the notch is safe.
    let mut all_faces = vec![];
    let mut sites = vec![];
    let mut protections = vec![];
    for &mid in &[2i32, 4, 6] {
        for &scale in &[1, 170_000_000, 260_000_000] {
            for reverse in [false, true] {
                for policy in 0..9 {
                    let ring = [
                        [mid, 0],
                        [4, 4],
                        [0, 4],
                        [-4, 4],
                        [-4, 0],
                        [-4, -4],
                        [0, -4],
                        [4, -4],
                        [0, 0],
                    ]
                    .map(|q| q.map(|x| x * scale));
                    let faces: Vec<_> = (0..8u32)
                        .map(|i| {
                            let mut t = [8, i, (i + 1) % 8];
                            if reverse {
                                t.swap(0, 1);
                            }
                            t.rotate_left(i as usize % 3);
                            t
                        })
                        .collect();
                    sites.push(ring);
                    all_faces.push(faces);
                    protections.push(policy);
                }
            }
        }
    }
    let inputs: Vec<_> = all_faces
        .iter()
        .map(|f| {
            MeshInput::new(9, f).with_spare(Counts {
                vertices: 2,
                edges: 3,
                faces: 4,
            })
        })
        .collect();
    let mut scene = Scene::new(Batch::build(&inputs).unwrap());
    let mut expected = vec![];
    for (m, d) in scene.topology.layout().meshes().iter().enumerate() {
        let vb = scene.bases[m] as usize;
        let eb = vb + d.vertex_capacity as usize;
        let fb = eb + d.edge_capacity as usize;
        let ring = sites[m];
        let policy = protections[m];
        for (i, [x, y]) in ring.into_iter().enumerate() {
            scene.labels[vb + i] = [x as u32, y as u32, 12345, 0];
        }
        scene.labels[eb..eb + d.edge_count as usize].fill([0; 4]);
        scene.labels[fb..fb + d.face_count as usize].fill([0; 4]);
        let mut block = 0;
        match policy {
            1 => {
                scene.labels[vb + 8][3] = 1;
                block = 4;
            }
            2 => {
                scene.labels[vb][3] = 1;
            } // a pinned neighbour may stay
            3 => {
                scene.labels[vb + 6][3] = 2;
                block = 8;
            }
            4 => {
                scene.labels[vb + 8][3] = 2;
                block = 8;
            }
            5 | 6 => {
                let target = if policy == 5 { [6, 8] } else { [0, 1] };
                let edge = (0..d.edge_count)
                    .find(|&e| {
                        let [a, b] = ends(&scene, *d, e);
                        [a.min(b), a.max(b)] == target
                    })
                    .unwrap();
                scene.labels[eb + edge as usize][0] = 42;
                if policy == 5 {
                    block = 16;
                }
            }
            7 => {
                scene.labels[fb + 3][1] = 1;
                block = 32;
            }
            8 => {
                scene.labels[vb + 8][3] = 3;
                scene.labels[fb][1] = 1;
                block = 4 | 8 | 32;
            }
            _ => {}
        }
        for e in 0..d.edge_count {
            let [a, b] = ends(&scene, *d, e);
            let status = |keep: u32, drop: u32| {
                if drop != 8 {
                    return 2;
                }
                let mut mask = block;
                for i in 0..8 {
                    let j = (i + 1) % 8;
                    if i == keep || j == keep {
                        continue;
                    }
                    mask |= check(
                        ring[8],
                        ring[i as usize],
                        ring[j as usize],
                        ring[keep as usize],
                    );
                }
                mask
            };
            expected.push([status(a, b), status(b, a), 0, 0]);
        }
    }
    let mut coverage = 0;
    let mut allowed = 0;
    for &[a, b, _, _] in &expected {
        coverage |= a | b;
        allowed += usize::from(a == 0) + usize::from(b == 0);
    }
    assert_eq!(coverage, 510);
    assert!(allowed > 0);
    for lanes in [3, 64, 256] {
        let result = inspect(&scene, lanes);
        for (i, (got, want)) in result[inputs.len()..].iter().zip(&expected).enumerate() {
            assert_eq!(got, want, "case {} edge {}", i / 16, i % 16);
        }
    }
    println!(
        "{} directed placements, {allowed} accepted",
        expected.len() * 2
    );
}

fn directed(scene: &Scene, results: &[[u32; 4]], m: usize, keep: u32, drop: u32) -> u32 {
    let d = scene.topology.layout().meshes()[m];
    let base = results[m][2] as usize;
    for e in 0..d.edge_count {
        match ends(scene, d, e) {
            [a, b] if [a, b] == [keep, drop] => return results[base + e as usize][0],
            [a, b] if [a, b] == [drop, keep] => return results[base + e as usize][1],
            _ => {}
        }
    }
    panic!("missing directed edge");
}

#[test]
#[ignore = "requires a GPU adapter"]
fn exact_sign_by_one_and_signed_difference_limits_on_both_axes() {
    let faces = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]];
    let mut fixtures = vec![];
    let n = 1_000_000_000i32;
    for (x, verdict) in [([n, n - 1], 0), ([n + 1, n], 256)] {
        let polygon = [
            [0, 0],
            x,
            [2 * n + 1, 2 * n - 1],
            [0, 2 * n],
            [n / 2, 1_500_000_000],
        ];
        assert_eq!(
            orient(polygon[0], x, polygon[2]),
            if verdict == 0 { 1 } else { -1 }
        );
        fixtures.push((polygon, verdict));
    }
    for flip in [false, true] {
        for (left, right, verdict) in [
            (i32::MIN, -1, 0),
            (i32::MIN, 0, 64),
            (0, i32::MAX, 0),
            (-1, i32::MAX, 64),
            (i32::MIN, i32::MAX, 64),
        ] {
            let polygon = [[left, 0], [right, 0], [right, 8], [left, 8], [left + 3, 4]];
            fixtures.push((
                polygon.map(|[x, y]| if flip { [y, x] } else { [x, y] }),
                verdict,
            ));
        }
    }
    // One pre-existing triangle has zero area, even though the proposed
    // triangle is positive. This is an intentionally invalid embedding.
    fixtures.push(([[0, 0], [4, 0], [4, 4], [0, 4], [4, 2]], 128));
    let mut scene =
        Scene::new(Batch::build(&vec![MeshInput::new(5, &faces); fixtures.len()]).unwrap());
    scene.labels.fill([0; 4]);
    for (m, (positions, _)) in fixtures.iter().enumerate() {
        for (v, &[x, y]) in positions.iter().enumerate() {
            scene.labels[scene.bases[m] as usize + v] = [x as u32, y as u32, 0, 0];
        }
    }
    let results = inspect(&scene, 3);
    for (m, (_, want)) in fixtures.iter().enumerate() {
        assert_eq!(directed(&scene, &results, m, 0, 4), *want, "case {m}");
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn a_pinned_hole_vertex_keeps_the_feature_and_material_when_a_spoke_merges() {
    let (device, queue) = support::device();
    let positions = [
        [0, 0],
        [12, 0],
        [12, 12],
        [0, 12],
        [4, 4],
        [8, 4],
        [8, 8],
        [4, 8],
        [4, 3],
    ];
    let mut faces = vec![[0, 1, 5], [0, 5, 8], [5, 4, 8], [4, 0, 8]];
    for i in 1..4 {
        let j = (i + 1) % 4;
        faces.extend([[i, j, j + 4], [i, j + 4, i + 4]]);
    }
    let mut scene = Scene::new(Batch::build(&[MeshInput::new(9, &faces); 3]).unwrap());
    scene.labels.fill([0; 4]);
    for (m, &d) in scene.topology.layout().meshes().iter().enumerate() {
        let vb = scene.bases[m] as usize;
        let eb = vb + d.vertex_capacity as usize;
        let fb = eb + d.edge_capacity as usize;
        for (i, &[x, y]) in positions.iter().enumerate() {
            scene.labels[vb + i] = [x as u32, y as u32, i as u32, 0];
        }
        scene.labels[vb + 5][3] = if m == 1 { 2 } else { 1 };
        for e in 0..d.edge_count {
            let [a, b] = ends(&scene, d, e);
            if [a.min(b), a.max(b)] == [4, 5] {
                scene.labels[eb + e as usize][0] = 42;
            }
        }
        scene.labels[fb + 2][1] = u32::from(m == 2); // lock only a deleted face
        for i in 0..faces.len() {
            scene.labels[fb + i][0] = 7;
        }
    }
    let decisions = inspect(&scene, 64);
    let jobs: Vec<_> = [0, 8, 32]
        .into_iter()
        .enumerate()
        .map(|(m, mask)| {
            let blocked = directed(&scene, &decisions, m, 5, 8);
            assert_eq!(blocked, mask);
            if blocked == 0 {
                coarsen_tests::request(&scene, m, &[(5, 8)])
            } else {
                coarsen_tests::request(&scene, m, &[])
            }
        })
        .collect();
    let (out, results) = coarsen::run(&device, &queue, &scene, &jobs, 3);
    assert_eq!(results, [[1, 1, 1, 2], [1, 0, 0, 0], [1, 0, 0, 0]]);
    tests::check_round(&scene, &out, 0, &faces, &[(5, 8)]);
    tests::check_unchanged(&scene, &out, 1);
    tests::check_unchanged(&scene, &out, 2);
    let d = out.topology.layout().meshes()[0];
    let mut edge_labels = vec![];
    for e in 0..d.edge_count {
        let feature = out.labels[(d.vertex_capacity + e) as usize][0];
        if feature != 0 {
            let [a, b] = ends(&out, d, e);
            edge_labels.push(([a.min(b), a.max(b)], feature));
        }
    }
    assert_eq!(edge_labels, [([4, 5], 42)]);
    let words = out.topology.words();
    let mut area = 0;
    for f in 0..d.face_count {
        assert_eq!(
            out.labels[(d.vertex_capacity + d.edge_capacity + f) as usize][0],
            7
        );
        let [a, b, c] = [0u32, 1, 2].map(|k| {
            let w = words[(d.fe + 3 * f + k) as usize];
            positions[words[(d.ev + w) as usize] as usize]
        });
        let det = orient(a, b, c);
        assert!(det > 0);
        area += det;
    }
    assert_eq!(area, 2 * (12 * 12 - 4 * 4));
}
