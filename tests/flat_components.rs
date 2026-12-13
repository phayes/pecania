//! Compare Rust and WESL component consumers with independent flood fills.
#[cfg(feature = "workgroup-gpu")]
#[path = "../examples/support/workgroup.rs"]
#[allow(dead_code)]
mod app;
#[cfg(feature = "workgroup-gpu")]
#[path = "support/read_shader.rs"]
mod read_shader;
use mopmesh::workgroup::{Batch, ComponentReport as Report, Counts, INVALID, MeshInput};
#[cfg(feature = "workgroup-gpu")]
use {
    app::{Kernel, finish, storage},
    mopmesh::workgroup::HEADER_WORDS,
    workgroup::config::WorkgroupConfig,
};

const PAD: u32 = 0xdeadbeef;

// Read only the original triangle soup, in local vertex order.
fn flood(input: MeshInput<'_>) -> (Vec<u32>, u32, Vec<u32>) {
    let n = input.vertex_count as usize;
    let mut neighbors = vec![Vec::new(); n];
    for triangle in input.triangles {
        for &v in triangle {
            neighbors[v as usize].extend_from_slice(triangle);
        }
    }
    let mut labels = vec![INVALID; n];
    let mut count = 0;
    for v in 0..input.vertex_count {
        if labels[v as usize] == INVALID {
            count += 1;
            let mut stack = vec![v];
            labels[v as usize] = v;
            while let Some(next) = stack.pop() {
                for &w in &neighbors[next as usize] {
                    if labels[w as usize] == INVALID {
                        labels[w as usize] = v;
                        stack.push(w);
                    }
                }
            }
        }
    }
    let mut faces = vec![0; n];
    for &[_, _, c] in input.triangles {
        faces[labels[c as usize] as usize] += 1;
    }
    (labels, count, faces)
}

fn strip(ids: &[u32]) -> Vec<[u32; 3]> {
    ids.windows(3)
        .enumerate()
        .map(|(i, t)| {
            if i % 2 == 0 {
                [t[0], t[1], t[2]]
            } else {
                [t[1], t[0], t[2]]
            }
        })
        .collect()
}

// Model each contraction by chasing parent chains serially, independently
// of the GPU's strided pointer jumps. Check the two bounds used by WESL.
fn model(n: u32, edges: &[[u32; 2]]) -> (Vec<u32>, u32) {
    let mut labels: Vec<_> = (0..n).collect();
    let mut rounds = 0;
    loop {
        let mut choice = vec![INVALID; n as usize];
        for &[a, b] in edges {
            let x = labels[a as usize];
            let y = labels[b as usize];
            if x != y {
                choice[x as usize] = choice[x as usize].min(y);
                choice[y as usize] = choice[y as usize].min(x);
            }
        }
        let mut parent: Vec<_> = (0..n).collect();
        let mut joined = 0;
        for (i, &next) in choice.iter().enumerate() {
            if next != INVALID && !(choice[next as usize] == i as u32 && next > i as u32) {
                parent[i] = next;
                joined += 1;
            }
        }
        if joined == 0 {
            return (labels, rounds);
        }
        rounds += 1;
        assert!(rounds <= n.ilog2());
        // Check the shader's paired jumps against a full serial walk.
        // Paths on two to six vertices include exact powers of four
        // and the first depth beyond them.
        let mut jumps: Vec<_> = labels.iter().map(|&r| parent[r as usize]).collect();
        let mut left = joined - 1;
        while left > 0 {
            for _ in 0..2 {
                jumps = jumps.iter().map(|&r| jumps[r as usize]).collect();
            }
            left >>= 2;
        }
        for root in &mut labels {
            let mut depth = 0;
            while *root != parent[*root as usize] {
                *root = parent[*root as usize];
                depth += 1;
                assert!(depth <= joined);
            }
        }
        assert_eq!(jumps, labels);
    }
}

#[test]
fn every_small_graph_contracts_to_its_minima() {
    for n in 0u32..=6 {
        let pairs = (0..n)
            .flat_map(|v| (0..v).map(move |w| [v, w]))
            .collect::<Vec<_>>();
        for mask in 0..1u32 << pairs.len() {
            let edges = pairs
                .iter()
                .enumerate()
                .filter_map(|(i, &e)| (mask & (1 << i) != 0).then_some(e))
                .collect::<Vec<_>>();
            // One-edge propagation to a fixed point is slow but simple.
            let mut expected = (0..n).collect::<Vec<_>>();
            for _ in 0..n {
                for &[a, b] in &edges {
                    let label = expected[a as usize].min(expected[b as usize]);
                    expected[a as usize] = label;
                    expected[b as usize] = label;
                }
            }
            assert_eq!(model(n, &edges).0, expected);
        }
    }
}

fn cases() -> (Batch, Vec<u32>, Vec<u32>, Vec<Report>) {
    let mut fixtures = vec![
        (0, vec![]),
        (1, vec![]),
        (2, vec![]),
        (133, vec![]),
        (3, vec![[2, 0, 1], [0, 2, 1]]),
        // A closed component, an open component and two isolated vertices.
        (
            9,
            vec![[8, 2, 5], [8, 3, 2], [2, 3, 5], [5, 3, 8], [4, 7, 0]],
        ),
    ];
    // The second round joins one remaining pair of sets. All children
    // must follow their old root even though no jumps are needed.
    let two_rounds = fixtures.len();
    fixtures.push((6, strip(&[0, 2, 4, 5, 3, 1])));
    let mut seed = 17u32;
    for n in [5, 7, 15, 63, 64, 65, 257, 1025] {
        let mut ids = (0..n).collect::<Vec<_>>();
        fixtures.push((n, strip(&ids)));
        ids.reverse();
        fixtures.push((n, strip(&ids)));
        // Different permutations force different numbers of contractions.
        for _ in 0..3 {
            for i in (1..ids.len()).rev() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ids.swap(i, seed as usize % (i + 1));
            }
            fixtures.push((n, strip(&ids)));
        }
        let disc = (0..n - 1)
            .map(|i| [n - 1, i, (i + 1) % (n - 1)])
            .collect::<Vec<_>>();
        fixtures.push((n, disc.iter().map(|t| t.map(|v| (v + 1) % n)).collect()));
        fixtures.push((n, disc));
    }
    // Two differently numbered strips, a disc and interleaved isolated
    // vertices. The disc contracts immediately. The strips finish later.
    let strip_a = (0..129).map(|v| v * 4).collect::<Vec<_>>();
    let strip_b = (0..129)
        .map(|v| ((53 * v) % 129) * 4 + 1)
        .collect::<Vec<_>>();
    let mut mixed = strip(&strip_a);
    mixed.extend(strip(&strip_b));
    mixed.extend((0..128).map(|v| [514, v * 4 + 2, ((v + 1) % 128) * 4 + 2]));
    fixtures.push((516, mixed));
    let inputs = fixtures
        .iter()
        .map(|(n, t)| {
            MeshInput::new(*n, t).with_spare(Counts {
                vertices: 2,
                ..Default::default()
            })
        })
        .collect::<Vec<_>>();
    let batch = Batch::build(&inputs).unwrap();
    let rows = batch.layout().sizes().rows.vertices as usize;
    let mut expected = vec![PAD; rows];
    let mut counts = vec![PAD; rows];
    let mut expected_reports = Vec::new();
    for (m, &input) in inputs.iter().enumerate() {
        let d = batch.layout().meshes()[m];
        let base = d.vertex_base as usize;
        let end = base + d.vertex_count as usize;
        let (labels, components, faces) = flood(input);
        let cpu = batch.mesh(m).unwrap().connected_components().unwrap();
        assert_eq!(cpu.labels(), labels);
        assert_eq!(cpu.count(), components);
        expected[base..end].copy_from_slice(&labels);
        counts[base..end].copy_from_slice(&faces);
        let (modeled, rounds) = model(input.vertex_count, batch.mesh(m).unwrap().edges());
        assert_eq!(modeled, labels);
        expected_reports.push(Report::Ready {
            revision: 0,
            vertices: input.vertex_count,
            components,
            rounds,
        });
    }
    assert!(matches!(
        expected_reports[two_rounds],
        Report::Ready { rounds: 2, .. }
    ));
    assert!(matches!(
        expected_reports.last(),
        Some(Report::Ready { rounds: 3.., .. })
    ));
    (batch, expected, counts, expected_reports)
}

#[test]
fn cpu_labels_and_round_model_match_flood_fill() {
    cases();
}

#[cfg(feature = "workgroup-gpu")]
#[test]
#[ignore = "requires a GPU adapter"]
fn labels_and_surface_counts_match_flood_fill_across_numberings() {
    let (device, queue) = app::device();
    let module = read_shader::read_shader(&device, "workgroup_components");
    let (batch, expected, counts, expected_reports) = cases();
    let rows = expected.len();
    let gpu = batch.upload(&device).unwrap();
    let pass = gpu.connected_components().unwrap();
    let sentinel = vec![PAD; rows];
    let temp = storage(&device, "temp", &sentinel);
    let hist = storage(&device, "face counts", &sentinel);
    let mut read = pass.prepare_readback().unwrap();
    for (name, lanes) in [
        ("rust", 64),
        ("label", 1),
        ("label", 3),
        ("count_faces", 64),
        ("count_faces", 7),
    ] {
        let mut encoder = device.create_command_encoder(&Default::default());
        for buffer in [pass.labels(), &temp, &hist] {
            queue.write_buffer(buffer, 0, bytemuck::cast_slice(&sentinel));
        }
        encoder.clear_buffer(pass.reports(), 0, None);
        if name == "rust" {
            pass.encode(&mut encoder);
        } else {
            let kernel = Kernel::new(
                &device,
                &module,
                name,
                Some(WorkgroupConfig::linear(lanes).with_scratch_words(lanes)),
            );
            let mut bindings = vec![
                (0, gpu.mesh()),
                (1, pass.labels()),
                (2, &temp),
                (3, pass.reports()),
            ];
            if name == "count_faces" {
                bindings.push((4, &hist));
            }
            kernel
                .bind(&bindings)
                .encode(&mut encoder, expected_reports.len() as u32);
        }
        read.encode(&mut encoder).unwrap();
        let results = finish(&device, &queue, encoder, &[pass.labels(), &temp, &hist]);
        let reports = pollster::block_on(read.readback()).unwrap();
        assert_eq!(reports, expected_reports, "{name}, {lanes} lanes");
        for (m, d) in batch.layout().meshes().iter().enumerate() {
            assert!(reports[m].matches(d));
            let start = d.vertex_base as usize;
            let end = start + d.vertex_count as usize;
            assert_eq!(
                results[start..end],
                expected[start..end],
                "{name}, {lanes} lanes, mesh {m}"
            );
            assert_eq!(results[end..end + 2], [PAD; 2]);
            assert_eq!(results[rows + end..rows + end + 2], [PAD; 2]);
        }
        if name == "count_faces" {
            assert_eq!(results[2 * rows..], counts);
        }
    }
    // Scratch accounting also applies to empty and singleton meshes.
    let mut encoder = device.create_command_encoder(&Default::default());
    Kernel::new(
        &device,
        &module,
        "label",
        Some(WorkgroupConfig::linear(3).with_scratch_words(2)),
    )
    .bind(&[
        (0, gpu.mesh()),
        (1, pass.labels()),
        (2, &temp),
        (3, pass.reports()),
    ])
    .encode(&mut encoder, expected_reports.len() as u32);
    read.encode(&mut encoder).unwrap();
    finish(&device, &queue, encoder, &[pass.reports()]);
    assert_eq!(
        pollster::block_on(read.readback()).unwrap(),
        vec![Report::InsufficientScratch { missing_words: 1 }; expected_reports.len()]
    );
}

#[cfg(feature = "workgroup-gpu")]
#[test]
#[ignore = "requires a GPU adapter"]
fn per_mesh_refusals_revision_and_recovery_on_the_same_pass() {
    let (device, queue) = app::device();
    let module = read_shader::read_shader(&device, "workgroup_components");
    let inputs = [
        MeshInput::new(5, &[[4, 1, 2]]),
        MeshInput::new(3, &[[2, 0, 1]]),
    ];
    let batch = Batch::build(&inputs).unwrap();
    let gpu = batch.upload(&device).unwrap();
    let pass = gpu.connected_components().unwrap();
    let temp = storage(&device, "complete", &[PAD; 8]);
    let short = storage(&device, "short", &[PAD; 7]);
    let visible = storage(&device, "current", &[PAD; 2]);
    let config = |size| Some(WorkgroupConfig::linear(3).with_scratch_words(size));
    let check = Kernel::new(&device, &module, "check_labels", config(3)).bind(&[
        (0, gpu.mesh()),
        (3, pass.reports()),
        (5, &visible),
    ]);
    let record = || device.create_command_encoder(&Default::default());
    let inspect = |mut encoder: mopmesh::wgpu::CommandEncoder, valid: [u32; 2]| {
        check.encode(&mut encoder, 2u32);
        let data = finish(&device, &queue, encoder, &[&visible, pass.reports()]);
        let mut words = data.as_slice();
        assert_eq!(app::take::<u32>(&mut words, 2), valid);
        words
            .as_chunks::<{ Report::WORDS }>()
            .0
            .iter()
            .map(|s| Report::from_words(s).unwrap())
            .collect::<Vec<_>>()
    };
    let mut encoder = record();
    pass.encode(&mut encoder);
    let ready = inspect(encoder, [1, 1]);
    let refused = [ready[0], Report::Refused];
    for (scratch, labels, work, valid, expected) in [
        (3, &short, &temp, [1, 0], refused),
        (3, pass.labels(), &short, [1, 0], refused),
        (
            2,
            pass.labels(),
            &temp,
            [0, 0],
            [Report::InsufficientScratch { missing_words: 1 }; 2],
        ),
        (3, pass.labels(), &temp, [1, 1], [ready[0], ready[1]]),
    ] {
        let mut encoder = record();
        Kernel::new(&device, &module, "label", config(scratch))
            .bind(&[(0, gpu.mesh()), (1, labels), (2, work), (3, pass.reports())])
            .encode(&mut encoder, 2u32);
        assert_eq!(inspect(encoder, valid), expected);
    }
    // A bad live count is confined to its slot.
    queue.write_buffer(
        gpu.mesh(),
        4 * (HEADER_WORDS + 3) as u64,
        &6u32.to_le_bytes(),
    );
    let mut encoder = record();
    pass.encode(&mut encoder);
    assert_eq!(inspect(encoder, [0, 1]), [Report::Refused, ready[1]]);
    queue.write_buffer(gpu.mesh(), 0, bytemuck::cast_slice(batch.words()));
    let mut encoder = record();
    pass.encode(&mut encoder);
    assert_eq!(inspect(encoder, [1, 1]), ready);

    // Keep all counts but reconnect the first triangle to other vertices.
    let next = Batch::build(&[MeshInput::new(5, &[[3, 4, 0]]), inputs[1]]).unwrap();
    let mut words = next.words().to_vec();
    words[HEADER_WORDS + 12] = 3;
    queue.write_buffer(gpu.mesh(), 0, bytemuck::cast_slice(&words));
    assert_eq!(inspect(record(), [0, 1]), ready);
    let mut encoder = record();
    pass.encode(&mut encoder);
    let after = inspect(encoder, [1, 1]);
    assert!(matches!(
        after[0],
        Report::Ready {
            revision: 3,
            components: 3,
            ..
        }
    ));
    assert_eq!(after[1], ready[1]);
    let labels = finish(&device, &queue, record(), &[pass.labels()]);
    assert_eq!(labels, [0, 1, 2, 0, 0, 0, 0, 0]);
}

#[cfg(feature = "workgroup-gpu")]
#[test]
#[ignore = "requires a GPU adapter"]
fn cut_patches_and_attribute_barriers() {
    use mopmesh::workgroup::RegionReport;
    let (device, queue) = app::device();
    let oct = [
        [4, 0, 1],
        [4, 1, 2],
        [4, 2, 3],
        [4, 3, 0],
        [5, 1, 0],
        [5, 2, 1],
        [5, 3, 2],
        [5, 0, 3],
    ];
    let band = strip(&(0..259).collect::<Vec<_>>());
    let shell = MeshInput::new(6, &oct).with_spare(Counts {
        edges: 3,
        faces: 2,
        ..Default::default()
    });
    let batch = Batch::build(&[
        shell,
        shell,
        shell,
        shell,
        MeshInput::new(259, &band),
        MeshInput::new(0, &[]),
    ])
    .unwrap();
    let mut marks = vec![0u32; batch.layout().sizes().rows.edges as usize];
    let expected = [
        vec![0; 8],                   // uncut
        vec![0, 0, 0, 0, 4, 4, 4, 4], // closed equator
        vec![0; 8],                   // open cut, one link left
        vec![0, 0, 2, 2, 4, 4, 6, 6], // two materials split at a UV seam
        (0..257).map(|f| (f / 17) * 17).collect(),
        vec![],
    ];
    for (m, want) in expected.iter().enumerate() {
        let view = batch.mesh(m).unwrap();
        let desc = batch.layout().meshes()[m];
        for (e, &[x, y]) in view.edges().iter().enumerate() {
            let (a, b) = (x.min(y), x.max(y));
            let mark = match m {
                1 if b < 4 => 1,
                2 if b < 4 && [a, b] != [0, 1] => 1,
                3 if b < 4 => 2,            // material ID changes across the equator
                3 if a == 0 || a == 2 => 4, // discontinuous UVs along both poles
                4 if b == a + 1 && a % 17 == 0 => 8,
                _ => 0,
            };
            marks[desc.edge_base as usize + e] = mark;
        }
        let cpu = view
            .face_regions(|e| marks[(desc.edge_base + e) as usize] != 0)
            .unwrap();
        assert_eq!(cpu.labels(), want, "mesh {m}");
    }
    let gpu = batch.upload(&device).unwrap();
    let mask = storage(&device, "edge marks", &marks);
    assert!(
        gpu.face_regions(&storage(&device, "short", &[1u32]))
            .is_err()
    );
    let query = gpu.face_regions(&mask).unwrap();
    let mut e = device.create_command_encoder(&Default::default());
    query.encode(&mut e);
    let results = finish(&device, &queue, e, &[query.reports(), query.labels()]);
    let (reports, labels) = results.split_at(6 * expected.len());
    for (m, want) in expected.iter().enumerate() {
        let d = &batch.layout().meshes()[m];
        let report =
            RegionReport::from_bytes(bytemuck::cast_slice(&reports[6 * m..][..6])).unwrap();
        assert!(report.matches(d));
        let RegionReport::Ready { regions, .. } = report else {
            panic!()
        };
        assert_eq!(
            regions as usize,
            want.iter().collect::<std::collections::BTreeSet<_>>().len()
        );
        assert_eq!(
            &labels[d.face_base as usize..][..want.len()],
            want,
            "mesh {m}"
        );
    }
    queue.write_buffer(&mask, 0, bytemuck::cast_slice(&vec![u32::MAX; marks.len()]));
    let mut e = device.create_command_encoder(&Default::default());
    query.encode(&mut e);
    let results = finish(&device, &queue, e, &[query.labels()]);
    for d in batch.layout().meshes() {
        for f in 0..d.face_count {
            assert_eq!(results[(d.face_base + f) as usize], f);
        }
    }
}

#[test]
fn split_fan_never_connects_through_its_center() {
    let fan = [[4, 0, 1], [4, 1, 2], [4, 2, 3], [4, 3, 0]];
    let batch = Batch::build(&[MeshInput::new(5, &fan)]).unwrap();
    let view = batch.mesh(0).unwrap();
    let a = view.edge_between(4, 0).unwrap();
    let b = view.edge_between(4, 2).unwrap();
    for (marks, want) in [
        (vec![], [0; 4]),
        (vec![a], [0; 4]),
        (vec![a, b], [0, 0, 2, 2]),
    ] {
        assert_eq!(
            view.face_regions(|e| marks.contains(&e)).unwrap().labels(),
            want
        );
    }
    assert_eq!(view.face_regions(|_| true).unwrap().count(), 4);
}
