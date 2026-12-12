//! Compare the GPU's per-corner prefixes with direct CPU tuple comparisons.
use super::*;
use wgpu::util::DeviceExt;

fn key_buffer(device: &wgpu::Device, keys: &[[u32; 2]]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("priority and stable tie key"),
        contents: bytemuck::cast_slice(keys),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

fn key_table(batch: &FlatBatch, key: impl Fn(usize, u32, [u32; 2]) -> [u32; 2]) -> Vec<[u32; 2]> {
    let mut keys = vec![
        [DIRTY; 2];
        batch
            .descs
            .iter()
            .map(|d| d.edge_base + d.edge_capacity)
            .max()
            .unwrap()
            .max(1) as usize
    ];
    for (i, d) in batch.descs.iter().enumerate() {
        for e in 0..d.edge_count {
            let at = (d.ev + 2 * e) as usize;
            keys[(d.edge_base + e) as usize] = key(i, e, [batch.words[at], batch.words[at + 1]]);
        }
    }
    keys
}

fn check(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    kernel: &FlipKernel,
    inputs: &[Input],
    batch: &FlatBatch,
    keys: &[[u32; 2]],
    params: Params,
) -> Vec<u32> {
    let gpu = GpuBatch::upload(device, batch, DIRTY);
    let buffer = key_buffer(device, keys);
    let mut encoder = device.create_command_encoder(&Default::default());
    gpu.encode_with_input(device, &mut encoder, kernel, params, &buffer);
    queue.submit([encoder.finish()]);
    let edits = read_words(device, queue, &gpu.edits);
    let words = read_words(device, queue, &gpu.mesh);
    let mut meshes = models(batch);
    for (m, (d, mesh)) in batch.descs.iter().zip(&mut meshes).enumerate() {
        let ok = d.edge_count == 0 || (d.edge_base + d.edge_count) as usize <= keys.len();
        assert_eq!(edits[d.edit_base as usize + 14], u32::from(ok));
        let rank = |e| {
            let [priority, tie] = keys[(d.edge_base + e) as usize];
            [priority, tie, e]
        };
        let (expected, counts) = model::pass_by(
            mesh,
            &mut |_, _| true,
            rank,
            if ok { params.rounds } else { 0 },
            params.fan_limit,
        );
        assert_eq!(statuses(&edits, d), expected, "mesh {m}");
        let r = results(&edits, d);
        assert_eq!(r.last, counts, "mesh {m}");
        assert_eq!((r.passes, r.flips_total), (1, counts.flipped));
        assert_eq!(
            (r.converged, r.settled),
            (counts.requested == 0, counts.settled())
        );
    }
    assert_eq!(words, expected_words(batch, &meshes));
    check_valid(batch, inputs, &words);
    gpu.assert_valid(device, queue);
    edits
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_ranked_matches_tuple_maxima_even_on_duplicate_keys_and_missing_rows() {
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let mut inputs = mixed();
    // Keep the one-lane shader small enough for a real device. Include
    // closed surfaces, holes, spare capacity, empty and disconnected meshes.
    inputs.retain(|input| input.triangles.len() < 600);
    let batch = build(&inputs);
    let source = link_test_shader("flat_priority");
    let mut keys = key_table(&batch, |_, e, _| [model::lowbias32(e) % 3, e % 7]);
    let all_equal = key_table(&batch, |_, _, _| [0, 0]);
    let extremes = key_table(&batch, |m, e, _| {
        [
            u32::MAX - (e % 2),
            u32::MAX - model::lowbias32(e ^ m as u32),
        ]
    });
    let d = batch.descs.iter().rfind(|d| d.edge_count > 0).unwrap();
    let short = (d.edge_base + d.edge_count - 1) as usize;
    for lanes in [1, 3, 64, 128, 256] {
        let kernel = FlipKernel::from_wgsl(&device, &source, lanes);
        for (table, rounds, fan_limit, reverse) in [
            (&keys[..], 0, 4096, 1),
            (&keys, 1, 4096, 0),
            (&keys, 2, 1, 1),
            (&keys, u32::MAX, 4096, 1),
            (&all_equal, u32::MAX, 4096, 0),
            (&extremes, u32::MAX, 4096, 0),
            (&keys[..short], u32::MAX, 4096, 1),
        ] {
            check(
                &device,
                &queue,
                &kernel,
                &inputs,
                &batch,
                table,
                Params {
                    rounds,
                    fan_limit,
                    ..Params::once(Rule::All, reverse)
                },
            );
        }
        keys.reverse();
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_ranked_same_geometric_winners_after_vertex_and_face_renumbering() {
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let (positions, triangles) = fixtures::grid(15);
    let n = positions.len() as u32;
    let inputs = [
        Input {
            name: "original".into(),
            positions: positions.clone(),
            triangles: triangles.clone(),
            spare: [1, 3, 2],
        },
        Input {
            name: "reordered".into(),
            positions: positions.iter().rev().copied().collect(),
            triangles: triangles
                .iter()
                .rev()
                .map(|&[a, b, c]| [n - 1 - b, n - 1 - c, n - 1 - a])
                .collect(),
            spare: [0; 3],
        },
    ];
    let batch = build(&inputs);
    let keys = key_table(&batch, |m, _, ends| {
        let mut pair = ends.map(|v| if m == 0 { v } else { n - 1 - v });
        pair.sort();
        let id = pair[0] * n + pair[1];
        [model::lowbias32(id) % 4, id]
    });
    let [a, b] = batch.descs[..] else {
        unreachable!()
    };
    assert_ne!(keys[a.edge_base as usize], keys[b.edge_base as usize]);
    let source = link_test_shader("flat_priority");
    for lanes in [1, 3, 64, 128, 256] {
        let kernel = FlipKernel::from_wgsl(&device, &source, lanes);
        for rounds in [1, 3, u32::MAX] {
            for reverse in [0, 1] {
                let edits = check(
                    &device,
                    &queue,
                    &kernel,
                    &inputs,
                    &batch,
                    &keys,
                    Params {
                        rounds,
                        ..Params::once(Rule::All, reverse)
                    },
                );
                let canonical = |d: &MeshDesc| {
                    let mut pairs: Vec<_> = statuses(&edits, d)
                        .into_iter()
                        .enumerate()
                        .map(|(e, s)| (keys[d.edge_base as usize + e][1], s))
                        .collect();
                    pairs.sort();
                    pairs
                };
                assert!(results(&edits, &a).last.flipped > 0);
                assert_eq!(canonical(&a), canonical(&b));
            }
        }
    }
}

/// Measure the extra digits without changing which flips win or how many
/// rounds they take. Both kernels start every sample with a fresh upload.
#[test]
#[ignore = "requires a GPU adapter and timestamps"]
fn flat_ranked_benchmark() {
    use crate::test_support::wait;
    use crate::workgroup::harness::{spike_mesh, timing::PassTimer};
    if std::env::var_os("MOPMESH_BENCH").is_none() {
        return;
    }
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::TIMESTAMP_QUERY,
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .unwrap();
    let timer = PassTimer::new(&device, &queue);
    let source = link_test_shader("flat_priority");
    let fast = FlipKernel::without_zero_fill(&device, 128);
    let ranked = FlipKernel::from_wgsl_with(&device, &source, 128, false);
    for input in spike_mesh::inputs(8192).into_iter().step_by(3) {
        let batch = FlatBatch::build(
            &(0..64)
                .map(|_| MeshInput::new(&input.positions, &input.triangles))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        // The two u32 digits have exactly the same ordering as flip_bid.
        let keys = key_table(&batch, |_, e, _| {
            let bid = model::bid(e, 0);
            [bid >> 24, bid & 0x00ff_ffff]
        });
        let buffer = key_buffer(&device, &keys);
        for rounds in [1, 48] {
            let mut ratios = Vec::new();
            let params = Params {
                rounds,
                ..Params::once(Rule::All, 0)
            };
            for i in 0..13 {
                let mut ms = [0.; 2];
                let mut previous = None;
                for k in if i % 2 == 0 { [0, 1] } else { [1, 0] } {
                    let gpu = GpuBatch::upload(&device, &batch, DIRTY);
                    wait(&device);
                    let sample = timer.sample(&device, &queue, |encoder| {
                        if k == 0 {
                            gpu.encode(&device, encoder, &fast, params);
                        } else {
                            gpu.encode_with_input(&device, encoder, &ranked, params, &buffer);
                        }
                    });
                    assert_eq!(sample.passes, 1);
                    ms[k] = sample.gpu.as_secs_f64() * 1e3;
                    let counts = gpu.result_blocks(&device, &queue);
                    assert!(counts.iter().all(|r| r.last.invalid == 0
                        && r.last.flipped > 0
                        && (rounds == 1 || r.last.retry == 0)));
                    if let Some(first) = &previous {
                        assert_eq!(first, &counts);
                    } else {
                        previous = Some(counts);
                    }
                }
                if i >= 2 {
                    println!("pair,{},{rounds},{i},{:.3},{:.3}", input.name, ms[0], ms[1]);
                    ratios.push(ms[1] / ms[0]);
                }
            }
            ratios.sort_by(f64::total_cmp);
            println!(
                "ranked,{},rounds {rounds},median ratio {:.3}",
                input.name, ratios[5]
            );
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flat_ranked_rejected_maximum_and_overlapping_chain_make_progress() {
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let kernel = FlipKernel::from_wgsl(&device, &link_test_shader("flat_priority"), 3);
    let strip_len = 16;
    let points = |n: u32| (0..n).map(|i| [i as f32, (i % 2) as f32, 0.]).collect();
    let inputs = [
        Input {
            // The opposite edge 2-3 already exists for 0-1. The lower bid
            // of 0-2 can replace that edge with 1-4 in the next round.
            name: "blocked maximum".into(),
            positions: points(5),
            triangles: vec![[0, 1, 2], [1, 0, 3], [2, 1, 3], [0, 2, 4]],
            spare: [0; 3],
        },
        Input {
            // Candidate i touches vertices i..=i+3. Each win eliminates
            // three successors. The fourth must win the very next round.
            name: "strip".into(),
            positions: points(strip_len + 3),
            triangles: (0..=strip_len)
                .map(|i| {
                    if i % 2 == 0 {
                        [i, i + 1, i + 2]
                    } else {
                        [i + 1, i, i + 2]
                    }
                })
                .collect(),
            spare: [0; 3],
        },
    ];
    let batch = build(&inputs);
    let keys = key_table(&batch, |m, _, mut pair| {
        pair.sort();
        if m == 0 {
            return match pair {
                [0, 1] => [u32::MAX; 2],
                [0, 2] => [1, 1],
                _ => [0; 2],
            };
        }
        [u32::MAX - pair[0], 0]
    });
    let [a, b] = batch.descs[..] else {
        unreachable!()
    };
    for rounds in 1..=5 {
        let edits = check(
            &device,
            &queue,
            &kernel,
            &inputs,
            &batch,
            &keys,
            Params {
                rounds,
                ..Params::once(Rule::All, 1)
            },
        );
        let first = results(&edits, &a).last;
        assert_eq!(
            (first.joined, first.flipped, first.rounds),
            (1, u32::from(rounds > 1), rounds.min(3))
        );
        let strip = results(&edits, &b).last;
        assert_eq!(strip.rounds, rounds);
        assert_eq!(strip.flipped, rounds.min(4));
        for (e, status) in statuses(&edits, &b).into_iter().enumerate() {
            if status == model::BOUNDARY {
                continue;
            }
            let i = u32::MAX - keys[b.edge_base as usize + e][0] - 1;
            let expected = if i % 4 == 0 && i / 4 < rounds {
                model::FLIPPED
            } else if i / 4 + 1 < rounds {
                model::LOST_CLAIM
            } else {
                model::RETRY
            };
            assert_eq!(status, expected, "candidate {i} after {rounds} rounds");
        }
    }
}
