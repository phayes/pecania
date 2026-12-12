//! A single submission cycles through growth, contraction, reuse,
// replay of an old handle with a fresh revision, then contraction again.
use super::*;
use mopmesh::workgroup::{Counts, INVALID};
use wgpu::BufferUsages as Usage;

const N: usize = 7;
const TRIANGLES: [[u32; 3]; 2] = [[0, 1, 2], [0, 2, 3]];

fn scene() -> Scene {
    let bare = MeshInput::new(4, &TRIANGLES);
    let full = bare.with_spare(Counts {
        vertices: 1,
        edges: 3,
        faces: 2,
    });
    let batch = Batch::build(&[full, full, full, bare, full, full, full]).unwrap();
    // Reverse the first stored boundary edge on mesh 2.
    let mut words = batch.words().to_vec();
    for (m, e) in [(2, 0u32), (6, 2)] {
        let d = batch.layout().meshes()[m];
        for base in [d.ev, d.ef] {
            let at = (base + 2 * e) as usize;
            words.swap(at, at + 1);
        }
        for (base, count) in [(d.ve, 4), (d.fe, 6)] {
            for w in &mut words[base as usize..][..count] {
                if *w >> 1 == e {
                    *w ^= 1;
                }
            }
        }
    }
    let mut scene = Scene::new(Batch::from_words(words).unwrap());
    // Mesh 6 has a reversed interior edge and non-identity mappings,
    // including free slots that have seen previous use.
    let start = scene.bases[6] as usize;
    for (base, cap) in [(start, 5), (start + 5, 8), (start + 13, 4)] {
        for row in 0..cap {
            let id = (row + 1) % cap;
            scene.handles[base + row][0] = id as u32;
            scene.handles[base + id][1] = row as u32;
            scene.handles[base + id][2] = id as u32 + 13;
        }
    }
    // A valid last generation can retire but never be reissued.
    scene.handles[scene.bases[4] as usize + 5 + 5][2] = INVALID - 1;
    scene
}

type Buffer = wgpu::Buffer;
type Encoder = wgpu::CommandEncoder;

// Snapshot on the GPU, preserving the intermediate evidence without
// pausing execution or choosing any subsequent work on the CPU.
fn snapshot(device: &wgpu::Device, encoder: &mut Encoder, buffers: &[&Buffer]) -> Buffer {
    let copy = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("cycle snapshot"),
        size: buffers.iter().map(|b| b.size()).sum(),
        usage: Usage::COPY_SRC | Usage::COPY_DST,
        mapped_at_creation: false,
    });
    let mut offset = 0;
    for b in buffers {
        encoder.copy_buffer_to_buffer(b, 0, &copy, offset, b.size());
        offset += b.size();
    }
    copy
}

#[test]
#[ignore = "requires a GPU adapter"]
fn split_and_contract_reuse_only_fresh_handles_in_one_submission() {
    let (device, queue) = support::device();
    let input = scene();
    let gpu = GpuBatch::upload(&device, &input.topology).unwrap();
    let handles = storage(&device, "identity", &input.handles);
    let labels = storage(&device, "attributes", &input.labels);
    let reports = storage(&device, "result slots", &[[0u32; 4]; N]);
    let mut encoder = device.create_command_encoder(&Default::default());
    let check = Validator::with_rules(&device, 64, ValidationRules::simplicial())
        .unwrap()
        .for_batch(&gpu)
        .unwrap();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cycle"),
        source: wgpu::ShaderSource::Wgsl(support::shader("contract").into()),
    });
    let make = |jobs: &Buffer, inverse: Option<&Buffer>| {
        let mut buffers = vec![
            (0, gpu.mesh()),
            (2, &handles),
            (3, &labels),
            (4, jobs),
            (5, check.reports()),
            (6, &reports),
        ];
        let entry = if let Some(out) = inverse {
            buffers.push((7, out));
            "subdivide"
        } else {
            buffers.push((1, gpu.claims()));
            "contract"
        };
        Kernel::new(&device, &module, entry, Some(WorkgroupConfig::linear(64))).bind(&buffers)
    };
    let request = |rev: u32| {
        let jobs = std::array::from_fn::<_, N, _>(|m| {
            let edge = if m == 1 || m == 2 { 0 } else { 2 };
            let eb = input.bases[m] as usize
                + input.topology.layout().meshes()[m].vertex_capacity as usize;
            let id = input.handles[eb + edge][0];
            [
                id,
                input.handles[eb + id as usize][2],
                match m {
                    5 => 77,
                    3 => 0,
                    _ => rev,
                },
                0,
                input.bases[m],
            ]
        });
        storage(&device, "split requests", &jobs)
    };
    let slots = || storage(&device, "inverse jobs", &[[0u32; 5]; N]);
    let inverse0 = slots();
    let inverse1 = slots();
    let replay = slots();
    let mut snapshots = vec![];
    let mut record = |encoder: &mut Encoder, pass: support::Pass, inverse: &Buffer| {
        // A stale success from the previous edit must never satisfy the next check.
        encoder.clear_buffer(&reports, 0, None);
        pass.encode(encoder, N as u32);
        check.encode(encoder);
        snapshots.push(snapshot(
            &device,
            encoder,
            &[
                gpu.mesh(),
                &handles,
                &labels,
                &reports,
                check.reports(),
                inverse,
            ],
        ));
    };
    check.encode(&mut encoder);
    record(&mut encoder, make(&request(0), Some(&inverse0)), &inverse0);
    record(&mut encoder, make(&inverse0, None), &inverse0);
    // Poison the inverse buffer with real earlier successes. Refusals
    // must erase the corresponding stale requests.
    encoder.copy_buffer_to_buffer(&inverse0, 0, &inverse1, 0, inverse0.size());
    record(&mut encoder, make(&request(2), Some(&inverse1)), &inverse1);
    encoder.copy_buffer_to_buffer(&inverse1, 0, &replay, 0, inverse1.size());
    for m in [0, 1, 2, 6] {
        // Only replace the ID and generation. Keep the correct new
        // topology revision, so revision checks cannot mask ID reuse.
        encoder.copy_buffer_to_buffer(&inverse0, 20 * m, &replay, 20 * m, 8);
    }
    record(&mut encoder, make(&replay, None), &replay);
    record(&mut encoder, make(&inverse1, None), &inverse1);
    record(&mut encoder, make(&inverse1, None), &inverse1); // replay the committed request

    let words = support::finish(
        &device,
        &queue,
        encoder,
        &snapshots.iter().collect::<Vec<_>>(),
    );
    let mut data = words.as_slice();
    let mut previous = None;
    for step in 0..6 {
        let before = data;
        let topology =
            Batch::from_words(take::<u32>(&mut data, input.topology.words().len())).unwrap();
        let handles = take::<[u32; 3]>(&mut data, input.handles.len());
        let labels = take::<[u32; 4]>(&mut data, input.labels.len());
        let state = &before[..before.len() - data.len()];
        if step == 3 || step == 5 {
            assert_eq!(previous, Some(state));
        }
        previous = Some(state);
        let results = take::<[u32; 4]>(&mut data, N);
        let valid = take::<[u32; ValidationReport::WORDS]>(&mut data, N);
        let inverse = take::<[u32; 5]>(&mut data, N);
        for m in 0..N {
            assert!(ValidationReport::from_words(&valid[m]).unwrap().valid());
            let active = m < 3 || m == 6 || (m == 4 && step < 2);
            let revision = if m == 4 {
                [1, 2, 2, 2, 2, 2][step]
            } else if m < 3 || m == 6 {
                [1, 2, 3, 3, 4, 4][step]
            } else {
                0
            };
            let d = topology.layout().meshes()[m];
            assert_eq!(d.revision, revision);
            let split = revision % 2 == 1;
            assert_eq!(d.vertex_count, 4 + u32::from(split));
            let extra = if m == 1 || m == 2 { 1 } else { 2 };
            assert_eq!(d.face_count, 2 + u32::from(split) * extra);
            assert_eq!(d.edge_count, 5 + u32::from(split) * (extra + 1));
            let vb = input.bases[m] as usize;
            let eb = vb + d.vertex_capacity as usize;
            let fb = eb + d.edge_capacity as usize;
            if active {
                let other_id = input.handles[eb + 5][0];
                let generation = input.handles[eb + other_id as usize][2];
                let expected = match step {
                    0 | 2 => [1, revision, other_id, generation + revision / 2],
                    1 | 4 => {
                        // Subdivision appends n -> b. Its inverse keeps b,
                        // whose original row precedes the retired tail.
                        let edge = if m == 1 || m == 2 { 0 } else { 2 };
                        let kept = tests::ends(&input, d, edge)[1];
                        [1, revision, kept, input.handles[vb + kept as usize][0]]
                    }
                    3 => [6, 0, 0, 0],
                    5 => [3, 0, 0, 0],
                    _ => unreachable!(),
                };
                assert_eq!(results[m], expected, "mesh {m} step {step}");
                if step == 0 || step == 2 {
                    assert_eq!(
                        inverse[m],
                        [
                            other_id,
                            generation + revision / 2,
                            revision,
                            1,
                            input.bases[m]
                        ]
                    );
                }
                if step == 3 {
                    assert_eq!(inverse[m], [other_id, generation, 3, 1, input.bases[m]]);
                }
            } else {
                let refusal = match (m, step) {
                    (3, 0 | 2) => 9, // no capacity
                    (4, 2) => 10,    // exhausted ID
                    _ => 3,          // stale input or invalidated inverse job
                };
                assert_eq!(results[m], [refusal, 0, 0, 0], "mesh {m} step {step}");
                assert_eq!(
                    inverse[m],
                    [INVALID, INVALID, INVALID, INVALID, input.bases[m]]
                );
            }
            for (base, n, cap, new) in [
                (vb, 4, d.vertex_capacity, 1),
                (eb, 5, d.edge_capacity, extra + 1),
                (fb, 2, d.face_capacity, extra),
            ] {
                for i in 0..cap {
                    let row = base + i as usize;
                    let [id, inverse_row, initial] = input.handles[row];
                    let retired =
                        u32::from(inverse_row >= n && inverse_row < n + new) * (revision / 2);
                    let generation = initial + retired;
                    assert_eq!(handles[row], [id, inverse_row, generation]);
                    if i >= n && i < n + new && revision > 0 {
                        assert_eq!(labels[row] == [INVALID; 4], !split);
                    }
                }
            }
            let old = input.topology.words();
            let w = topology.words();
            let edge = if m == 1 || m == 2 { 0 } else { 2 };
            let ev = d.ev as usize;
            let ef = d.ef as usize;
            let endpoint = old[ev + 2 * edge + 1];
            assert_eq!(labels[vb..vb + 4], input.labels[vb..vb + 4]);
            assert_eq!(labels[eb..eb + 5], input.labels[eb..eb + 5]);
            if !split {
                assert_eq!(w[ev..ev + 10], old[ev..ev + 10]);
                assert_eq!(w[ef..ef + 10], old[ef..ef + 10]);
            } else {
                assert_eq!(&w[ev + 10..ev + 12], &[4, endpoint]);
                assert_eq!(w[ev + 2 * edge + 1], 4);
                assert_eq!(labels[vb + 4], input.labels[vb + endpoint as usize]);
                assert_eq!(labels[eb + 5], input.labels[eb + edge]);
            }
            for f in 0..d.face_count as usize {
                let got = labels[fb + f];
                let parent = if f < 2 {
                    f
                } else {
                    // New children follow the nonempty original EF slots.
                    old[ef + 2 * edge..ef + 2 * edge + 2]
                        .iter()
                        .copied()
                        .filter(|&face| face != INVALID)
                        .nth(f - 2)
                        .unwrap() as usize
                };
                let tags = input.labels[fb + parent];
                assert_eq!(got[0], tags[0]);
                let row = [0, 1, 2].map(|k| {
                    let fe = w[d.fe as usize + 3 * f + k];
                    let v = w[(d.ev + fe) as usize];
                    let source = if v == 4 { endpoint } else { v };
                    let orig = TRIANGLES[parent].iter().position(|&x| x == source).unwrap();
                    assert_eq!(got[k + 1], tags[orig + 1]);
                    v
                });
                if !split {
                    let mut want = TRIANGLES[parent];
                    let start = want.iter().position(|&v| v == row[0]).unwrap();
                    want.rotate_left(start);
                    assert_eq!(row, want);
                }
            }
        }
    }
    assert!(data.is_empty());
}
