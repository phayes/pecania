//! Cross-check directed loops against an independent triangle-edge cancellation.
#[path = "../examples/support/workgroup.rs"]
#[allow(dead_code)]
mod app;
#[path = "support/read_shader.rs"]
mod read_shader;

use app::{Kernel, finish, storage, take};
use mopmesh::workgroup::{
    Batch, BoundaryLink as Link, BoundaryReport as Report, Counts, HEADER_WORDS, INVALID, MeshInput,
};
use std::collections::BTreeMap;
use workgroup::config::WorkgroupConfig;

const PENTAGON: &[[u32; 3]] = &[[0, 3, 4], [0, 4, 1], [0, 1, 2]];

fn cycles(faces: &[[u32; 3]]) -> Vec<Vec<u32>> {
    let mut border = std::collections::BTreeSet::new();
    for &[a, b, c] in faces {
        for (x, y) in [(a, b), (b, c), (c, a)] {
            if !border.remove(&(y, x)) {
                assert!(border.insert((x, y)));
            }
        }
    }
    let mut next = BTreeMap::from_iter(border);
    let mut loops = Vec::new();
    while let Some((first, mut v)) = next.pop_first() {
        let mut path = vec![first];
        while v != first {
            path.push(v);
            v = next.remove(&v).unwrap();
        }
        loops.push(path);
    }
    loops
}

fn ring(n: u32) -> Vec<[u32; 3]> {
    (0..n)
        .flat_map(|i| {
            let j = (i + 1) % n;
            [[i, j, n + j], [i, n + j, n + i]]
        })
        .collect()
}

#[test]
#[ignore = "requires a GPU adapter"]
fn oriented_successors_and_custom_edge_counts_match_input_winding() {
    let (device, queue) = app::device();
    let module = read_shader::read_shader(&device, "workgroup_boundaries");
    let empty = Batch::build(&[]).unwrap().upload(&device).unwrap();
    let empty_pass = empty.boundary_loops().unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    let mut copy = empty_pass.prepare_readback().unwrap();
    empty_pass.encode(&mut encoder);
    copy.encode(&mut encoder).unwrap();
    queue.submit([encoder.finish()]);
    assert!(pollster::block_on(copy.readback()).unwrap().is_empty());

    let band = ring(5);
    let mut disc = (0..131)
        .map(|v| [131, v, (v + 1) % 131])
        .collect::<Vec<_>>();
    disc.extend([[136, 134, 135], [139, 138, 137]]);
    let inputs = [
        MeshInput::new(10, &band).with_spare(Counts {
            vertices: 3,
            ..Default::default()
        }),
        MeshInput::new(0, &[]),
        MeshInput::new(4, &[[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]]),
        MeshInput::new(140, &disc),
        MeshInput::new(67, &[]),
        MeshInput::new(5, &[[3, 1, 0], [0, 1, 2]]),
        // Five boundary vertices need three doublings. Read the final
        // minimum from the temporary buffer and restore the successor.
        MeshInput::new(5, PENTAGON),
    ];
    let batch = Batch::build(&inputs).unwrap();
    let n = inputs.len();
    let rows = batch.layout().sizes().rows.vertices as usize;
    let sentinel = 0xdeadbeefu32;
    let mut counts = vec![sentinel; rows];
    let mut links = vec![[sentinel; 2]; rows];
    let mut reports = Vec::new();
    for (m, input) in inputs.into_iter().enumerate() {
        let d = batch.layout().meshes()[m];
        let base = d.vertex_base as usize;
        let end = base + d.vertex_count as usize;
        counts[base..end].fill(0);
        links[base..end].fill([INVALID; 2]);
        let loops = cycles(input.triangles);
        if m == 0 {
            assert_eq!(loops, [vec![0, 1, 2, 3, 4], vec![5, 9, 8, 7, 6]]);
        }
        let cpu = batch.mesh(m).unwrap();
        assert_eq!(cpu.boundary_loops().unwrap(), loops);
        let mut boundary_vertices = 0;
        for path in &loops {
            counts[base + path[0] as usize] = path.len() as u32;
            boundary_vertices += path.len() as u32;
            for (i, &v) in path.iter().enumerate() {
                let next = path[(i + 1) % path.len()];
                links[base + v as usize] = [path[0], next];
                assert_eq!(cpu.boundary_next(v).unwrap(), Some(next));
            }
        }
        for link in &links[base..end] {
            assert!(Link::from_words(link).is_some());
        }
        reports.push(Report::Ready {
            revision: 0,
            vertices: d.vertex_count,
            boundary_vertices,
            loops: loops.len() as u32,
        });
    }
    let gpu = batch.upload(&device).unwrap();
    let pass = gpu.boundary_loops().unwrap();
    let temp = storage(&device, "temp", &vec![[0u32; 2]; rows]);
    let out = storage(&device, "counts", &counts);
    let mut read = pass.prepare_readback().unwrap();
    for (name, lanes) in [
        ("rust", 64),
        ("extract", 1),
        ("extract", 3),
        ("count_edges", 64),
        ("count_edges", 3),
    ] {
        let mut encoder = device.create_command_encoder(&Default::default());
        queue.write_buffer(
            pass.links(),
            0,
            bytemuck::cast_slice(&vec![[sentinel; 2]; rows]),
        );
        queue.write_buffer(&out, 0, bytemuck::cast_slice(&vec![sentinel; rows]));
        encoder.clear_buffer(pass.reports(), 0, None);
        if name == "rust" {
            pass.encode(&mut encoder);
        } else {
            let k = Kernel::new(
                &device,
                &module,
                name,
                Some(WorkgroupConfig::linear(lanes).with_scratch_words(lanes)),
            );
            let mut bindings = vec![
                (0, gpu.mesh()),
                (1, pass.links()),
                (2, &temp),
                (3, pass.reports()),
            ];
            if name == "count_edges" {
                bindings.push((4, &out));
            }
            k.bind(&bindings).encode(&mut encoder, n as u32);
        }
        read.encode(&mut encoder).unwrap();
        let data = finish(&device, &queue, encoder, &[pass.links(), &out]);
        let actual = pollster::block_on(read.readback()).unwrap();
        assert_eq!(actual, reports);
        for (r, d) in actual.into_iter().zip(batch.layout().meshes()) {
            assert!(r.matches(d));
        }
        let mut words = data.as_slice();
        assert_eq!(
            take::<[u32; 2]>(&mut words, rows),
            links,
            "{name} {lanes} lanes"
        );
        if name == "count_edges" {
            assert_eq!(words, counts);
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn short_scratch_refusal_and_revision_checks_survive_replay() {
    let (device, queue) = app::device();
    let module = read_shader::read_shader(&device, "workgroup_boundaries");
    let gpu = Batch::build(&[
        MeshInput::new(3, &[[2, 1, 0]]).with_spare(Counts {
            vertices: 2,
            edges: 4,
            faces: 2,
        }),
        MeshInput::new(3, &[[0, 1, 2]]),
    ])
    .unwrap()
    .upload(&device)
    .unwrap();
    let pass = gpu.boundary_loops().unwrap();
    let temp = storage(&device, "complete", &[[0u32; 2]; 8]);
    let short = storage(&device, "short", &[[0u32; 2]; 7]);
    let gate = storage(&device, "valid", &[0u32; 2]);
    let config = |size| Some(WorkgroupConfig::linear(3).with_scratch_words(size));
    let check = Kernel::new(&device, &module, "check_loops", config(3)).bind(&[
        (0, gpu.mesh()),
        (3, pass.reports()),
        (5, &gate),
    ]);
    let record = || device.create_command_encoder(&Default::default());
    let inspect = |mut encoder: mopmesh::wgpu::CommandEncoder, valid: [u32; 2]| {
        check.encode(&mut encoder, 2u32);
        let data = finish(&device, &queue, encoder, &[&gate, pass.reports()]);
        assert_eq!(data[..2], valid);
        data[2..]
            .as_chunks::<{ Report::WORDS }>()
            .0
            .iter()
            .map(|s| Report::from_words(s).unwrap())
            .collect::<Vec<_>>()
    };
    let mut encoder = record();
    pass.encode(&mut encoder);
    let ready = inspect(encoder, [1, 1])[0];
    for (size, links, work, expected) in [
        (3, pass.links(), &short, [1, 0]),
        (3, &short, &temp, [1, 0]),
        (2, pass.links(), &temp, [0, 0]),
        (3, pass.links(), &temp, [1, 1]),
    ] {
        let mut encoder = record();
        Kernel::new(&device, &module, "extract", config(size))
            .bind(&[(0, gpu.mesh()), (1, links), (2, work), (3, pass.reports())])
            .encode(&mut encoder, 2u32);
        let reports = inspect(encoder, expected);
        if size < 3 {
            assert_eq!(
                reports,
                [Report::InsufficientScratch { missing_words: 1 }; 2]
            );
        } else {
            assert_eq!(reports[0], ready);
            assert_eq!(
                reports[1],
                if expected[1] == 1 {
                    ready
                } else {
                    Report::Refused
                }
            );
        }
    }
    // A new revision invalidates the links even at the same size.
    queue.write_buffer(
        gpu.mesh(),
        4 * (HEADER_WORDS + 12) as u64,
        &1u32.to_le_bytes(),
    );
    assert_eq!(inspect(record(), [0, 1]), [ready; 2]);
    let mut encoder = record();
    pass.encode(&mut encoder);
    let refreshed = inspect(encoder, [1, 1]);
    assert!(matches!(refreshed[0], Report::Ready { revision: 1, .. }));
    assert_eq!(refreshed[1], ready);

    // Grow into the spare slots while keeping the original allocation.
    let grown =
        Batch::build(&[MeshInput::new(5, PENTAGON), MeshInput::new(3, &[[0, 1, 2]])]).unwrap();
    let mut words = grown.words().to_vec();
    words[HEADER_WORDS + 12] = 2;
    queue.write_buffer(gpu.mesh(), 0, bytemuck::cast_slice(&words));
    assert_eq!(inspect(record(), [0, 1]), refreshed);
    let mut encoder = record();
    pass.encode(&mut encoder);
    let after = inspect(encoder, [1, 1]);
    assert_eq!(
        after[0],
        Report::Ready {
            revision: 2,
            vertices: 5,
            boundary_vertices: 5,
            loops: 1
        }
    );
    assert_eq!(after[1], ready);
    let links = finish(&device, &queue, record(), &[pass.links()]);
    assert_eq!(links, [0, 3, 0, 2, 0, 0, 0, 4, 0, 1, 0, 1, 0, 2, 0, 0]);
}
