//! Build, select jobs, edit, validate and render entirely on the GPU.
//! cargo run --release --features workgroup-gpu --example generated
#[path = "support/render.rs"]
mod render;
#[path = "support/workgroup.rs"]
mod support;
use pecania::{
    wgpu::{self, BufferUsages as Usage},
    workgroup::{
        BuildFailure, BuildReport, Counts, INVALID, ValidationReport,
        gpu::{GpuBatch, TriangleBuilder, Validator},
    },
};
use support::{Pass, storage, take};
use workgroup::config::WorkgroupConfig;

const MESHES: u32 = 8;
const N: usize = MESHES as usize;

fn main() {
    let covered = run(false);
    println!("Covered pixels per mesh {covered:?}");
}

fn run(test_faults: bool) -> [usize; N] {
    let (device, queue) = support::device();
    let mut encoder = device.create_command_encoder(&Default::default());
    let capacities = [Counts {
        vertices: 4,
        edges: 6,
        faces: 2,
    }; N];
    let gpu = GpuBatch::allocate_empty(&device, &mut encoder, &capacities).unwrap();
    let rows = gpu.layout().sizes().rows;
    let allocate = |name, bytes, extra| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(name),
            size: bytes,
            usage: Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST | extra,
            mapped_at_creation: false,
        })
    };
    let positions = allocate("positions", 8 * u64::from(rows.vertices), Usage::VERTEX);
    // Reuse one stream. generate must write local IDs before every build
    // because emit replaces them with absolute IDs for indexed drawing.
    let indices = allocate("triangle stream", 12 * u64::from(rows.faces), Usage::INDEX);
    let draws = allocate("indexed draws", 20 * u64::from(MESHES), Usage::INDIRECT);
    let counts = storage(&device, "input sizes", &[[0u32; 2]; N]);
    let jobs = storage(&device, "active meshes", &[INVALID; 3 + N]);
    let dispatch = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("dispatch"),
        size: 12,
        usage: Usage::INDIRECT | Usage::COPY_DST,
        mapped_at_creation: false,
    });
    // Start with apparently valid output left over from an earlier frame.
    queue.write_buffer(&draws, 0, bytemuck::cast_slice(&[[3u32, 1, 0, 0, 0]; N]));
    let outcomes = storage(&device, "edits", &[[1u32, 1, 0, 1]; N]);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("application passes"),
        source: wgpu::ShaderSource::Wgsl(support::shader("generated").into()),
    });
    let pass = |entry, bindings: &[(u32, &wgpu::Buffer)]| {
        Pass::new(
            &device,
            &module,
            entry,
            WorkgroupConfig::linear(64),
            bindings,
        )
    };
    let generate = pass(
        "generate",
        &[
            (0, gpu.mesh()),
            (3, &counts),
            (4, &indices),
            (5, &positions),
            (7, &jobs),
        ],
    );
    let build = TriangleBuilder::new(&device, 64)
        .unwrap()
        .for_batch(&gpu, &counts, &indices)
        .unwrap();
    let enqueue = pass(
        "enqueue",
        &[(6, build.reports()), (7, &jobs), (8, &outcomes)],
    );
    let edit = pass(
        "edit",
        &[
            (0, gpu.mesh()),
            (1, gpu.claims()),
            (2, gpu.edits()),
            (5, &positions),
            (6, build.reports()),
            (7, &jobs),
            (8, &outcomes),
        ],
    );
    let validate = Validator::new(&device, 64)
        .unwrap()
        .for_batch(&gpu)
        .unwrap();
    let emit = pass(
        "emit",
        &[
            (0, gpu.mesh()),
            (4, &indices),
            (5, &positions),
            (6, build.reports()),
            (8, &outcomes),
            (9, validate.reports()),
            (10, &draws),
        ],
    );

    // The job list is also an input of edit. Copy only its three dispatch
    // dimensions so the indirect argument buffer has no writable binding.
    assert!(MESHES <= device.limits().max_compute_workgroups_per_dimension);
    // Exactly one enqueue lane per mesh and room for every ID. The
    // indirect pass uses one whole workgroup for each appended ID.
    generate.encode(&mut encoder, MESHES);
    build.encode(&mut encoder);
    enqueue.encode(&mut encoder, MESHES);
    encoder.copy_buffer_to_buffer(&jobs, 0, &dispatch, 0, 12);
    edit.encode(&mut encoder, &dispatch);
    if test_faults {
        // Simulate a stale result in tile 5 and an untrusted external
        // topology write in tile 7 after their successful edits.
        let bad = storage(&device, "bad ID", &[INVALID]);
        encoder.copy_buffer_to_buffer(&bad, 0, &outcomes, 5 * 16 + 12, 4);
        let word = gpu.layout().meshes()[7].ev;
        encoder.copy_buffer_to_buffer(&bad, 0, gpu.mesh(), 4 * u64::from(word), 4);
    }
    validate.encode(&mut encoder);
    emit.encode(&mut encoder, MESHES);
    // Regenerate absolute indices from topology, even on a repeat.
    #[cfg(test)]
    emit.encode(&mut encoder, MESHES);
    let pixels = render::render(&device, &mut encoder, &module, &positions, &indices, &draws);
    // No CPU decisions or submissions between generation and drawing.
    let output = support::finish(
        &device,
        &queue,
        encoder,
        &[
            build.reports(),
            &jobs,
            &outcomes,
            validate.reports(),
            &draws,
            &indices,
            &pixels,
        ],
    );

    #[cfg(test)]
    if !test_faults {
        // A second frame on the SAME resources. Successful nonempty
        // destinations are now occupied. There must be zero edit jobs,
        // even though the previous list, results and commands were live.
        let mut next = device.create_command_encoder(&Default::default());
        generate.encode(&mut next, MESHES);
        build.encode(&mut next);
        enqueue.encode(&mut next, MESHES);
        next.copy_buffer_to_buffer(&jobs, 0, &dispatch, 0, 12);
        edit.encode(&mut next, &dispatch);
        validate.encode(&mut next);
        emit.encode(&mut next, MESHES);
        let blank = render::render(&device, &mut next, &module, &positions, &indices, &draws);
        let second = support::finish(
            &device,
            &queue,
            next,
            &[build.reports(), &jobs, &outcomes, &draws, &blank],
        );
        let mut second = second.as_slice();
        let rebuilt = take::<[u32; BuildReport::WORDS]>(&mut second, N);
        for m in [0, 3, 4, 5, 7] {
            assert_eq!(
                BuildReport::from_words(&rebuilt[m]),
                Some(BuildReport::Refused(BuildFailure::Occupied))
            );
        }
        let list = take::<u32>(&mut second, N + 3);
        assert_eq!(&list[..3], &[0, 1, 1]);
        assert!(list[3..8].iter().all(|&id| id < MESHES)); // stale tail
        assert!(second.iter().all(|&word| word == 0));
    }

    let mut data = output.as_slice();
    let built = take::<[u32; BuildReport::WORDS]>(&mut data, N);
    let jobs = take::<u32>(&mut data, N + 3);
    let results = take::<[u32; 4]>(&mut data, N);
    let checks = take::<[u32; ValidationReport::WORDS]>(&mut data, N);
    let draws = take::<[u32; 5]>(&mut data, N);
    let indices = take::<u32>(&mut data, rows.faces as usize * 3);
    assert_eq!(data.len(), 64 * 8);
    let mut active = jobs[3..3 + jobs[0] as usize].to_vec();
    active.sort();
    assert_eq!(&jobs[..3], &[5, 1, 1]);
    assert_eq!(active, [0, 3, 4, 5, 7]);
    assert_eq!(&jobs[8..], &[INVALID; 3]);
    if test_faults {
        assert_eq!(results[5], [1, 1, 0, INVALID]);
        assert_eq!(results[7], [1, 1, 1, 2]);
    }
    assert!(
        matches!(BuildReport::from_words(&built[1]),Some(BuildReport::Built{counts,..}) if counts==Counts::default())
    );
    assert_eq!(
        BuildReport::from_words(&built[2]),
        Some(BuildReport::Refused(BuildFailure::Index { face: 1 }))
    );
    assert!(matches!(
        BuildReport::from_words(&built[6]),
        Some(BuildReport::Capacity { .. })
    ));
    assert_eq!(results[0], [1, 1, 1, 2]);
    assert_eq!(results[3], [1, 0, 0, 1]);
    for m in [1, 2, 6] {
        assert_eq!(results[m], [0; 4]);
    }
    std::array::from_fn(|m| {
        let valid = ValidationReport::from_words(&checks[m]).unwrap().valid();
        assert_eq!(valid, !(test_faults && m == 7));
        let visible = matches!(m, 0 | 4) || (!test_faults && matches!(m, 5 | 7));
        if visible {
            let count = if m == 4 { 3 } else { 6 };
            let d = gpu.layout().meshes()[m];
            assert_eq!(draws[m], [count, 1, 3 * d.face_base, 0, 0]);
            let ids = &indices[3 * d.face_base as usize..][..count as usize];
            assert!(ids.iter().all(|v| {
                (d.vertex_base..d.vertex_base + if count == 3 { 3 } else { 4 }).contains(v)
            }));
            if count == 6 {
                // The new or already legal diagonal joins 1 and 3.
                for t in ids.as_chunks::<3>().0 {
                    assert!(t.contains(&(d.vertex_base + 1)) && t.contains(&(d.vertex_base + 3)));
                }
            }
        } else {
            assert_eq!(draws[m], [0; 5]);
        }
        if !visible {
            let expected = match m {
                2 => [0, 1, 2, 0, 9, 3],
                5 => [0, 1, 3, 1, 2, 3],
                _ => [0, 1, 2, 0, 2, 3],
            };
            assert_eq!(&indices[6 * m..6 * m + 6], &expected);
        }
        let count = check_pixels(data, m, visible);
        assert_eq!(count > 0, visible, "tile {m} covered {count} pixels");
        count
    })
}

// Test pixel centres in twice the local XY coordinates. Skip centres
// exactly on the outside contour, where the raster fill convention applies.
fn check_pixels(data: &[u32], tile: usize, visible: bool) -> usize {
    let mut count = 0;
    for row in 0..8 {
        for col in 0..8 {
            let x = 2 * col as i32 + 1;
            let y = 15 - 2 * row as i32;
            let margin = [
                x - 2,
                y - 2,
                y - 3 * x + 28,
                if tile == 4 { x - y } else { x - 3 * y + 28 },
            ]
            .into_iter()
            .min()
            .unwrap();
            let lit = data[64 * row + 8 * tile + col] != 0;
            if !visible || margin != 0 {
                assert_eq!(lit, visible && margin > 0, "tile {tile} at {col},{row}");
            }
            count += usize::from(lit);
        }
    }
    count
}

#[test]
#[ignore = "requires a GPU adapter"]
fn gpu_generated_meshes_draw_only_after_successful_edits() {
    run(false);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn stale_edits_and_invalid_external_writes_suppress_draws() {
    run(true);
}
