//! Prepared topology-only legalization, using just the public API.
#[path = "support/device.rs"]
mod device;
#[path = "../examples/support/workgroup.rs"]
mod support;
use device::{gpu_device, read_words};
use mopmesh::wgpu::{self, util::DeviceExt};
use mopmesh::workgroup::{
    Batch, Counts, GridError, INVALID, LegalizationReport as Report, MeshDesc, MeshInput,
    gpu::{
        GpuBatch, GridAttributes, GridBuffers, GridConfig, GridLegalizer, LegalizationPass,
        SetupError, Validator,
    },
};
type Point = [i32; 2];
const QUAD: [[u32; 3]; 2] = [[0, 1, 2], [0, 2, 3]];
const POINTS: [Point; 4] = [[0, 0], [2, 0], [3, 2], [0, 1]];
const POLYGON: [Point; 6] = [[5, 0], [3, 4], [-3, 4], [-5, 0], [-3, -4], [3, -4]];
const FAN: [[u32; 3]; 4] = [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]];

fn storage<T: bytemuck::Pod>(device: &wgpu::Device, data: &[T]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(data),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
    })
}

fn run(device: &wgpu::Device, queue: &wgpu::Queue, pass: &LegalizationPass) -> Vec<Report> {
    let mut encoder = device.create_command_encoder(&Default::default());
    pass.encode(&mut encoder);
    read_words(device, queue, encoder, pass.reports())
        .as_chunks::<{ Report::WORDS }>()
        .0
        .iter()
        .take(pass.len() as usize)
        .map(|r| Report::from_words(r).unwrap())
        .collect()
}

fn download(device: &wgpu::Device, queue: &wgpu::Queue, gpu: &GpuBatch) -> Batch {
    let words = read_words(
        device,
        queue,
        device.create_command_encoder(&Default::default()),
        gpu.mesh(),
    );
    Batch::from_words(words).unwrap()
}

fn ends(batch: &Batch, d: MeshDesc, e: u32) -> [u32; 2] {
    let i = (d.ev + 2 * e) as usize;
    let mut pair = [batch.words()[i], batch.words()[i + 1]];
    pair.sort();
    pair
}

fn diagonal(batch: &Batch, d: MeshDesc) -> u32 {
    (0..d.edge_count)
        .find(|&e| ends(batch, d, e) == [0, 2])
        .unwrap()
}

#[test]
#[ignore = "requires a GPU adapter"]
fn custom_shader_inspects_then_edits_then_reads_the_live_revision() {
    use mopmesh::workgroup::SummaryReport;
    use workgroup::config::WorkgroupConfig;

    const N: usize = 4;
    const TILE: usize = 2 * Report::WORDS + SummaryReport::WORDS;
    let (device, queue) = support::device();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("application legalization"),
        source: wgpu::ShaderSource::Wgsl(support::shader("workgroup_legalize").into()),
    });
    let batch = Batch::build(&[MeshInput::new(4, &QUAD); N]).unwrap();
    let desc = batch.layout().meshes();
    let mut points = POINTS.repeat(N);
    points[desc[2].vertex_base as usize + 1] = [0, 0];
    let mut flags = vec![0u32; batch.layout().sizes().rows.edges as usize];
    flags[(desc[1].edge_base + diagonal(&batch, desc[1])) as usize] = 1;
    let xy = storage(&device, &points);
    let locked = storage(&device, &flags);
    let budgets = support::storage(&device, "pass limits", &[1u32; N]);
    let output = storage(&device, &[INVALID; TILE * (N + 1)]);

    for lanes in [1, 3, 64, 128, 256] {
        queue.write_buffer(&output, 0, bytemuck::cast_slice(&[INVALID; TILE * (N + 1)]));
        let app = GpuBatch::upload(&device, &batch).unwrap();
        let reference = GpuBatch::upload(&device, &batch).unwrap();
        let config = WorkgroupConfig::linear(lanes).with_scratch_words(2 * lanes);
        let kernel = support::Kernel::new(&device, &module, "update", Some(config));
        let packaged = |limit| {
            GridLegalizer::new(
                &device,
                GridConfig::default().lanes(lanes).pass_limit(limit),
            )
            .unwrap()
            .for_batch(
                &reference,
                GridAttributes::new(&xy).protected_edges(&locked),
            )
            .unwrap()
        };
        let inspect = packaged(0);
        let apply = packaged(1);
        let bind = |xy: &wgpu::Buffer, limits: &wgpu::Buffer| {
            kernel.bind(&[
                (0, &output),
                (1, app.mesh()),
                (2, app.claims()),
                (3, app.edits()),
                (4, xy),
                (5, &locked),
                (6, limits),
            ])
        };
        let compare = |xy: &wgpu::Buffer, limits: &wgpu::Buffer| {
            let mut encoder = device.create_command_encoder(&Default::default());
            bind(xy, limits).encode(&mut encoder, N as u32);
            inspect.encode(&mut encoder);
            apply.encode(&mut encoder);
            let words = support::finish(
                &device,
                &queue,
                encoder,
                &[
                    &output,
                    inspect.reports(),
                    apply.reports(),
                    app.mesh(),
                    reference.mesh(),
                ],
            );
            let mut rest = words.as_slice();
            let tiles = support::take::<[u32; TILE]>(&mut rest, N + 1);
            let before = support::take::<[u32; Report::WORDS]>(&mut rest, N);
            let after = support::take::<[u32; Report::WORDS]>(&mut rest, N);
            assert_eq!(tiles[N], [INVALID; TILE]);
            assert_eq!(&rest[..batch.words().len()], &rest[batch.words().len()..]);
            for m in 0..N {
                let (a, tail) = tiles[m].split_at(Report::WORDS);
                let (b, summary) = tail.split_at(Report::WORDS);
                if xy.size() < ((m + 1) * size_of_val(&POINTS)) as u64
                    || limits.size() < ((m + 1) * size_of::<u32>()) as u64
                {
                    assert_eq!(
                        Report::from_words(a),
                        Some(Report::Refused(GridError::Bindings))
                    );
                    assert_eq!(a, b);
                } else {
                    assert_eq!(a, before[m]);
                    assert_eq!(b, after[m]);
                }
                match Report::from_words(b).unwrap() {
                    Report::Converged(progress) => {
                        let Some(SummaryReport::Ready(live)) = SummaryReport::from_words(summary)
                        else {
                            panic!("missing live summary {summary:?}")
                        };
                        assert_eq!(live.revision, progress.revision);
                        assert_eq!(live.boundary_edges, 4);
                    }
                    Report::Refused(_) => assert_eq!(summary, [0; SummaryReport::WORDS]),
                    other => panic!("unexpected outcome {other:?}"),
                }
            }
            after
                .iter()
                .map(|r| Report::from_words(r).unwrap())
                .collect::<Vec<_>>()
        };
        let first = compare(&xy, &budgets);
        assert!(matches!(first[0], Report::Converged(r) if r.flips == 1 && r.revision == 1));
        assert!(matches!(first[1], Report::Converged(r) if r.flips == 0 && r.revision == 0));
        assert_eq!(first[2], Report::Refused(GridError::Degenerate));
        // Overwrite earlier successes. Mesh 3 has already converged, so a
        // short application binding cannot change its topology either.
        compare(&xy, &storage(&device, &[1u32; N - 1]));
        compare(&xy, &budgets);
        compare(&storage(&device, &points[..12]), &budgets);
        for gpu in [&app, &reference] {
            queue.write_buffer(
                gpu.mesh(),
                4 * u64::from(desc[0].ev),
                bytemuck::bytes_of(&INVALID),
            );
        }
        assert_eq!(
            compare(&xy, &budgets)[0],
            Report::Refused(GridError::Topology)
        );

        // Identical unlocked quads with different storage-sourced budgets.
        queue.write_buffer(app.mesh(), 0, bytemuck::cast_slice(batch.words()));
        let mut encoder = device.create_command_encoder(&Default::default());
        bind(&xy, &storage(&device, &[1u32, 1, 1, 0])).encode(&mut encoder, N as u32);
        let words = read_words(&device, &queue, encoder, &output);
        let tile = &words[3 * TILE..4 * TILE];
        let (report, summary) = tile[Report::WORDS..].split_at(Report::WORDS);
        assert!(
            matches!(Report::from_words(report), Some(Report::BudgetExhausted(r))
            if r.revision == 0 && r.remaining == 1 && r.flips == 0)
        );
        assert!(
            matches!(SummaryReport::from_words(summary), Some(SummaryReport::Ready(r))
            if r.revision == 0 && r.boundary_edges == 4)
        );
        let live = download(&device, &queue, &app);
        assert_eq!(ends(&live, desc[0], diagonal(&batch, desc[0])), [1, 3]);
        assert_eq!(ends(&live, desc[3], diagonal(&batch, desc[3])), [0, 2]);
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn every_lane_observes_partial_progress_refusal_and_resumption() {
    use mopmesh::workgroup::SummaryReport;
    use workgroup::config::WorkgroupConfig;

    const SLOT: usize = Report::WORDS + SummaryReport::WORDS;
    let (device, queue) = gpu_device();
    let source = support::shader_from(
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/shaders"),
        "flat_legalize_lanes",
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("all-lane reports"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let batch = Batch::build(&[MeshInput::new(6, &FAN)]).unwrap();
    let xy = storage(&device, &POLYGON);
    let flags = storage(&device, &[0u32; 9]);
    for lanes in [1, 3, 64, 128, 256] {
        let gpu = GpuBatch::upload(&device, &batch).unwrap();
        let reports = storage(&device, &vec![INVALID; 3 * SLOT * lanes as usize]);
        let config = WorkgroupConfig::linear(lanes).with_scratch_words(2 * lanes);
        let pass = support::Kernel::new(&device, &module, "record", Some(config)).bind(&[
            (0, gpu.mesh()),
            (1, gpu.claims()),
            (2, gpu.edits()),
            (3, &xy),
            (4, &flags),
            (5, &reports),
        ]);
        let mut encoder = device.create_command_encoder(&Default::default());
        pass.encode(&mut encoder, 1u32);
        let words = read_words(&device, &queue, encoder, &reports);
        let (slots, remainder) = words.as_chunks::<SLOT>();
        assert!(remainder.is_empty());
        assert_eq!(slots.len(), 3 * lanes as usize);
        for (step, block) in slots.chunks_exact(lanes as usize).enumerate() {
            let (edit, live) = block[0].split_at(Report::WORDS);
            assert!(block.iter().all(|slot| slot == &block[0]));
            let r = Report::from_words(edit).unwrap();
            match step {
                0 => assert!(matches!(r, Report::BudgetExhausted(p)
                    if (p.passes,p.flips,p.remaining,p.revision) == (1,1,1,1))),
                1 => assert_eq!(r, Report::Refused(GridError::Layout)),
                _ => assert!(matches!(r, Report::Converged(p)
                    if (p.passes,p.flips,p.remaining,p.revision) == (1,1,0,2))),
            }
            assert!(
                matches!(SummaryReport::from_words(live), Some(SummaryReport::Ready(s))
                if s.revision == [1, 1, 2][step] && s.boundary_edges == 6)
            );
        }
        assert_eq!(
            download(&device, &queue, &gpu).layout().meshes()[0].revision,
            2
        );
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn flips_reuse_dirty_scratch_across_different_layouts() {
    use mopmesh::workgroup::gpu::BatchScratch;

    let (device, queue) = gpu_device();
    let quad = MeshInput::new(4, &QUAD);
    let small = Batch::build(&[quad]).unwrap();
    let large = Batch::build(&[quad; 3]).unwrap();
    let scratch = BatchScratch::new(&device, &[large.layout()]).unwrap();
    let legalizer =
        GridLegalizer::new(&device, GridConfig::default().lanes(3).pass_limit(1)).unwrap();
    for batch in [&small, &large, &small] {
        let n = batch.layout().meshes().len();
        let xy = storage(&device, &POINTS.repeat(n));
        let private = GpuBatch::upload(&device, batch).unwrap();
        let shared = scratch.upload(batch).unwrap();
        for buffer in [shared.claims(), shared.edits()] {
            queue.write_buffer(buffer, 0, &vec![0xad; buffer.size() as usize]);
        }
        let execute = |gpu: &GpuBatch| {
            let pass = legalizer.for_batch(gpu, &xy).unwrap();
            let reports = run(&device, &queue, &pass);
            // download validates the packed topology before comparison.
            (reports, download(&device, &queue, gpu))
        };
        let expected = execute(&private);
        let actual = execute(&shared);
        assert_eq!(actual, expected);
        assert_eq!(actual.0.len(), n);
        for (d, report) in batch.layout().meshes().iter().copied().zip(actual.0) {
            assert!(matches!(report, Report::Converged(r) if (r.flips, r.revision) == (1, 1)));
            assert_eq!(ends(&actual.1, d, diagonal(batch, d)), [1, 3]);
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn zero_budget_protection_refusal_and_freshness_are_per_mesh() {
    let (device, queue) = gpu_device();
    let q = MeshInput::new(4, &QUAD);
    let batch = Batch::build(&[
        q.with_spare(Counts {
            vertices: 3,
            edges: 3,
            faces: 2,
        }),
        q,
        MeshInput::new(4, &[[2, 1, 0], [3, 2, 0]]),
        q,
        q,
        q,
        MeshInput::new(0, &[]),
    ])
    .unwrap();
    let rows = batch.layout().sizes().rows;
    let desc = batch.layout().meshes();
    let mut points = vec![[0; 2]; rows.vertices as usize];
    for d in &desc[..6] {
        points[d.vertex_base as usize..][..4].copy_from_slice(&POINTS);
    }
    points[desc[3].vertex_base as usize + 1] = [0, 0];
    points[desc[4].vertex_base as usize + 3] = [3, 0];
    points[desc[5].vertex_base as usize] = [i32::MIN, 0];
    let mut locks = vec![0u32; rows.edges as usize];
    locks[(desc[1].edge_base + diagonal(&batch, desc[1])) as usize] = 0x8000_0000;
    let gpu = GpuBatch::upload(&device, &batch).unwrap();
    let xy = storage(&device, &points);
    let flags = storage(&device, &locks);
    let make = |limit| {
        GridLegalizer::new(&device, GridConfig::default().lanes(3).pass_limit(limit))
            .unwrap()
            .for_batch(&gpu, GridAttributes::new(&xy).protected_edges(&flags))
            .unwrap()
    };
    let inspect = make(0);
    let apply = make(1);
    let before = run(&device, &queue, &inspect);
    assert_eq!(download(&device, &queue, &gpu).words(), batch.words());
    for m in [0, 2] {
        assert!(
            matches!(before[m], Report::BudgetExhausted(r) if r.passes==0 && r.revision==0 && r.remaining==1)
        );
    }
    let after = run(&device, &queue, &apply);
    let updated = download(&device, &queue, &gpu);
    for m in [0, 2] {
        assert!(
            matches!(after[m],Report::Converged(r) if (r.passes,r.flips,r.revision)==(1,1,1)),
            "{after:?}"
        );
        assert_eq!(ends(&updated, desc[m], diagonal(&batch, desc[m])), [1, 3]);
    }
    assert_eq!(ends(&updated, desc[1], diagonal(&batch, desc[1])), [0, 2]);
    assert_eq!(
        &before[3..6],
        &[
            Report::Refused(GridError::Degenerate),
            Report::Refused(GridError::Winding),
            Report::Refused(GridError::Span)
        ]
    );
    for m in [1, 6] {
        assert!(matches!(after[m],Report::Converged(r) if r.flips==0 && r.revision==0));
    }
    for m in [1, 3, 4, 5, 6] {
        assert_eq!(before[m], after[m]);
    }
    let repeat = run(&device, &queue, &apply);
    assert!(matches!(repeat[0],Report::Converged(r) if r.passes==0 && r.revision==1));
    assert_eq!(download(&device, &queue, &gpu).words(), updated.words());

    // Overwrite a previous success with two different refusal paths.
    let poison = |word: u32| {
        queue.write_buffer(
            gpu.mesh(),
            u64::from(word) * 4,
            bytemuck::bytes_of(&INVALID),
        )
    };
    poison(desc[0].ev);
    let bad = run(&device, &queue, &apply);
    assert_eq!(bad[0], Report::Refused(GridError::Topology));
    assert_eq!(&bad[1..], &repeat[1..]);
    poison(0);
    assert_eq!(
        run(&device, &queue, &apply),
        vec![Report::Refused(GridError::Layout); desc.len()]
    );
}

#[test]
#[ignore = "requires a GPU adapter"]
fn preflight_checks_the_whole_binding_before_dispatch() {
    let (device, queue) = gpu_device();
    let batch = Batch::build(&[MeshInput::new(4, &QUAD)]).unwrap();
    let gpu = GpuBatch::upload(&device, &batch).unwrap();
    let xy = storage(&device, &POINTS);
    let short = storage(&device, &[0u32; 4]);
    let legal = GridLegalizer::new(&device, GridConfig::default().lanes(64).pass_limit(1)).unwrap();
    let inputs = GridBuffers {
        mesh: gpu.mesh(),
        claims: gpu.claims(),
        edits: gpu.edits(),
        attributes: GridAttributes::new(&xy),
    };
    for result in [
        legal.for_batch(&gpu, &short),
        legal.for_batch(&gpu, GridAttributes::new(&xy).protected_edges(&short)),
        legal.prepare(
            gpu.layout(),
            GridBuffers {
                edits: &short,
                ..inputs
            },
        ),
        legal.prepare(
            gpu.layout(),
            GridBuffers {
                claims: &short,
                ..inputs
            },
        ),
        legal.prepare_into(gpu.layout(), inputs, &short),
    ] {
        assert!(
            matches!(result, Err(SetupError::TooShort { .. })),
            "{result:?}"
        );
    }
    assert_eq!(
        legal.prepare_into(gpu.layout(), inputs, &xy).unwrap_err(),
        SetupError::AliasedBuffers
    );
    let output = storage(&device, &[INVALID; Report::WORDS * 2]);
    let pass = legal.prepare_into(gpu.layout(), inputs, &output).unwrap();
    assert_eq!(pass.output_bytes(), Report::BYTES as u64);
    assert!(matches!(run(&device,&queue,&pass)[0],Report::Converged(r) if r.flips==1));
    let words = read_words(
        &device,
        &queue,
        device.create_command_encoder(&Default::default()),
        &output,
    );
    assert_eq!(&words[Report::WORDS..], &[INVALID; Report::WORDS]);
    let empty = GpuBatch::upload(&device, &Batch::build(&[]).unwrap()).unwrap();
    let skip = legal.for_batch(&empty, &xy).unwrap();
    assert!(skip.is_empty());
    assert_eq!(skip.output_bytes(), 0);
    assert!(run(&device, &queue, &skip).is_empty());

    // A nonempty dispatch still binds a dummy word for the zero-edge table.
    let no_edges = Batch::build(&[MeshInput::new(0, &[]), MeshInput::new(1, &[])]).unwrap();
    let isolated = GpuBatch::upload(&device, &no_edges).unwrap();
    let pass = legal.for_batch(&isolated, &xy).unwrap();
    let reports = run(&device, &queue, &pass);
    assert_eq!(reports.len(), 2);
    for report in reports {
        assert!(
            matches!(report, Report::Converged(r) if (r.passes, r.flips, r.remaining) == (0,0,0))
        );
    }
    assert_eq!(download(&device, &queue, &isolated), no_edges);
}

// Reconstruct adjacency from the triangles. This small fixture fits i128
// easily. Orient the opposite corners independently of stored edge direction.
fn violations(batch: &Batch, points: &[Point], flags: &[u32]) -> u32 {
    let d = batch.layout().meshes()[0];
    let mut opposite = std::collections::BTreeMap::<[u32; 2], Vec<u32>>::new();
    for f in 0..d.face_count {
        let [a, b, c] = std::array::from_fn(|i| {
            let directed = batch.words()[(d.fe + 3 * f) as usize + i];
            batch.words()[(d.ev + directed) as usize]
        });
        for (mut pair, v) in [([a, b], c), ([b, c], a), ([c, a], b)] {
            pair.sort();
            opposite.entry(pair).or_default().push(v);
        }
    }
    let cross = |a: [i128; 2], b: [i128; 2]| a[0] * b[1] - a[1] * b[0];
    let diff = |a: Point, b: Point| {
        [
            i128::from(a[0]) - i128::from(b[0]),
            i128::from(a[1]) - i128::from(b[1]),
        ]
    };
    let orient = |a, b, c| cross(diff(b, a), diff(c, a)).signum();
    let mut n = 0;
    for e in 0..d.edge_count {
        if flags[e as usize] != 0 {
            continue;
        }
        let pair = ends(batch, d, e);
        let &[v, w] = opposite[&pair].as_slice() else {
            continue;
        };
        let [a, b] = pair.map(|id| points[id as usize]);
        let [c, t] = [v, w].map(|id| points[id as usize]);
        let sign = orient(a, b, c);
        assert_eq!(sign * orient(a, b, t), -1);
        if orient(c, t, a) * orient(c, t, b) != -1 {
            continue;
        }
        let [x, y, z] = [a, b, c].map(|p| diff(p, t));
        let norm = |x: [i128; 2]| x[0] * x[0] + x[1] * x[1];
        let circle = sign * (norm(x) * cross(y, z) - norm(y) * cross(x, z) + norm(z) * cross(x, y));
        n += u32::from(circle > 0 || (circle == 0 && c.min(t) < a.min(b)));
    }
    n
}

#[test]
#[ignore = "requires a GPU adapter"]
fn bounded_passes_match_an_independent_scan_and_resume_to_the_same_mesh() {
    let (device, queue) = gpu_device();
    let side = 13;
    let mut points = vec![];
    let mut faces = vec![];
    for y in 0..side {
        for x in 0..side {
            points.push([(10 * x + 3 * y) as i32, (10 * y) as i32]);
            if x + 1 < side && y + 1 < side {
                let a = y * side + x;
                faces.extend([[a, a + 1, a + side + 1], [a, a + side + 1, a + side]]);
            }
        }
    }
    let batch = Batch::build(&[MeshInput::new(side * side, &faces)]).unwrap();
    let d = batch.layout().meshes()[0];
    let mut flags = vec![0u32; d.edge_count as usize];
    let center = 5 * side + 5;
    let locked = (0..d.edge_count)
        .find(|&e| ends(&batch, d, e) == [center, center + side + 1])
        .unwrap();
    flags[locked as usize] = 1;
    let initial = violations(&batch, &points, &flags);
    assert_eq!(initial, 143);
    let xy = storage(&device, &points);
    let protected = storage(&device, &flags);
    let validate = Validator::new(&device, 64).unwrap();
    let mut reference = None;
    for lanes in [1, 3, 64, 128, 256] {
        let gpu = GpuBatch::upload(&device, &batch).unwrap();
        let one = GridLegalizer::new(&device, GridConfig::default().lanes(lanes).pass_limit(1))
            .unwrap()
            .for_batch(&gpu, GridAttributes::new(&xy).protected_edges(&protected))
            .unwrap();
        let more = GridLegalizer::new(&device, GridConfig::default().lanes(lanes).pass_limit(128))
            .unwrap()
            .for_batch(&gpu, GridAttributes::new(&xy).protected_edges(&protected))
            .unwrap();
        let Report::BudgetExhausted(first) = run(&device, &queue, &one)[0] else {
            panic!("one round cannot settle")
        };
        assert_eq!((first.passes, first.revision), (1, 1));
        let partial = download(&device, &queue, &gpu);
        assert_eq!(first.remaining, violations(&partial, &points, &flags));
        assert!(first.remaining < initial);
        let mut encoder = device.create_command_encoder(&Default::default());
        more.encode(&mut encoder);
        let verify = validate.for_batch(&gpu).unwrap();
        verify.encode(&mut encoder);
        let checks = read_words(&device, &queue, encoder, verify.reports());
        assert!(
            mopmesh::workgroup::ValidationReport::from_words(&checks)
                .unwrap()
                .valid()
        );
        let report = read_words(
            &device,
            &queue,
            device.create_command_encoder(&Default::default()),
            more.reports(),
        );
        let Some(Report::Converged(done)) = Report::from_words(&report) else {
            panic!("{report:?}")
        };
        assert_eq!(done.revision, 2);
        assert_eq!(first.flips + done.flips, initial);
        let final_batch = download(&device, &queue, &gpu);
        assert_eq!(ends(&final_batch, d, locked), ends(&batch, d, locked));
        assert_eq!(violations(&final_batch, &points, &flags), 0);
        if let Some(previous) = &reference {
            assert_eq!(final_batch.words(), previous);
        }
        reference = Some(final_batch.words().to_vec());
        let last = run(&device, &queue, &one);
        assert!(matches!(last[0],Report::Converged(r) if r.flips==0 && r.revision==2));
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn cocircular_fan_resume_matches_one_shot_in_both_windings_and_across_wrap() {
    use mopmesh::workgroup::{DESC_WORDS, HEADER_WORDS};
    let (device, queue) = gpu_device();
    let reverse = FAN.map(|[a, b, c]| [5 - c, 5 - b, 5 - a]);
    let src = MeshInput::new(6, &FAN);
    let batch = Batch::build(&[src, src, MeshInput::new(6, &reverse)]).unwrap();
    let mut words = batch.words().to_vec();
    words[HEADER_WORDS + 12] = u32::MAX;
    let batch = Batch::from_words(words).unwrap();
    let desc = batch.layout().meshes();
    let mut points = POLYGON.repeat(3);
    points[12..].reverse();
    let mut flags = vec![0u32; batch.layout().sizes().rows.edges as usize];
    flags[(desc[1].edge_base + diagonal(&batch, desc[1])) as usize] = 1;
    let xy = storage(&device, &points);
    let protected = storage(&device, &flags);
    let make = |batch: &GpuBatch, limit| {
        GridLegalizer::new(&device, GridConfig::default().lanes(64).pass_limit(limit))
            .unwrap()
            .for_batch(batch, GridAttributes::new(&xy).protected_edges(&protected))
            .unwrap()
    };
    let single = GpuBatch::upload(&device, &batch).unwrap();
    let reports = run(&device, &queue, &make(&single, 2));
    for (i, r) in reports.iter().enumerate() {
        let Report::Converged(progress) = r else {
            panic!("{reports:?}")
        };
        assert_eq!(progress.flips, if i == 1 { 1 } else { 2 });
        assert_eq!(progress.passes, progress.flips);
        assert_eq!(progress.revision, u32::from(i != 0));
    }
    let final_mesh = download(&device, &queue, &single);
    let resumed = GpuBatch::upload(&device, &batch).unwrap();
    let once = make(&resumed, 1);
    let first = run(&device, &queue, &once);
    assert!(matches!(first[0],Report::BudgetExhausted(r) if r.remaining==1 && r.revision==0));
    let second = run(&device, &queue, &once);
    assert!(matches!(second[0],Report::Converged(r) if r.flips==1 && r.revision==1));
    assert!(matches!(second[1],Report::Converged(r) if r.flips==0 && r.revision==1));
    let mut expected = final_mesh.words().to_vec();
    for m in [0, 2] {
        expected[HEADER_WORDS + m * DESC_WORDS + 12] += 1;
    }
    let actual = download(&device, &queue, &resumed);
    assert_eq!(actual.words(), expected);
    let diagonals = |m: usize| {
        let d = desc[m];
        let mut pairs: Vec<_> = (0..d.edge_count)
            .filter(|&e| {
                let i = (d.ef + 2 * e) as usize;
                !actual.words()[i..i + 2].contains(&INVALID)
            })
            .map(|e| {
                let pair = ends(&actual, d, e);
                if m == 2 {
                    [5 - pair[1], 5 - pair[0]]
                } else {
                    pair
                }
            })
            .collect();
        pairs.sort();
        pairs
    };
    assert_eq!(diagonals(0), [[0, 3], [1, 3], [3, 5]]);
    assert_eq!(diagonals(2), diagonals(0));
    assert_eq!(diagonals(1), [[0, 2], [0, 3], [3, 5]]);
}
