//! Prepared topology-only legalization, using just the public API.
#[path = "support/device.rs"]
mod device;
use device::{gpu_device, read_words};
use mopmesh::wgpu::{self, util::DeviceExt};
use mopmesh::workgroup::{
    Batch, Counts, GridError, INVALID, LegalizationReport as Report, MeshDesc, MeshInput,
    gpu::{GpuBatch, GridBuffers, GridLegalizer, LegalizationPass, SetupError, Validator},
};
type Point = [i32; 2];
const QUAD: [[u32; 3]; 2] = [[0, 1, 2], [0, 2, 3]];
const POINTS: [Point; 4] = [[0, 0], [2, 0], [3, 2], [0, 1]];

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
fn flips_reuse_dirty_scratch_across_different_layouts() {
    use mopmesh::workgroup::gpu::BatchScratch;

    let (device, queue) = gpu_device();
    let quad = MeshInput::new(4, &QUAD);
    let small = Batch::build(&[quad]).unwrap();
    let large = Batch::build(&[quad; 3]).unwrap();
    let scratch = BatchScratch::new(&device, &[large.layout()]).unwrap();
    let legalizer = GridLegalizer::new(&device, 3, 1).unwrap();
    for batch in [&small, &large, &small] {
        let n = batch.layout().meshes().len();
        let xy = storage(&device, &POINTS.repeat(n));
        let private = GpuBatch::upload(&device, batch).unwrap();
        let shared = scratch.upload(batch).unwrap();
        for buffer in [shared.claims(), shared.edits()] {
            queue.write_buffer(buffer, 0, &vec![0xad; buffer.size() as usize]);
        }
        let execute = |gpu: &GpuBatch| {
            let pass = legalizer.for_batch(gpu, &xy, None).unwrap();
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
        GridLegalizer::new(&device, 3, limit)
            .unwrap()
            .for_batch(&gpu, &xy, Some(&flags))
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
    let legal = GridLegalizer::new(&device, 64, 1).unwrap();
    let inputs = GridBuffers {
        mesh: gpu.mesh(),
        claims: gpu.claims(),
        edits: gpu.edits(),
        points: &xy,
        protected_edges: None,
    };
    for result in [
        legal.for_batch(&gpu, &short, None),
        legal.for_batch(&gpu, &xy, Some(&short)),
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
    let skip = legal.for_batch(&empty, &xy, None).unwrap();
    assert!(skip.is_empty());
    assert_eq!(skip.output_bytes(), 0);
    assert!(run(&device, &queue, &skip).is_empty());

    // A nonempty dispatch still binds a dummy word for the zero-edge table.
    let no_edges = Batch::build(&[MeshInput::new(0, &[]), MeshInput::new(1, &[])]).unwrap();
    let isolated = GpuBatch::upload(&device, &no_edges).unwrap();
    let pass = legal.for_batch(&isolated, &xy, None).unwrap();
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
        let one = GridLegalizer::new(&device, lanes, 1)
            .unwrap()
            .for_batch(&gpu, &xy, Some(&protected))
            .unwrap();
        let more = GridLegalizer::new(&device, lanes, 128)
            .unwrap()
            .for_batch(&gpu, &xy, Some(&protected))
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
    let polygon = [[5i32, 0], [3, 4], [-3, 4], [-5, 0], [-3, -4], [3, -4]];
    let fan = [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]];
    let reverse = fan.map(|[a, b, c]| [5 - c, 5 - b, 5 - a]);
    let src = MeshInput::new(6, &fan);
    let batch = Batch::build(&[src, src, MeshInput::new(6, &reverse)]).unwrap();
    let mut words = batch.words().to_vec();
    words[HEADER_WORDS + 12] = u32::MAX;
    let batch = Batch::from_words(words).unwrap();
    let desc = batch.layout().meshes();
    let mut points = polygon.repeat(3);
    points[12..].reverse();
    let mut flags = vec![0u32; batch.layout().sizes().rows.edges as usize];
    flags[(desc[1].edge_base + diagonal(&batch, desc[1])) as usize] = 1;
    let xy = storage(&device, &points);
    let protected = storage(&device, &flags);
    let make = |batch: &GpuBatch, limit| {
        GridLegalizer::new(&device, 64, limit)
            .unwrap()
            .for_batch(batch, &xy, Some(&protected))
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
