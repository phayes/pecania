//! Run WGSL from the independent WESL project. No application shader is
//! linked here. The caller owns the bindings, budgets and scheduling.
use mixed_consumer::{Kernel, device, finish, storage, take};
use mopmesh::{
    wgpu,
    workgroup::{
        Batch, Counts, GridError, LegalizationReport as Edit, MeshInput, SummaryReport as Summary,
        gpu::{GridAttributes, GridConfig, GridLegalizer, Runtime},
    },
};
use workgroup::config::WorkgroupConfig;

const N: usize = 5;
const TILE: usize = 2 * Edit::WORDS + Summary::WORDS;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (device, queue) = device();
    let runtime = Runtime::new(&device);
    let quad = MeshInput::new(4, &[[0, 1, 2], [0, 2, 3]]);
    let batch = Batch::build(&[
        quad.with_spare(Counts {
            vertices: 3,
            edges: 2,
            faces: 1,
        }),
        quad,
        quad,
        quad,
        MeshInput::new(0, &[]),
    ])?;
    let mut points = batch.layout().vertex_values([0i32; 2])?;
    for m in 0..4 {
        points.mesh_mut(m)?[..4].copy_from_slice(&[[0, 0], [2, 0], [3, 2], [0, 1]]);
    }
    // Two free quads flank a protected quad and an invalid projection.
    // The final mesh is empty.
    let mut flags = batch.layout().edge_values(0u32)?;
    flags.set(1, batch.mesh(1)?.edge_between(0, 2)?, 1)?;
    points.set(2, 1, [0, 0])?;
    let xy = storage(&device, "xy", points.as_slice());
    let locked = storage(&device, "protected edges", flags.as_slice());
    let attributes = GridAttributes::new(&xy).protected_edges(&locked);

    for lanes in [3, 64] {
        let config = WorkgroupConfig::linear(lanes).with_scratch_words(2 * lanes);
        let kernel = |entry, source: &'static str| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(entry),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            Kernel::new(&device, &module, entry, Some(config))
        };
        let update = kernel("update", include_str!("../../shaders/update.wgsl"));
        let custom = kernel("count", include_str!("../../shaders/count.wgsl"));
        let packaged = kernel("summarize", include_str!("../../shaders/summarize.wgsl"));
        let config = GridConfig::default().lanes(lanes);
        let inspect = GridLegalizer::new(&device, config.pass_limit(0))?;
        let apply = GridLegalizer::new(&device, config.pass_limit(1))?;
        let dirty_tiles = [[u32::MAX; TILE]; N];
        let dirty_reports = [[u32::MAX; Summary::WORDS]; N];
        let tiles = storage(&device, "combined", &dirty_tiles);
        let a = storage(&device, "custom summary", &dirty_reports);
        let b = storage(&device, "packaged summary", &dirty_reports);
        // The Rust pipeline has a single limit for the whole batch.
        // Capture both states and select the reference per mesh below.
        // Swap the two free quads' budgets while reusing the outputs.
        for limits in [[1u32; N], [1, 1, 0, 0, 0], [0, 1, 1, 1, 0], [0; N]] {
            // A skipped write must fail even on an unchanged neighbor.
            queue.write_buffer(&tiles, 0, bytemuck::cast_slice(&dirty_tiles));
            for output in [&a, &b] {
                queue.write_buffer(output, 0, bytemuck::cast_slice(&dirty_reports));
            }
            let app = runtime.upload(&batch)?;
            let reference = runtime.upload(&batch)?;
            let budgets = storage(&device, "budgets", &limits);
            let before = inspect.for_batch(&reference, attributes)?;
            let initial_summary = reference.summarize()?;
            let edit = apply.for_batch(&reference, attributes)?;
            let after = reference.summarize()?;

            let mut encoder = device.create_command_encoder(&Default::default());
            // One extra group exercises each shader's result-length guard.
            update
                .bind(&[
                    (0, &tiles),
                    (1, app.mesh()),
                    (2, app.claims()),
                    (3, app.edits()),
                    (4, &xy),
                    (5, &locked),
                    (6, &budgets),
                ])
                .encode(&mut encoder, N as u32 + 1);
            // The application puts results first. The package puts them last.
            custom
                .bind(&[(0, &a), (1, app.mesh())])
                .encode(&mut encoder, N as u32 + 1);
            packaged
                .bind(&[(0, app.mesh()), (1, &b)])
                .encode(&mut encoder, N as u32 + 1);
            before.encode(&mut encoder);
            initial_summary.encode(&mut encoder);
            edit.encode(&mut encoder);
            after.encode(&mut encoder);
            let words = finish(
                &device,
                &queue,
                encoder,
                &[
                    &tiles,
                    &a,
                    &b,
                    before.reports(),
                    initial_summary.reports(),
                    edit.reports(),
                    after.reports(),
                    app.mesh(),
                    reference.mesh(),
                ],
            );
            verify(&words, &batch, limits)?;
            println!(
                "WESL reports and topology agree with Rust at {lanes} lanes and limits {limits:?}"
            );
        }
    }
    Ok(())
}

fn verify(
    mut rest: &[u32],
    batch: &Batch,
    limits: [u32; N],
) -> Result<(), Box<dyn std::error::Error>> {
    let combined = take::<[u32; TILE]>(&mut rest, N);
    let custom = take::<[u32; Summary::WORDS]>(&mut rest, N);
    let packaged = take::<[u32; Summary::WORDS]>(&mut rest, N);
    let before = take::<[u32; Edit::WORDS]>(&mut rest, N);
    let old = take::<[u32; Summary::WORDS]>(&mut rest, N);
    let edits = take::<[u32; Edit::WORDS]>(&mut rest, N);
    let after = take::<[u32; Summary::WORDS]>(&mut rest, N);
    assert_eq!(custom, packaged);
    let live = take::<u32>(&mut rest, batch.words().len());
    if limits == [1; N] {
        assert_eq!(live, rest);
    } else if limits == [0; N] {
        assert_eq!(live, batch.words());
    }
    let mesh = Batch::from_words(live)?;
    let edited = Batch::from_words(rest.to_vec())?;
    for (m, tile) in combined.iter().enumerate() {
        let (initial, tail) = tile.split_at(Edit::WORDS);
        let (result, snapshot) = tail.split_at(Edit::WORDS);
        assert_eq!(initial, before[m]);
        let apply = limits[m] != 0;
        assert_eq!(result, if apply { edits[m] } else { before[m] });
        assert_eq!(custom[m], if apply { after[m] } else { old[m] });
        let expected = if apply { &edited } else { batch };
        assert_eq!(mesh.mesh(m)?.edges(), expected.mesh(m)?.edges());
        let report = Edit::from_words(result).ok_or("missing edit report")?;
        let Some(Summary::Ready(stats)) = Summary::from_words(&custom[m]) else {
            return Err("missing live summary".into());
        };
        let free = m == 0 || m == 3;
        let demand = Edit::from_words(initial).ok_or("missing inspection report")?;
        if free {
            assert!(matches!(demand, Edit::BudgetExhausted(p)
                        if p.remaining == 1 && p.flips == 0 && p.revision == 0));
        } else if m == 2 {
            assert_eq!(demand, Edit::Refused(GridError::Degenerate));
        } else {
            assert!(matches!(demand, Edit::Converged(p) if p.flips == 0 && p.revision == 0));
        }
        assert_eq!(stats.revision, u32::from(free && apply));
        assert_eq!(stats.counts.faces, if m == 4 { 0 } else { 2 });
        for f in 0..stats.counts.faces {
            assert_eq!(
                mesh.mesh(m)?.face_vertices(f)?,
                expected.mesh(m)?.face_vertices(f)?
            );
        }
        if m != 4 {
            let (u, v) = if free && apply { (1, 3) } else { (0, 2) };
            mesh.mesh(m)?.edge_between(u, v)?;
        }
        if m == 2 {
            assert_eq!(report, Edit::Refused(GridError::Degenerate));
            assert_eq!(snapshot, [0; Summary::WORDS]);
        } else {
            assert_eq!(snapshot, custom[m]);
            if free && !apply {
                assert!(matches!(report, Edit::BudgetExhausted(p) if p.remaining == 1));
            } else {
                assert!(matches!(report, Edit::Converged(p) if p.flips == stats.revision));
            }
        }
    }
    Ok(())
}
