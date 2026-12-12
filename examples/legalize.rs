//! Change only one of two projected quads. No custom shader required.
//! cargo run --release --example legalize
#[path = "support/buffers.rs"]
mod buffers;

use buffers::{device, finish, storage, take};
use mopmesh::workgroup::{
    Batch, Counts, LegalizationReport, MeshInput, SummaryReport,
    gpu::{GridAttributes, GridConfig, GridLegalizer, Runtime},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn main() -> Result<()> {
    let (device, queue) = device()?;
    let runtime = Runtime::new(&device);
    let config = GridConfig::default().lanes(128).pass_limit(16);
    let legalizer = GridLegalizer::new(&device, config)?;

    let quad = MeshInput::new(4, &[[0, 1, 2], [0, 2, 3]]);
    let padded = quad.with_spare(Counts {
        vertices: 4,
        edges: 5,
        faces: 1,
    });
    // Rebind the same pipeline to a second layout with the protection
    // reversed. Using stale point or flag offsets would change the result.
    for (inputs, protected) in [([quad, quad], 1), ([padded, quad], 0)] {
        let batch = Batch::build(&inputs)?;
        let mut points = batch.layout().vertex_values([0i32; 2])?;
        // Stale position offsets see a square whose diagonal is already
        // legal. Stale edge offsets see only protected edges.
        let spare = &mut points.mesh_mut(0)?[4..];
        if !spare.is_empty() {
            spare.copy_from_slice(&[[0, 0], [2, 0], [2, 2], [0, 2]]);
        }
        let mut flags = batch.layout().edge_values(1u32)?;
        for m in 0..2 {
            points.mesh_mut(m)?[..4].copy_from_slice(&[[0, 0], [2, 0], [3, 2], [0, 1]]);
            flags.mesh_mut(m)?[..batch.mesh(m)?.edges().len()].fill(0);
        }
        let diagonal = batch.mesh(protected)?.edge_between(0, 2)?;
        flags.set(protected, diagonal, 1)?;
        let xy = storage(&device, "grid points", points.as_slice_for(batch.layout())?);
        let locked = storage(
            &device,
            "protected edges",
            flags.as_slice_for(batch.layout())?,
        );
        let grid = GridAttributes::new(&xy).protected_edges(&locked);

        let run = |pipeline: Option<&GridLegalizer>| -> Result<_> {
            let gpu = runtime.upload(&batch)?;
            let before = gpu.summarize()?;
            let edit = match pipeline {
                None => gpu.legalize(grid)?,
                Some(pipeline) => pipeline.for_batch(&gpu, grid)?,
            };
            let after = gpu.summarize()?;

            // Record all three passes and keep the results separate.
            let mut old = before.prepare_readback()?;
            let mut edits = edit.prepare_readback()?;
            let mut new = after.prepare_readback()?;
            let mut encoder = device.create_command_encoder(&Default::default());
            before.encode(&mut encoder);
            edit.encode(&mut encoder);
            after.encode(&mut encoder);
            old.encode(&mut encoder)?;
            edits.encode(&mut encoder)?;
            new.encode(&mut encoder)?;

            // The example also retrieves the final mesh and constraints
            // to verify the actual diagonals. Submit once and drive polling.
            let words = finish(&device, &queue, encoder, &[gpu.mesh(), &locked])?;
            let mut rest = words.as_slice();
            assert_eq!(gpu.mesh().size(), size_of_val(batch.words()) as u64);
            let live = Batch::from_words(take(&mut rest, batch.words().len()))?;
            assert_eq!(rest, flags.as_slice());
            Ok((
                old.try_readback()?.ok_or("before map pending")?,
                edits.try_readback()?.ok_or("edit map pending")?,
                new.try_readback()?.ok_or("after map pending")?,
                live,
            ))
        };

        let defaults = run(None)?;
        assert_eq!(run(Some(&legalizer))?, defaults);
        let (old, results, new, live) = defaults;
        assert_eq!((old.len(), results.len(), new.len()), (2, 2, 2));
        for i in 0..2 {
            let (SummaryReport::Ready(a), SummaryReport::Ready(b)) = (old[i], new[i]) else {
                return Err("summary failed".into());
            };
            let LegalizationReport::Converged(progress) = results[i] else {
                return Err(format!("mesh {i} requires attention {:?}", results[i]).into());
            };
            let changed = u32::from(i != protected);
            assert_eq!((progress.flips, progress.remaining), (changed, 0));
            assert_eq!((a.revision, b.revision), (0, changed));
            assert_eq!(progress.revision, b.revision);
            assert_eq!(
                a.counts,
                Counts {
                    vertices: 4,
                    edges: 5,
                    faces: 2
                }
            );
            assert_eq!((a.boundary_edges, a.isolated_vertices), (4, 0));
            assert_eq!(a.counts, b.counts);
            let mesh = live.mesh(i)?;
            let (u, v) = if i == protected { (0, 2) } else { (1, 3) };
            assert_eq!(mesh.edge_between(u, v)?, batch.mesh(i)?.edge_between(0, 2)?);
            println!(
                "mesh {i}   diagonal {u}–{v}   flips {}   revision {} -> {}",
                progress.flips, a.revision, b.revision
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a GPU adapter"]
fn reuse_legalizer_across_packed_and_padded_quads() {
    main().unwrap();
}
