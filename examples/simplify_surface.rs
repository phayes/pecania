//! Keep an existing road while simplifying two copies of a small terrain.
//! cargo run --release --example simplify_surface
#[path = "support/buffers.rs"]
mod support;

use mopmesh::workgroup::{Batch, MeshInput, SimplificationStop, VertexReport, gpu::Simplification};
use support::{device, finish, storage, take};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (device, queue) = device()?;
    let road = [8, 9, 17, 24, 25];
    let mut triangles = Vec::new();
    for y in 0..4 {
        for x in 0..6 {
            let v = 7 * y + x;
            triangles.extend([[v, v + 1, v + 8], [v, v + 8, v + 7]]);
        }
    }
    let ground = MeshInput::new(35, &triangles);
    let batch = Batch::build(&[ground, ground])?;
    let mut constraints = batch.constraints()?;
    constraints.protect_polyline(0, &road)?;
    let pins = storage(&device, "road", constraints.pinned_vertices().as_slice());

    let rows: Vec<_> = (0..35)
        .map(|v| [(v % 7) as f32, (v / 7) as f32, 0., 0.])
        .collect();
    let gpu = batch.upload(&device)?;
    let source = gpu.positions(&storage(&device, "points", &rows.repeat(2)))?;
    let plan = Simplification::to_faces(20, 16).lock(&pins);
    let pass = gpu.simplify(&source, plan)?;
    let normals = pass.output().vertex_normals(pass.positions())?;
    let mut reports = pass.prepare_readback()?;

    // One submission. A rendering pass could use the positions and
    // normals here too. Read back only to check the example.
    let mut encoder = device.create_command_encoder(&Default::default());
    source.mark_written(&mut encoder);
    pass.encode(&mut encoder);
    normals.encode(&mut encoder);
    reports.encode(&mut encoder)?;
    let data = finish(
        &device,
        &queue,
        encoder,
        &[
            pass.output().mesh(),
            pass.vertex_origins(),
            normals.reports(),
        ],
    )?;
    let reports = pollster::block_on(reports.readback())?;
    let mut words = data.as_slice();
    let output = Batch::from_words(take(&mut words, batch.words().len()))?;
    let origins = take::<u32>(&mut words, rows.len() * 2);
    for (m, r) in reports.iter().enumerate() {
        let slot = take::<u32>(&mut words, VertexReport::WORDS);
        let normals = VertexReport::from_words(&slot).ok_or("invalid normal report")?;
        assert!(r.positions.normals_match(normals));
        println!(
            "mesh {m} finished at {} faces after {} edits ({:?})",
            r.faces, r.edits, r.stop
        );
    }
    assert_eq!(reports[0].stop, SimplificationStop::Constrained);
    assert_eq!(reports[1].stop, SimplificationStop::Reached);

    // Original IDs survive compaction. Look up each segment in either direction.
    let mesh = output.mesh(0)?;
    for &[a, b] in road.array_windows() {
        assert!(mesh.edges().iter().any(|edge| {
            let ends = edge.map(|v| origins[v as usize]);
            ends == [a, b] || ends == [b, a]
        }));
    }
    Ok(())
}
