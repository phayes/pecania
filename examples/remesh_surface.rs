//! Protect a road on one tile. Grow its neighbor and retry the blocked
//! split without recapturing the original surface.
//! cargo run --release --example remesh_surface
#[path = "support/buffers.rs"]
mod support;

use mopmesh::{
    ElementKind,
    workgroup::{
        Batch, MeshInput, RemeshingReport, RemeshingStop,
        gpu::{AttributeCopy, Remeshing},
    },
};
use support::{device, finish, storage, take};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (device, queue) = device()?;
    let tile = MeshInput::new(4, &[[0, 1, 3], [0, 3, 2]]);
    let batch = Batch::build(&[tile, tile])?;
    let points = [
        [0f32, 0., 0., 0.],
        [1., 0., 0., 0.],
        [0., 1., 0., 0.],
        [1., 1., 0., 0.],
    ];
    let mut marks = batch.constraints()?;
    marks.protect_polyline(1, &[0, 3])?;
    let edges = storage(&device, "road", marks.protected_edges().as_slice());
    let gpu = batch.upload(&device)?;
    let source = gpu.positions(&storage(&device, "points", &points.repeat(2)))?;
    let original = gpu.capture_surface(&source, 16)?;
    let plan = Remeshing::uniform(&original, 1., 4);
    let first = gpu.remesh(&source, plan.protect(&edges))?;
    let mut encoder = device.create_command_encoder(&Default::default());
    source.mark_written(&mut encoder);
    original.encode(&mut encoder);
    first.encode(&mut encoder);
    let raw = finish(&device, &queue, encoder, &[first.reports()])?;
    let mut capacities = Vec::new();
    let (slots, remainder) = raw.as_chunks::<{ RemeshingReport::WORDS }>();
    assert!(remainder.is_empty());
    for (m, slot) in slots.iter().enumerate() {
        let report = RemeshingReport::from_words(slot).ok_or("missing report")?;
        assert!(report.usable());
        println!(
            "tile {m} stopped at {:?} with {} long edges",
            report.stop, report.geometry.long_edges
        );
        // These inputs have no spare capacity. For an existing reserve
        // keep at least the old capacity in each domain.
        capacities.push(report.required_capacity().unwrap_or(report.counts));
    }
    assert_eq!(capacities[0].vertices, 5);
    assert_eq!(capacities[1].vertices, 4);

    // Replay from the unchanged input. Only tile 0 grows. Moving tile 1
    // to its new bases also moves its points and protected segment.
    let larger = batch.layout().grow_to(&capacities)?;
    let values = storage(
        &device,
        "larger points",
        larger.vertex_values([0f32; 4])?.as_slice(),
    );
    let road = storage(&device, "larger road", larger.edge_values(0u32)?.as_slice());
    let growth = gpu.prepare_growth(
        &capacities,
        &[
            AttributeCopy {
                kind: ElementKind::Vertex,
                row_bytes: 16,
                source: source.values(),
                destination: &values,
            },
            AttributeCopy {
                kind: ElementKind::Edge,
                row_bytes: 4,
                source: &edges,
                destination: &road,
            },
        ],
    )?;
    let mut encoder = device.create_command_encoder(&Default::default());
    let grown = growth.encode(&mut encoder);
    let current = grown.positions(&values)?;
    let retry = grown.remesh(&current, plan.protect(&road))?;
    let mut reports = retry.prepare_readback()?;
    current.mark_written(&mut encoder);
    retry.encode(&mut encoder);
    reports.encode(&mut encoder)?;
    let raw = finish(&device, &queue, encoder, &[retry.output().mesh()])?;
    let result = Batch::from_words(take(
        &mut raw.as_slice(),
        larger.sizes().mesh_words as usize,
    ))?;
    let reports = pollster::block_on(reports.readback())?;
    assert!(reports.iter().all(|r| r.stop == RemeshingStop::Stationary));
    assert_eq!(reports[0].splits, 1);
    assert_eq!(reports[0].geometry.long_edges, 0);
    assert_eq!(reports[1].geometry.protected_violations, 1);
    let edge = result.mesh(1)?.edge_between(0, 3)?;
    println!("Tile 0 split its diagonal. Tile 1 kept the road on edge {edge}.");
    Ok(())
}
