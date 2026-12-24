//! Measure how long Pecania and Crater take to classify points as inside or outside a closed mesh.
use crate::gpu::Gpu;
use crate::meshes;
use crate::race;
use crater::gpu_asset::GpuMeshDevice;
use crater::{FillRule, MeshQuery, Vec3};
use pecania::workgroup::gpu::Preparation;
use pecania::workgroup::{PointJob, PointWinding, QueryStatus};
use pollster::block_on;

/// Times both libraries on the same points around the mesh. Crater also computes the distance to
/// the surface, so the benchmark runs Pecania twice per round, once for containment alone and once
/// with a nearest-point search.
pub fn time(name: &str, rounds: usize) {
    const COUNT: usize = 1 << 18;
    let gpu = Gpu::new();
    let shape = meshes::load(name);
    let queries = meshes::queries(&shape, COUNT);
    let (batch, positions) = gpu.build(std::slice::from_ref(&shape));
    let options = Preparation::new(shape.faces.len() as u32).with_index();
    let surface = batch.prepare_surface(&positions, options).unwrap();
    let rows = queries.points.iter().map(|&p| PointJob::new(0, 1, p));
    let jobs = gpu.buffer(&rows.map(PointJob::words).collect::<Vec<_>>());
    let side = surface.winding(&jobs, COUNT as u32).unwrap();
    let near = surface.nearest(&jobs, COUNT as u32).unwrap();
    let mut encoder = gpu.encoder();
    surface.encode(&mut encoder);
    side.encode(&mut encoder);
    let bytes = PointWinding::BYTES * COUNT;
    let words = gpu.read(encoder, &[(side.reports(), bytes as u64)]);

    let mesh = shape.crater();
    let points: Vec<_> = queries.points.iter().map(|&p| Vec3::from(p)).collect();
    let cpu = MeshQuery::new(&mesh);
    let device = block_on(GpuMeshDevice::request()).unwrap();
    let crater = device.prepare_mesh_query(&mesh).unwrap();
    let mut signed = crater
        .prepare_signed_distances(&points, FillRule::EvenOdd)
        .unwrap();

    // Match Crater's exact CPU test by counting a point as inside when an odd number of shells
    // enclose it. Reversing a shell changes the sign of its contribution but preserves parity.
    let (mut inside, mut differ, mut visits) = (0, 0, 0);
    for (row, &point) in words.chunks(PointWinding::BYTES / 4).zip(&points) {
        let hit = PointWinding::from_bytes(bytemuck::cast_slice(row)).expect("incomplete search");
        assert_eq!(hit.status, QueryStatus::Hit, "Pecania refused this mesh");
        let odd = hit.winding % 2 != 0;
        inside += usize::from(odd);
        differ += usize::from(odd != cpu.contains(point, FillRule::EvenOdd));
        visits += hit.visits as usize;
    }
    println!("{inside} of {COUNT} points inside; {differ} disagree with Crater's exact test");
    println!("search steps per point: {}", visits / COUNT);
    assert!(
        differ <= COUNT / 100_000,
        "the two libraries disagree on the side"
    );

    race(
        &format!(
            "Inside or outside, {COUNT} points, {} triangles",
            shape.faces.len()
        ),
        3,
        rounds,
        vec![
            (
                "Pecania GPU, side only",
                Box::new(|_| {
                    let mut encoder = gpu.encoder();
                    side.encode(&mut encoder);
                    gpu.wait(encoder);
                }),
            ),
            (
                "Pecania GPU, side and distance",
                Box::new(|_| {
                    let mut encoder = gpu.encoder();
                    side.encode(&mut encoder);
                    near.encode(&mut encoder);
                    gpu.wait(encoder);
                }),
            ),
            (
                "Crater GPU, side and distance",
                Box::new(|_| {
                    block_on(signed.project_resident().unwrap().wait_retain()).unwrap();
                }),
            ),
        ],
    );
}
