//! Compare Pecania and Crater timings for preparing a mesh, drawing surface points and measuring
//! distances to a stretched, shifted copy.
use crate::gpu::Gpu;
use crate::meshes::{self, Shape};
use crate::race;
use crater::gpu_asset::GpuMeshDevice;
use crater::sampling::{PreparedSurfaceSampler, SurfaceSamplerPreparationOptions};
use crater::sampling::{SurfaceSamplingOptions, SurfaceSamplingPattern};
use pecania::workgroup::SurfaceDistanceReport;
use pecania::workgroup::gpu::{IndexList, Preparation, Runtime};
use pollster::block_on;

/// Runs the same number of searches in both libraries. Pecania draws as many random points as there
/// are triangles, weighting triangles by area. Crater measures from each triangle's center.
pub fn time(name: &str, rounds: usize) {
    let gpu = Gpu::new();
    let source = meshes::load(name);
    let stretch = |&[x, y, z]: &[f32; 3]| [x * 1.05 + 0.1, y * 1.05, z * 1.15];
    let copy = Shape {
        positions: source.positions.iter().map(stretch).collect(),
        faces: source.faces.clone(),
    };
    let (faces, vertices) = (source.faces.len() as u32, source.positions.len() as u32);

    // Both libraries reuse the target's search tree across timed runs.
    let (batch, positions) = gpu.build(std::slice::from_ref(&copy));
    let surface = batch
        .prepare_surface(&positions, Preparation::new(faces).with_index())
        .unwrap();
    let list = IndexList {
        triangles: &gpu.buffer(&source.faces),
        faces,
        vertices,
    };
    let points = gpu.buffer(&source.padded().collect::<Vec<_>>());
    let sampler = Runtime::new(&gpu.device)
        .surface_sampler(list, &points)
        .unwrap();
    let samples = sampler.draw(faces, 0).unwrap();
    let distance = surface.distance_from(&samples, 0).unwrap();
    let mut encoder = gpu.encoder();
    surface.encode(&mut encoder);
    sampler.encode(&mut encoder);
    samples.encode(&mut encoder);
    distance.encode(&mut encoder);
    let bytes = SurfaceDistanceReport::BYTES as u64;
    let words = gpu.read(encoder, &[(distance.reports(), bytes)]);
    let report = SurfaceDistanceReport::from_bytes(bytemuck::cast_slice(&words)).unwrap();

    let device = block_on(GpuMeshDevice::request()).unwrap();
    let (mesh, other) = (source.crater(), copy.crater());
    let policy = SurfaceSamplerPreparationOptions::default();
    let prepared = PreparedSurfaceSampler::new(&mesh, policy).unwrap();
    let mut crater_sampler = device.prepare_surface_sampler(prepared).unwrap();
    let options = SurfaceSamplingOptions {
        count: faces as usize,
        pattern: SurfaceSamplingPattern::Stratified,
        ..Default::default()
    };
    let query = device.prepare_mesh_query(&other).unwrap();
    let mut fidelity = query.prepare_sampled_fidelity(&mesh, 1).unwrap();
    let result = block_on(fidelity.evaluate_resident().unwrap().download()).unwrap();

    // On meshes with uneven triangle sizes, the different sampling methods can shift the mean
    // distance by several percent.
    println!("Pecania: {report:?}");
    println!(
        "Crater: mean {}, rms {}, largest {}",
        result.sampled_chamfer_mean_distance,
        result.sampled_chamfer_root_mean_square_distance,
        result.sampled_hausdorff_lower_bound
    );
    let SurfaceDistanceReport::Measured { mean, .. } = report else {
        panic!("Pecania could not measure this mesh");
    };
    let expected = result.sampled_chamfer_mean_distance;
    assert!((f64::from(mean) / expected - 1.0).abs() < 0.1);

    race(
        &format!("Measure areas, {faces} triangles"),
        3,
        rounds,
        vec![
            (
                "Pecania GPU",
                Box::new(|_| {
                    let mut encoder = gpu.encoder();
                    sampler.encode(&mut encoder);
                    gpu.wait(encoder);
                }),
            ),
            (
                "Crater CPU",
                Box::new(|_| {
                    PreparedSurfaceSampler::new(&mesh, policy).unwrap();
                }),
            ),
        ],
    );
    race(
        &format!("Pick {faces} points"),
        3,
        rounds,
        vec![
            (
                "Pecania GPU",
                Box::new(|_| {
                    let mut encoder = gpu.encoder();
                    samples.encode(&mut encoder);
                    gpu.wait(encoder);
                }),
            ),
            (
                "Crater GPU",
                Box::new(|_| {
                    let mut output = crater_sampler.sample_resident(options).unwrap();
                    block_on(output.wait_retain()).unwrap();
                }),
            ),
        ],
    );
    race(
        &format!("Distance from {faces} points to {faces} triangles"),
        3,
        rounds,
        vec![
            (
                "Pecania GPU",
                Box::new(|_| {
                    let mut encoder = gpu.encoder();
                    distance.encode(&mut encoder);
                    gpu.wait(encoder);
                }),
            ),
            (
                "Crater GPU",
                Box::new(|_| {
                    let mut output = fidelity.evaluate_resident().unwrap();
                    block_on(output.wait_retain()).unwrap();
                }),
            ),
        ],
    );
}
