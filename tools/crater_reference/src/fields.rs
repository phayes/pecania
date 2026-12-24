//! Compare how long Pecania and Crater take to compute normals, smooth a mesh and estimate
//! curvature.
use crate::gpu::Gpu;
use crate::meshes;
use crate::race;
use crater::curvature::{CurvatureAreaWeighting, CurvatureOptions, analyze_curvature};
use crater::gpu_asset::GpuMeshDevice;
use crater::*;
use pecania::workgroup::gpu::{FanSmoothing, IndexList, Runtime};
use pecania::workgroup::{VertexFieldReport, VertexFieldStatus};
use pollster::block_on;

/// Each Taubin pair moves vertices toward their neighbors and then away to limit shrinkage.
const PAIRS: u16 = 10;

/// Times each operation with its inputs prepared. The separate setup comparison builds Pecania's
/// shared neighbor lists on the GPU and Crater's smoothing data on the CPU.
pub fn time(name: &str, rounds: usize) {
    let gpu = Gpu::new();
    let shape = meshes::load(name);
    let mesh = shape.crater();
    let (faces, vertices) = (shape.faces.len() as u32, shape.positions.len() as u32);
    let points = gpu.buffer(&shape.padded().collect::<Vec<_>>());
    let list = IndexList {
        triangles: &gpu.buffer(&shape.faces),
        faces,
        vertices,
    };
    let fans = Runtime::new(&gpu.device).vertex_fans(list).unwrap();
    let normals = fans.normals(&points).unwrap();
    let smooth = fans.smooth(&points, FanSmoothing::taubin(PAIRS)).unwrap();
    let curvature = fans.curvature(&points).unwrap();

    let device = block_on(GpuMeshDevice::request()).unwrap();
    let mut asset = device.prepare_mesh(&mesh).unwrap();
    let stencil = PreparedMeshSmoothing::new(&mesh);
    let mut smoother = device.prepare_mesh_smoothing(&stencil).unwrap();
    let options = MeshSmoothingOptions {
        iterations: PAIRS.into(),
        method: SmoothingMethod::Taubin {
            forward_relaxation: 0.5,
            reverse_relaxation: -0.53,
        },
        ..Default::default()
    };
    let areas = CurvatureOptions {
        area_weighting: CurvatureAreaWeighting::Barycentric,
        ..Default::default()
    };
    let mut analyzer = device.prepare_curvature(&mesh, areas).unwrap();

    // Before timing, compare each coordinate of the GPU normals and smoothed positions with
    // Crater's CPU results. Allow small rounding differences between implementations.
    let mut encoder = gpu.encoder();
    fans.encode(&mut encoder);
    let expected = [
        asset.cpu_vertex_normals().unwrap(),
        stencil.smooth_positions(options).unwrap(),
    ];
    for (field, expected) in [&normals, &smooth].into_iter().zip(expected) {
        field.encode(&mut encoder);
        let parts = [
            (field.reports(), VertexFieldReport::BYTES as u64),
            (field.values(), 16 * u64::from(vertices)),
        ];
        let words = gpu.read(std::mem::replace(&mut encoder, gpu.encoder()), &parts);
        let report = VertexFieldReport::from_bytes(bytemuck::cast_slice(&words[..4])).unwrap();
        assert_eq!(report.status, VertexFieldStatus::Ready);
        let rows: &[[f32; 4]] = bytemuck::cast_slice(&words[4..]);
        let gaps = rows.iter().zip(&expected);
        let gaps = gaps.flat_map(|(a, b)| (0..3).map(|k| (a[k] - b[k]).abs()));
        let worst = gaps.fold(0f32, f32::max);
        println!("largest difference from Crater: {worst:e}");
        assert!(worst < 1e-3);
    }

    let run = |field: &pecania::workgroup::gpu::VertexFieldPass| {
        let mut encoder = gpu.encoder();
        field.encode(&mut encoder);
        gpu.wait(encoder);
    };
    race(
        &format!("Vertex normals, {faces} triangles"),
        3,
        rounds,
        vec![
            ("Pecania GPU", Box::new(|_| run(&normals))),
            (
                "Crater GPU",
                Box::new(|_| {
                    block_on(asset.compute_vertex_normals_resident().unwrap().wait()).unwrap();
                }),
            ),
        ],
    );
    race(
        &format!("{PAIRS} pairs of smoothing, {faces} triangles"),
        3,
        rounds,
        vec![
            ("Pecania GPU", Box::new(|_| run(&smooth))),
            (
                "Crater GPU",
                Box::new(|_| {
                    block_on(smoother.smooth_resident(options).unwrap().wait()).unwrap();
                }),
            ),
            (
                "Crater CPU",
                Box::new(|_| {
                    stencil.smooth_positions(options).unwrap();
                }),
            ),
        ],
    );
    race(
        &format!("Curvature, {faces} triangles"),
        3,
        rounds,
        vec![
            ("Pecania GPU", Box::new(|_| run(&curvature))),
            (
                "Crater GPU",
                Box::new(|_| {
                    block_on(analyzer.analyze_resident().unwrap().wait()).unwrap();
                }),
            ),
            (
                "Crater CPU",
                Box::new(|_| {
                    analyze_curvature(&mesh, areas).unwrap();
                }),
            ),
        ],
    );
    race(
        &format!("Neighbor lists, {faces} triangles"),
        1,
        rounds,
        vec![
            (
                "Pecania GPU",
                Box::new(|_| {
                    let mut encoder = gpu.encoder();
                    fans.encode(&mut encoder);
                    gpu.wait(encoder);
                }),
            ),
            (
                "Crater CPU, for smoothing only",
                Box::new(|_| {
                    PreparedMeshSmoothing::new(&mesh);
                }),
            ),
        ],
    );
}
