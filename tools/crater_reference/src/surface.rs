//! Compare how the libraries merge duplicate vertices and reduce triangle counts.
use crate::gpu::Gpu;
use crate::meshes::{self, Random, Shape};
use crate::race;
use crater::gpu_asset::GpuMeshDevice;
use crater::*;
use pecania::workgroup::gpu::{Runtime, SimplificationInput, SimplificationPass};
use pecania::workgroup::{SimplificationJob, SimplificationReport, WeldBy, WeldReport};
use pollster::block_on;
use rayon::prelude::*;

/// Time merging vertices at identical positions after giving each triangle its own vertices.
pub fn weld(name: &str, rounds: usize) {
    let source = meshes::load(name);
    let loose = Shape {
        positions: (0..source.faces.len())
            .flat_map(|f| source.corners(f))
            .collect(),
        faces: (0..source.faces.len() as u32)
            .map(|f| [3 * f, 3 * f + 1, 3 * f + 2])
            .collect(),
    };
    let count = loose.positions.len() as u32;
    let gpu = Gpu::new();
    let rows = gpu.buffer(&loose.padded().collect::<Vec<_>>());
    let pass = Runtime::new(&gpu.device)
        .weld(&rows, count, WeldBy::Position)
        .unwrap();
    let mut encoder = gpu.encoder();
    pass.encode(&mut encoder);
    let words = gpu.read(encoder, &[(pass.reports(), 16)]);
    let report = WeldReport::from_bytes(bytemuck::cast_slice(&words)).unwrap();

    let mesh = loose.crater();
    let options = MeshCleanupOptions {
        weld: VertexWeld::Exact,
        ..Default::default()
    };
    let theirs = cleanup_mesh_geometry(&mesh, options).unwrap();
    println!(
        "{count} vertices became {} with Pecania and {} with Crater",
        report.vertices,
        theirs.vertex_count()
    );
    assert_eq!(report.vertices as usize, theirs.vertex_count());

    let device = block_on(GpuMeshDevice::request()).unwrap();
    let mut crater = device.prepare_mesh_cleanup(&mesh).unwrap();
    race(
        &format!("Exact weld, {count} vertices"),
        3,
        rounds,
        vec![
            (
                "Pecania GPU",
                Box::new(|_| {
                    let mut encoder = gpu.encoder();
                    pass.encode(&mut encoder);
                    gpu.wait(encoder);
                }),
            ),
            (
                "Crater GPU",
                Box::new(|_| {
                    block_on(crater.cleanup_resident(options).unwrap().wait_retain()).unwrap();
                }),
            ),
            (
                "Crater CPU",
                Box::new(|_| {
                    cleanup_mesh_geometry(&mesh, options).unwrap();
                }),
            ),
        ],
    );
}

/// Estimate the gap between two nonempty meshes by sampling each surface and
/// measuring the distance from each sample to the nearest point on the other mesh.
/// Return the average of the two mean distances and the largest distance found.
fn gap(a: &Mesh, b: &Mesh) -> (f64, f64) {
    const SAMPLES: usize = 1 << 18;
    let one_way = |from: &Mesh, to: &Mesh| {
        // Give larger triangles more samples so each unit of surface area counts equally.
        let corners: Vec<_> = (0..from.triangle_count() as u32)
            .map(|face| from.triangle_vertices(face))
            .collect();
        let mut area = 0.0;
        let areas: Vec<f64> = corners
            .iter()
            .map(|&[a, b, c]| {
                area += f64::from((b - a).cross(c - a).length());
                area
            })
            .collect();
        let mut random = Random(7);
        let points: Vec<_> = (0..SAMPLES)
            .map(|i| {
                let at = (i as f64 + 0.5) / SAMPLES as f64 * area;
                let [a, b, c] = corners[areas.partition_point(|&x| x < at).min(corners.len() - 1)];
                let (u, v) = (random.next().abs().sqrt(), random.next().abs());
                a * (1.0 - u) + b * (u * (1.0 - v)) + c * (u * v)
            })
            .collect();
        let gaps = MeshQuery::new(to).closest_projections(&points);
        let sum: f64 = gaps.iter().map(|hit| f64::from(hit.distance())).sum();
        let most = gaps
            .iter()
            .map(|hit| f64::from(hit.distance()))
            .fold(0.0, f64::max);
        (sum / gaps.len() as f64, most)
    };
    let (there, back) = (one_way(a, b), one_way(b, a));
    ((there.0 + back.0) / 2.0, there.1.max(back.1))
}

/// Compare surface errors for one mesh, then time a batch targeting a quarter of the faces.
pub fn simplify(name: &str, jobs: usize, rounds: usize) {
    let shape = meshes::load(name);
    let (faces, vertices) = (shape.faces.len() as u32, shape.positions.len() as u32);
    let goal = faces / 4;
    let gpu = Gpu::new();
    let copies: Vec<_> = (0..jobs)
        .flat_map(|_| shape.faces.iter().copied())
        .collect();
    let (source, indices) = (gpu.buffer(&copies), gpu.buffer(&copies));
    let positions = gpu.buffer(&shape.padded().collect::<Vec<_>>());
    let tags = gpu.buffer(&(0..vertices).map(|v| [v, 0]).collect::<Vec<_>>());
    let list: Vec<_> = (0..jobs as u32)
        .map(|job| SimplificationJob {
            first_index: 3 * faces * job,
            index_count: 3 * faces,
            vertices,
            goal,
            max_error: f32::INFINITY,
            permissive: false,
            avoid_contacts: true,
        })
        .collect();
    let input = SimplificationInput {
        positions: &positions,
        tags: &tags,
        indices: &indices,
        attributes: None,
        fitted_positions: None,
    };
    // Fit a separate copy so the original positions remain available for comparison.
    let moved = gpu.buffer(&shape.padded().collect::<Vec<_>>());
    let runtime = Runtime::new(&gpu.device);
    let fitted = SimplificationInput {
        fitted_positions: Some(&moved),
        ..input
    };
    // Fit only the first copy because all jobs would otherwise write to the same vertices.
    let passes = [(input, &list[..]), (fitted, &list[..1])]
        .map(|(input, list)| runtime.simplify(input, list, 16).unwrap());
    // Restore the original indices before each run because simplification overwrites them.
    let encode = |pass: &SimplificationPass| {
        let mut encoder = gpu.encoder();
        encoder.copy_buffer_to_buffer(&source, 0, &indices, 0, source.size());
        pass.encode(&mut encoder);
        encoder
    };

    // The readback includes the first job's entire index range. Keep only the triangles it reports.
    let [plain, fitted] = [(0, &positions), (1, &moved)].map(|(i, points)| {
        let parts = [
            (passes[i].reports(), 16),
            (points, points.size()),
            (&indices, 12 * u64::from(faces)),
        ];
        let words = gpu.read(encode(&passes[i]), &parts);
        let report = SimplificationReport::from_bytes(bytemuck::cast_slice(&words[..4])).unwrap();
        println!("{report:?}");
        let (points, faces) = words[4..].split_at(4 * vertices as usize);
        let points = points
            .chunks(4)
            .map(|p| [0, 1, 2].map(|k| f32::from_bits(p[k])))
            .collect();
        let faces = faces[..3 * report.triangles as usize]
            .chunks(3)
            .map(|t| [t[0], t[1], t[2]])
            .collect();
        Mesh::new(points, faces).unwrap()
    });
    let mesh = shape.crater();
    let greedy = MeshSimplifyOptions::triangle_count(goal as usize);
    let parallel = MeshSimplifyOptions {
        strategy: SimplifyStrategy::ParallelIndependentSet,
        ..greedy
    };
    let target = SimplifyTarget::TriangleCount(goal as usize);
    for (name, result) in [
        ("Pecania", plain),
        ("Pecania, fitted", fitted),
        ("Crater greedy", simplify_mesh(&mesh, greedy).unwrap().mesh),
        (
            "Crater parallel",
            simplify_mesh(&mesh, parallel).unwrap().mesh,
        ),
        (
            "Crater surface fit",
            mesh.simplified_surface(target).unwrap().mesh,
        ),
    ] {
        let (mean, most) = gap(&mesh, &result);
        let edges = result.topology_report();
        let count = result.triangle_count();
        println!(
            "{name:<20} {count:>7} faces, mean gap {mean:.2e}, largest {most:.2e}, \
             {} open edges, {} shared by three or more faces",
            edges.boundary_edges, edges.non_manifold_edges
        );
    }

    let each = |work: &(dyn Fn() + Sync)| {
        if jobs == 1 {
            work()
        } else {
            (0..jobs).into_par_iter().for_each(|_| work())
        }
    };
    let mut tasks: Vec<crate::Task> = vec![
        ("Pecania GPU", Box::new(|_| gpu.wait(encode(&passes[0])))),
        (
            "Crater CPU, greedy",
            Box::new(|_| {
                each(&|| {
                    simplify_mesh(&mesh, greedy).unwrap();
                })
            }),
        ),
        (
            "Crater CPU, parallel",
            Box::new(|_| {
                each(&|| {
                    simplify_mesh(&mesh, parallel).unwrap();
                })
            }),
        ),
        (
            "Crater CPU, surface fit",
            Box::new(|_| {
                each(&|| {
                    mesh.simplified_surface(target).unwrap();
                })
            }),
        ),
    ];
    if jobs == 1 {
        tasks.push((
            "Pecania GPU, fitted",
            Box::new(|_| gpu.wait(encode(&passes[1]))),
        ));
    }
    race(
        &format!("Simplify {jobs} x {faces} triangles to a quarter"),
        2,
        rounds,
        tasks,
    );
}
