//! Compare Pecania and Crater on shared edges, connected pieces and triangle cleanup.
use crate::gpu::Gpu;
use crate::meshes::{self, Random, Shape};
use crate::race;
use crater::gpu_asset::GpuMeshDevice;
use crater::*;
use pecania::workgroup::gpu::{IndexList, Runtime};
use pecania::workgroup::{
    CleanReport, EdgeReport, IndexListStatus, OrientReport, PieceReport, RepeatedFaces, WeldBy,
};
use pollster::block_on;

/// Time edge lookup and component labeling before and after shuffling the triangle rows.
pub fn links(name: &str, rounds: usize) {
    let gpu = Gpu::new();
    let device = block_on(GpuMeshDevice::request()).unwrap();
    let mut shape = meshes::load(name);
    for order in ["original order", "shuffled"] {
        if order == "shuffled" {
            let mut random = Random(5);
            shape.faces.sort_by_cached_key(|_| random.next().to_bits());
        }
        let faces = shape.faces.len() as u32;
        let list = IndexList {
            triangles: &gpu.buffer(&shape.faces),
            faces,
            vertices: shape.positions.len() as u32,
        };
        let ring = Runtime::new(&gpu.device).edge_ring(list).unwrap();
        let pieces = ring.components().unwrap();
        let mut encoder = gpu.encoder();
        ring.encode(&mut encoder);
        pieces.encode(&mut encoder);
        let parts = [
            (ring.reports(), EdgeReport::BYTES as u64),
            (pieces.reports(), PieceReport::BYTES as u64),
            (pieces.labels(), 4 * u64::from(faces)),
        ];
        let words = gpu.read(encoder, &parts);
        let edges = EdgeReport::from_bytes(bytemuck::cast_slice(&words[..8])).unwrap();
        let found = PieceReport::from_bytes(bytemuck::cast_slice(&words[8..12])).unwrap();
        assert_eq!(found.status, IndexListStatus::Ready);

        // Check the piece count and each face label against Crater on the CPU.
        let mesh = shape.crater();
        let theirs = MeshComponents::analyze(&mesh, ComponentConnectivity::Edge);
        assert_eq!(found.pieces as usize, theirs.component_count());
        assert!(words[12..] == *theirs.triangle_components());
        let mut adjacency =
            block_on(device.prepare_adjacency(list.vertices, &shape.faces, edges.edges)).unwrap();
        let mut group =
            crater::gpu_adjacency::GpuPreparedAdjacency::compute_resident_group([&mut adjacency])
                .unwrap();
        block_on(group.wait_retain()).unwrap();
        assert_eq!(group.counts(0).unwrap().0, edges.edges);
        drop(group);
        println!(
            "{faces} triangles, {} edges, {} pieces",
            edges.edges, found.pieces
        );

        let asset = device.prepare_mesh(&mesh).unwrap();
        let mut components = device
            .prepare_components(&asset, ComponentConnectivity::Edge)
            .unwrap();
        race(
            &format!("Shared edges, {faces} triangles, {order}"),
            3,
            rounds,
            vec![
                (
                    "Pecania GPU",
                    Box::new(|_| {
                        let mut encoder = gpu.encoder();
                        ring.encode(&mut encoder);
                        gpu.wait(encoder);
                    }),
                ),
                (
                    "Crater GPU",
                    Box::new(|_| {
                        block_on(adjacency.compute_resident().unwrap().wait_retain()).unwrap();
                    }),
                ),
            ],
        );
        race(
            &format!("Loose pieces, {faces} triangles, {order}"),
            3,
            rounds,
            vec![
                (
                    "Pecania GPU, with shared edges",
                    Box::new(|_| {
                        let mut encoder = gpu.encoder();
                        ring.encode(&mut encoder);
                        pieces.encode(&mut encoder);
                        gpu.wait(encoder);
                    }),
                ),
                (
                    "Pecania GPU, labels only",
                    Box::new(|_| {
                        let mut encoder = gpu.encoder();
                        pieces.encode(&mut encoder);
                        gpu.wait(encoder);
                    }),
                ),
                (
                    "Crater GPU",
                    Box::new(|_| {
                        block_on(components.analyze_resident().unwrap().wait_retain()).unwrap();
                    }),
                ),
                (
                    "Crater CPU",
                    Box::new(|_| {
                        MeshComponents::analyze(&mesh, ComponentConnectivity::Edge);
                    }),
                ),
            ],
        );
    }
}

/// Benchmarks Pecania and Crater after randomly reversing about a third of the triangles.
/// Times the GPU pass with and without building the edge ring, then repeats with shuffled rows.
/// Checks for edge disagreements and allows the two results to differ only by reversing
/// whole pieces.
pub fn orient(name: &str, rounds: usize) {
    let gpu = Gpu::new();
    let mut shape = meshes::load(name);
    let mut random = Random(9);
    for face in &mut shape.faces {
        if random.next() < -1.0 / 3.0 {
            face.swap(1, 2);
        }
    }
    for order in ["original order", "shuffled"] {
        if order == "shuffled" {
            shape.faces.sort_by_cached_key(|_| random.next().to_bits());
        }
        let faces = shape.faces.len() as u32;
        let list = IndexList {
            triangles: &gpu.buffer(&shape.faces),
            faces,
            vertices: shape.positions.len() as u32,
        };
        let runtime = Runtime::new(&gpu.device);
        let ring = runtime.edge_ring(list).unwrap();
        let oriented = ring.orient_triangles().unwrap();
        let triangles = oriented.triangles();
        let after = runtime.edge_ring(IndexList { triangles, ..list }).unwrap();
        let mut encoder = gpu.encoder();
        ring.encode(&mut encoder);
        oriented.encode(&mut encoder);
        after.encode(&mut encoder);
        let parts = [
            (oriented.reports(), OrientReport::BYTES as u64),
            (after.reports(), EdgeReport::BYTES as u64),
            (oriented.flips(), 4 * u64::from(faces)),
        ];
        let words = gpu.read(encoder, &parts);
        let found = OrientReport::from_bytes(bytemuck::cast_slice(&words[..8])).unwrap();
        let edges = EdgeReport::from_bytes(bytemuck::cast_slice(&words[8..16])).unwrap();
        assert!(found.is_consistent() && edges.is_closed(), "{found:?}");

        // Crater keeps one triangle's direction per piece. Pecania follows the majority.
        // Their flip flags must either all match or all differ within each piece.
        let mesh = shape.crater();
        let options = OrientationOptions {
            ensure_positive_volume: false,
            ..Default::default()
        };
        let theirs = orient_mesh(&mesh, options).unwrap().report;
        assert_eq!(theirs.region_count, found.pieces as usize);
        let mut reversed = vec![None; theirs.region_count];
        for (face, &flip) in theirs.provenance.iter().zip(&words[16..]) {
            let differs = face.flipped != (flip == 1);
            let piece = &mut reversed[face.region as usize];
            assert_eq!(*piece.get_or_insert(differs), differs);
        }
        println!(
            "{faces} triangles, {} pieces, {} flipped",
            found.pieces, found.flipped
        );

        race(
            &format!("Consistent direction, {faces} triangles, {order}"),
            3,
            rounds,
            vec![
                (
                    "Pecania GPU, with shared edges",
                    Box::new(|_| {
                        let mut encoder = gpu.encoder();
                        ring.encode(&mut encoder);
                        oriented.encode(&mut encoder);
                        gpu.wait(encoder);
                    }),
                ),
                (
                    "Pecania GPU, direction only",
                    Box::new(|_| {
                        let mut encoder = gpu.encoder();
                        oriented.encode(&mut encoder);
                        gpu.wait(encoder);
                    }),
                ),
                (
                    "Crater CPU",
                    Box::new(|_| {
                        orient_mesh(&mesh, options).unwrap();
                    }),
                ),
            ],
        );
    }
}

/// Time welding coincident vertices and removing collapsed and duplicate triangles. Also time
/// Pecania's cleanup with the weld result already available.
pub fn clean(name: &str, rounds: usize) {
    let source = meshes::load(name);
    let count = source.faces.len();
    let mut positions: Vec<_> = (0..count).flat_map(|f| source.corners(f)).collect();
    // For every hundredth triangle, add a rotated copy and a triangle that collapses after
    // welding.
    for f in (0..count).step_by(100) {
        let [a, b, c] = source.corners(f);
        positions.extend([b, c, a, a, b, b]);
    }
    let faces: Vec<_> = (0..positions.len() as u32 / 3)
        .map(|f| [3 * f, 3 * f + 1, 3 * f + 2])
        .collect();
    let loose = Shape { positions, faces };
    let (rows, vertices) = (loose.faces.len() as u32, loose.positions.len() as u32);

    let gpu = Gpu::new();
    let runtime = Runtime::new(&gpu.device);
    let points = gpu.buffer(&loose.padded().collect::<Vec<_>>());
    let weld = runtime.weld(&points, vertices, WeldBy::Position).unwrap();
    let list = IndexList {
        triangles: &gpu.buffer(&loose.faces),
        faces: rows,
        vertices,
    };
    let clean = runtime
        .clean_triangles(list, Some(weld.remap()), RepeatedFaces::SameWinding)
        .unwrap();
    let mut encoder = gpu.encoder();
    weld.encode(&mut encoder);
    clean.encode(&mut encoder);
    let words = gpu.read(encoder, &[(clean.reports(), CleanReport::BYTES as u64)]);
    let report = CleanReport::from_bytes(bytemuck::cast_slice(&words)).unwrap();
    assert_eq!(report.status, IndexListStatus::Ready);

    let mesh = loose.crater();
    let options = MeshCleanupOptions {
        weld: VertexWeld::Exact,
        degenerate_faces: DegenerateFacePolicy::Remove { minimum_area: 0.0 },
        duplicate_faces: DuplicateFacePolicy::SameWinding,
        ..Default::default()
    };
    let theirs = cleanup_mesh_geometry(&mesh, options).unwrap();
    println!(
        "{rows} triangles became {} with Pecania and {} with Crater",
        report.kept,
        theirs.triangle_count()
    );
    assert_eq!(report.kept as usize, theirs.triangle_count());

    let device = block_on(GpuMeshDevice::request()).unwrap();
    let mut crater = device.prepare_mesh_cleanup(&mesh).unwrap();
    race(
        &format!("Weld and clean, {rows} triangles"),
        3,
        rounds,
        vec![
            (
                "Pecania GPU",
                Box::new(|_| {
                    let mut encoder = gpu.encoder();
                    weld.encode(&mut encoder);
                    clean.encode(&mut encoder);
                    gpu.wait(encoder);
                }),
            ),
            (
                "Pecania GPU, clean only",
                Box::new(|_| {
                    let mut encoder = gpu.encoder();
                    clean.encode(&mut encoder);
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
