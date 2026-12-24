//! Measure the cost of building a search tree, finding nearest points and casting rays.
use crate::gpu::Gpu;
use crate::meshes::{self, Queries, Random, Shape};
use crate::race;
use crater::gpu_asset::GpuMeshDevice;
use crater::{MeshQuery, Ray, Vec3};
use pecania::wgpu;
use pecania::workgroup::gpu::{Preparation, PreparedSurface};
use pecania::workgroup::{PointJob, QueryHit, QueryStatus, RayHit, RayJob};
use pollster::block_on;

/// Each point or ray result occupies 12 words (48 bytes).
const WORDS: usize = 12;

fn tree(gpu: &Gpu, shape: &Shape) -> PreparedSurface {
    let (batch, positions) = gpu.build(std::slice::from_ref(shape));
    let options = Preparation::new(shape.faces.len() as u32).with_index();
    batch.prepare_surface(&positions, options).unwrap()
}

/// Upload point and ray queries for the surface version identified by `epoch`.
fn jobs(gpu: &Gpu, queries: &Queries, epoch: u32) -> (wgpu::Buffer, wgpu::Buffer) {
    let point = |p: &[f32; 3]| PointJob::new(0, epoch, *p).words();
    let ray = |r: &([f32; 3], [f32; 3])| RayJob::new(0, epoch, r.0, r.1).words();
    (
        gpu.buffer(&queries.points.iter().map(point).collect::<Vec<_>>()),
        gpu.buffer(&queries.rays.iter().map(ray).collect::<Vec<_>>()),
    )
}

fn decode(words: &[u32]) -> (Vec<QueryHit>, Vec<RayHit>) {
    let (near, rays) = words.split_at(words.len() / 2);
    let near: Vec<_> = near
        .chunks(WORDS)
        .map(|row| QueryHit::from_bytes(bytemuck::cast_slice(row)).expect("incomplete search"))
        .collect();
    let rays: Vec<_> = rays
        .chunks(WORDS)
        .map(|row| RayHit::from_bytes(bytemuck::cast_slice(row)).expect("incomplete search"))
        .collect();
    if let Some(hit) = near.iter().find(|hit| hit.status != QueryStatus::Hit) {
        panic!("Pecania refused this mesh: {:?}", hit.status);
    }
    assert!(
        rays.iter()
            .all(|hit| matches!(hit.status, QueryStatus::Hit | QueryStatus::Empty))
    );
    (near, rays)
}

/// Count node visits and triangle tests for each input order. Check that
/// nearest distances and ray hits agree across orders.
pub fn count(name: &str) {
    const COUNT: usize = 1 << 13;
    // Limit shuffled inputs to reduce the risk of a GPU timeout.
    const SHUFFLE_LIMIT: usize = 5_000;
    let gpu = Gpu::new();
    let original = meshes::load(name);
    let queries = meshes::queries(&original, COUNT);
    let (points, rays) = jobs(&gpu, &queries, 1);
    let keys = meshes::position_keys(&original);
    let mut random = Random(5);
    let mut first: Option<Vec<[u32; 2]>> = None;

    println!(
        "{name}: {} triangles, mean per search (99th percentile)",
        original.faces.len()
    );
    for order in ["original", "by position", "shuffled"] {
        if order == "shuffled" && original.faces.len() > SHUFFLE_LIMIT {
            println!("{order:<12} skipped above {SHUFFLE_LIMIT} triangles");
            continue;
        }
        let mut places: Vec<_> = (0..original.faces.len()).collect();
        match order {
            "by position" => places.sort_by_key(|&face| (keys[face], face)),
            "shuffled" => places.sort_by_cached_key(|_| random.next().to_bits()),
            _ => {}
        }
        let faces = places.iter().map(|&face| original.faces[face]).collect();
        let surface = tree(
            &gpu,
            &Shape {
                faces,
                ..original.clone()
            },
        );

        let mut encoder = gpu.encoder();
        surface.encode(&mut encoder);
        let near = surface.nearest(&points, COUNT as u32).unwrap();
        let cast = surface.raycast(&rays, COUNT as u32).unwrap();
        near.encode(&mut encoder);
        cast.encode(&mut encoder);
        let bytes = (4 * WORDS * COUNT) as u64;
        let words = gpu.read(encoder, &[(near.reports(), bytes), (cast.reports(), bytes)]);
        let (near, cast) = decode(&words);

        let show = |mut work: Vec<u32>| {
            work.sort_unstable();
            let mean = work.iter().map(|&n| f64::from(n)).sum::<f64>() / COUNT as f64;
            format!("{mean:>8.1} ({:>6})", work[COUNT * 99 / 100])
        };
        println!(
            "{order:<12} nearest: nodes {} triangles {} | rays: nodes {} triangles {}",
            show(near.iter().map(|hit| hit.visits).collect()),
            show(near.iter().map(|hit| hit.tested).collect()),
            show(cast.iter().map(|hit| hit.visits).collect()),
            show(cast.iter().map(|hit| hit.tested).collect()),
        );
        let distance = |hit: &RayHit| {
            if hit.status == QueryStatus::Hit {
                hit.t
            } else {
                -1.0
            }
        };
        let answers: Vec<_> = near
            .iter()
            .zip(&cast)
            .map(|(n, r)| [n.distance_squared.to_bits(), distance(r).to_bits()])
            .collect();
        match &first {
            Some(first) => assert!(*first == answers, "triangle order changed an answer"),
            None => first = Some(answers),
        }
    }
}

/// Compare Pecania's GPU results with Crater's CPU results, then time both libraries.
pub fn time(name: &str, rounds: usize) {
    const COUNT: usize = 1 << 18;
    let gpu = Gpu::new();
    let shape = meshes::load(name);
    let queries = meshes::queries(&shape, COUNT);
    let surface = tree(&gpu, &shape);
    let mut encoder = gpu.encoder();
    surface.encode(&mut encoder);
    gpu.wait(encoder);
    let (point_jobs, ray_jobs) = jobs(&gpu, &queries, 1);
    let near = surface.nearest(&point_jobs, COUNT as u32).unwrap();
    let cast = surface.raycast(&ray_jobs, COUNT as u32).unwrap();

    let mesh = shape.crater();
    let cpu = MeshQuery::new(&mesh);
    let points: Vec<_> = queries.points.iter().map(|&p| Vec3::from(p)).collect();
    let rays: Vec<_> = queries
        .rays
        .iter()
        .map(|&(from, along)| (Ray::new(from.into(), along.into()).unwrap(), f32::MAX))
        .collect();
    let device = block_on(GpuMeshDevice::request()).unwrap();
    let crater = device.prepare_mesh_query(&mesh).unwrap();
    let mut crater_near = crater.prepare_closest_points(&points).unwrap();
    let mut crater_cast = crater.prepare_first_hit_rays(&rays).unwrap();

    // Scale the distance tolerance by the largest absolute coordinate. Allow up to
    // one disagreement per 1,000 rays because hits near edges can round either way.
    let reach = shape.positions.as_flattened().iter();
    let tolerance = 1e-4 * reach.fold(0.0, |most: f32, x| most.max(x.abs()));
    let bytes = (4 * WORDS * COUNT) as u64;
    let mut encoder = gpu.encoder();
    near.encode(&mut encoder);
    cast.encode(&mut encoder);
    let words = gpu.read(encoder, &[(near.reports(), bytes), (cast.reports(), bytes)]);
    let (hits, ray_hits) = decode(&words);
    let gap = hits
        .iter()
        .zip(cpu.closest_projections(&points))
        .map(|(ours, theirs)| (ours.distance_squared.sqrt() - theirs.distance()).abs())
        .fold(0.0, f32::max);
    let differ = ray_hits
        .iter()
        .zip(&queries.rays)
        .zip(cpu.raycast_projections(&rays))
        .filter(|((ours, (_, along)), theirs)| {
            // Multiply by the direction length to compare distances in the same units.
            let distance = ours.t * Vec3::from(*along).length();
            match theirs {
                Some(hit) if ours.status == QueryStatus::Hit => {
                    (distance - hit.distance).abs() > tolerance
                }
                _ => (ours.status == QueryStatus::Hit) != theirs.is_some(),
            }
        })
        .count();
    println!("largest distance gap {gap:.1e}; {differ} of {COUNT} rays disagree");
    assert!(gap <= tolerance, "nearest points disagree");
    assert!(differ <= COUNT / 1000, "first hits disagree");

    let faces = shape.faces.len();
    race(
        &format!("Nearest point, {COUNT} points, {faces} triangles"),
        3,
        rounds,
        vec![
            (
                "Pecania GPU",
                Box::new(|_| {
                    let mut encoder = gpu.encoder();
                    near.encode(&mut encoder);
                    gpu.wait(encoder);
                }),
            ),
            (
                "Crater GPU",
                Box::new(|_| {
                    block_on(crater_near.project_resident().unwrap().wait_retain()).unwrap();
                }),
            ),
            (
                "Crater CPU",
                Box::new(|_| {
                    cpu.closest_projections(&points);
                }),
            ),
        ],
    );
    race(
        &format!("First hit, {COUNT} rays, {faces} triangles"),
        3,
        rounds,
        vec![
            (
                "Pecania GPU",
                Box::new(|_| {
                    let mut encoder = gpu.encoder();
                    cast.encode(&mut encoder);
                    gpu.wait(encoder);
                }),
            ),
            (
                "Crater GPU",
                Box::new(|_| {
                    block_on(crater_cast.raycast_first_resident().unwrap().wait_retain()).unwrap();
                }),
            ),
            (
                "Crater CPU",
                Box::new(|_| {
                    cpu.raycast_projections(&rays);
                }),
            ),
        ],
    );
}

/// Time a tree build on its own and a build followed by 1,000 rays.
pub fn prepare(name: &str, rounds: usize) {
    const RAYS: usize = 1000;
    const WARMUPS: usize = 3;
    let gpu = Gpu::new();
    let shape = meshes::load(name);
    let surface = tree(&gpu, &shape);
    let queries = meshes::queries(&shape, RAYS);
    // Each round builds twice. Prepare rays for both possible versions of the surface.
    let casts: Vec<_> = (1..=2 * (WARMUPS + rounds) as u32)
        .map(|epoch| {
            surface
                .raycast(&jobs(&gpu, &queries, epoch).1, RAYS as u32)
                .unwrap()
        })
        .collect();
    let builds = std::cell::Cell::new(0);
    let timed = std::cell::RefCell::new(vec![]);
    let build = |encoder: &mut wgpu::CommandEncoder| {
        surface.encode(encoder);
        builds.set(builds.get() + 1);
    };
    let faces = shape.faces.len();
    race(
        &format!("Prepare {faces} triangles"),
        WARMUPS,
        rounds,
        vec![
            (
                "Pecania GPU",
                Box::new(|_| {
                    let mut encoder = gpu.encoder();
                    build(&mut encoder);
                    gpu.wait(encoder);
                }),
            ),
            (
                "Pecania GPU, then 1,000 rays",
                Box::new(|_| {
                    let mut encoder = gpu.encoder();
                    build(&mut encoder);
                    let cast = &casts[builds.get() - 1];
                    cast.encode(&mut encoder);
                    timed.borrow_mut().push(cast);
                    gpu.wait(encoder);
                }),
            ),
        ],
    );

    // A mismatched mesh version skips the search. Require a hit in every batch we ran.
    let bytes = (4 * WORDS * RAYS) as u64;
    for cast in timed.take() {
        let words = gpu.read(gpu.encoder(), &[(cast.reports(), bytes)]);
        let hits = words
            .chunks(WORDS)
            .filter(|row| {
                let hit = RayHit::from_bytes(bytemuck::cast_slice(row)).unwrap();
                hit.status == QueryStatus::Hit
            })
            .count();
        assert!(hits > 0, "a timed search found nothing");
    }
}
