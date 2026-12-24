//! Benchmark independent cuts in a bunny mesh using a teapot at different positions.
use crate::gpu::Gpu;
use crate::meshes::{self, Random, Shape};
use crate::race;
use crater::*;
use pecania::wgpu;
use pecania::workgroup::gpu::{BooleanOptions, BooleanSource, IndexedMesh};
use pecania::workgroup::gpu::{Preparation, PreparedSolid};
use pecania::workgroup::{BooleanOp, BooleanReport, BooleanStatus, PairJob, SplitLayout};
use pecania::workgroup::{SolidReport, SolidStatus};
use pollster::block_on;
use rayon::prelude::*;

const CANDIDATES: u32 = 1024;
const ROWS: u32 = 2150;
const FACES: u32 = 4096;
/// Center the bunny at (12, 12, 12) to match Pecania's benchmark.
const CENTER: f64 = 12.0;

/// A mesh centered at the origin with a bounding box one unit across its longest axis.
struct Model {
    positions: Vec<[f64; 3]>,
    faces: Vec<[u32; 3]>,
    size: [f64; 3],
}

impl Model {
    fn load(corpus: &str, name: &str) -> Self {
        let (mut positions, faces) = meshes::read_off(&format!("{corpus}/{name}.off"));
        let range = |k: usize| {
            let axis = positions.iter().map(|p| p[k]);
            (
                axis.clone().fold(f64::MAX, f64::min),
                axis.fold(f64::MIN, f64::max),
            )
        };
        let ranges = [range(0), range(1), range(2)];
        let longest = ranges
            .iter()
            .map(|(low, high)| high - low)
            .fold(0.0, f64::max);
        for p in &mut positions {
            for k in 0..3 {
                p[k] = (p[k] - (ranges[k].0 + ranges[k].1) * 0.5) / longest;
            }
        }
        Self {
            positions,
            faces,
            size: ranges.map(|(low, high)| (high - low) / longest),
        }
    }

    /// Scale the longest dimension to three units. Round positions and offsets to the same grid.
    fn place(&self, offset: [f64; 3]) -> Shape {
        const GRID: f64 = 1_048_576.0;
        let round = |x: f64| (x * GRID).round_ties_even() / GRID;
        let place = |p: &[f64; 3]| {
            std::array::from_fn(|k| (CENTER + round(offset[k]) + round(3.0 * p[k])) as f32)
        };
        Shape {
            positions: self.positions.iter().map(place).collect(),
            faces: self.faces.clone(),
        }
    }
}

/// Return the bunny followed by `count` slightly different placements of the teapot.
fn placements(corpus: &str, count: usize) -> Vec<Shape> {
    let (bunny, teapot) = (Model::load(corpus, "bunny"), Model::load(corpus, "teapot"));
    let mut random = Random(7);
    let mut shapes = vec![bunny.place([0.0; 3])];
    for i in 0..count {
        let shift = if i == 0 { 0.0 } else { 0.02 };
        shapes.push(teapot.place(std::array::from_fn(|k| {
            let start = [0.47, 0.043, -0.029][k] * 1.5 * (bunny.size[k] + teapot.size[k]);
            start + shift * f64::from(random.next())
        })));
    }
    shapes
}

fn solids(gpu: &Gpu, shapes: &[Shape]) -> PreparedSolid {
    let (batch, positions) = gpu.build(shapes);
    let prepared = batch
        .prepare_geometry(&positions, Preparation::new(1500))
        .unwrap();
    let solid = prepared.validate_solid().unwrap();
    let mut encoder = gpu.encoder();
    solid.encode_capture(&mut encoder);
    solid.encode_validation(&mut encoder);
    let words = gpu.read(encoder, &[(solid.reports(), solid.reports().size())]);
    for report in bytemuck::cast_slice::<_, u8>(&words).chunks(SolidReport::BYTES) {
        assert_eq!(
            SolidReport::from_bytes(report).unwrap().status,
            SolidStatus::Solid
        );
    }
    solid
}

/// Record one subtraction from the original bunny for each selected teapot.
fn subtract(
    gpu: &Gpu,
    solid: &PreparedSolid,
    teapots: std::ops::Range<usize>,
) -> (wgpu::CommandEncoder, IndexedMesh<BooleanSource>) {
    let count = teapots.len() as u32;
    let jobs: Vec<_> = teapots
        .map(|i| PairJob::new(0, i as u32 + 1, 1, 1).words())
        .collect();
    let mut encoder = gpu.encoder();
    let result = solid
        .intersections(&gpu.buffer(&jobs), count, CANDIDATES)
        .unwrap()
        .encode_geometry(
            &mut encoder,
            ROWS,
            BooleanOptions::fast(),
            BooleanOp::Difference,
            FACES,
        )
        .unwrap();
    (encoder, result)
}

fn report(words: &[u32]) -> Option<BooleanReport> {
    BooleanReport::from_bytes_with_layout(bytemuck::cast_slice(words), SplitLayout::Wide)
        .filter(|report| report.status == BooleanStatus::Indexed)
}

/// Return the bunny and `count` teapots for which Pecania produced an indexed mesh.
fn usable(gpu: &Gpu, corpus: &str, count: usize) -> Vec<Shape> {
    let mut shapes = placements(corpus, count + count / 8 + 4);
    let solid = solids(gpu, &shapes);
    let fits: Vec<_> = (0..shapes.len() - 1)
        .map(|i| {
            let (encoder, result) = subtract(gpu, &solid, i..i + 1);
            report(&gpu.read(encoder, &[(result.reports(), 64)])).is_some()
        })
        .collect();
    let skipped = fits.iter().filter(|fits| !**fits).count();
    println!(
        "skipped {skipped} of {} placements that Pecania could not cut",
        fits.len()
    );
    let mut fits = std::iter::once(true).chain(fits);
    shapes.retain(|_| fits.next().unwrap());
    assert!(shapes.len() > count);
    shapes.truncate(count + 1);
    shapes
}

fn volume(position: impl Fn(u32) -> [f64; 3], faces: impl Iterator<Item = [u32; 3]>) -> f64 {
    let sixfold = |face: [u32; 3]| {
        let [a, b, c] = face.map(|v| position(v).map(|x| x - CENTER));
        a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
    };
    faces.map(sixfold).sum::<f64>() / 6.0
}

pub fn single(corpus: &str, rounds: usize) {
    const WARMUPS: usize = 4;
    let count = WARMUPS + rounds;
    let gpu = Gpu::new();
    let shapes = usable(&gpu, corpus, count);
    let solid = solids(&gpu, &shapes);
    let meshes: Vec<_> = shapes.iter().map(Shape::crater).collect();
    let request = BooleanRequest::default();

    // Check the volume left by each cut against Crater's CPU result before timing.
    let cpu = Engine::default();
    let mut worst = 0.0f64;
    for i in 0..count {
        let (encoder, result) = subtract(&gpu, &solid, i..i + 1);
        let words = gpu.read(
            encoder,
            &[
                (result.reports(), 64),
                (result.positions(), 48 * u64::from(FACES)),
                (result.triangles(), 12 * u64::from(FACES)),
            ],
        );
        let faces = report(&words[..16]).unwrap().faces as usize;
        let (points, corners) = words[16..].split_at(12 * FACES as usize);
        let point =
            |v: u32| std::array::from_fn(|k| f64::from(f32::from_bits(points[4 * v as usize + k])));
        let ours = volume(
            point,
            corners[..3 * faces].chunks(3).map(|t| [t[0], t[1], t[2]]),
        );

        let theirs = cpu
            .boolean(&meshes[0], &meshes[i + 1], request)
            .unwrap()
            .mesh;
        assert!(theirs.topology_report().is_closed_oriented());
        let point = |v: u32| theirs.vertices()[v as usize].map(f64::from);
        let theirs = volume(point, theirs.triangles().iter().copied());
        worst = worst.max((ours / theirs - 1.0).abs());
    }
    println!("largest relative difference in volume: {worst:.1e}");
    assert!(worst < 1e-6);

    // Start with empty result caches and use a different pair in each round.
    let cpu = Engine::default();
    let crater = block_on(GpuEngine::new()).unwrap();
    let force = BooleanRequest {
        backend: Backend::Gpu,
        ..request
    };
    for teapot in &meshes[1..] {
        cpu.prepare_meshes(&meshes[0], teapot);
    }
    race(
        "One Boolean, 900 and 1,250 triangles",
        WARMUPS,
        rounds,
        vec![
            (
                "Pecania GPU",
                Box::new(|i| {
                    let (encoder, result) = subtract(&gpu, &solid, i..i + 1);
                    assert!(report(&gpu.read(encoder, &[(result.reports(), 64)])).is_some());
                }),
            ),
            (
                "Crater GPU",
                Box::new(|i| {
                    block_on(crater.prepare_surface_preview(&meshes[0], &meshes[i + 1], force))
                        .unwrap();
                }),
            ),
            (
                "Crater CPU",
                Box::new(|i| {
                    cpu.boolean(&meshes[0], &meshes[i + 1], request).unwrap();
                }),
            ),
        ],
    );
}

/// Times `count` independent cuts per round in Pecania and Crater.
/// Each cut starts with the original bunny and subtracts a teapot
/// placed at a different position.
pub fn batch(corpus: &str, count: usize, rounds: usize) {
    let gpu = Gpu::new();
    let shapes = usable(&gpu, corpus, count);
    let solid = solids(&gpu, &shapes);
    let jobs: Vec<_> = (1..=count as u32)
        .map(|teapot| PairJob::new(0, teapot, 1, 1).words())
        .collect();
    let mut workspace = solid
        .intersections(&gpu.buffer(&jobs), count as u32, CANDIDATES)
        .unwrap()
        .into_workspace();

    let meshes: Vec<_> = shapes.iter().map(Shape::crater).collect();
    let cpu = Engine::default();
    let request = BooleanRequest::default();
    for teapot in &meshes[1..] {
        cpu.prepare_meshes(&meshes[0], teapot);
    }
    race(
        &format!("{count} Booleans"),
        2,
        rounds,
        vec![
            (
                "Pecania GPU",
                Box::new(|_| {
                    let mut encoder = gpu.encoder();
                    let result = workspace
                        .encode_geometry(
                            &mut encoder,
                            ROWS,
                            BooleanOptions::fast(),
                            BooleanOp::Difference,
                            FACES,
                        )
                        .unwrap();
                    let words = gpu.read(encoder, &[(result.reports(), 64 * count as u64)]);
                    assert!(words.chunks(16).all(|row| report(row).is_some()));
                }),
            ),
            (
                "Crater CPU, one core",
                Box::new(|_| {
                    for teapot in &meshes[1..] {
                        cpu.boolean(&meshes[0], teapot, request).unwrap();
                    }
                }),
            ),
            (
                "Crater CPU, all cores",
                Box::new(|_| {
                    meshes[1..].par_iter().for_each(|teapot| {
                        cpu.boolean(&meshes[0], teapot, request).unwrap();
                    });
                }),
            ),
        ],
    );
}
