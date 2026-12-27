//! Time a single meshlet build or all levels of detail with vertex normals. The example
//! generates its own meshes and measures build time without drawing frames.
//!
//! Pass part of a measurement name as one argument. For the large torus, use
//! `"torus1m levels"` to compare builds with `share_queue` off and on, or
//! `"torus1m levels shared"` to run only the build with it on.
//!
//! To compare with meshoptimizer, run `time` and `time-levels` in `tools/meshopt_reference`
//! on the same torus. Close other programs for more consistent timings.
#[allow(dead_code)]
#[path = "support/buffers.rs"]
mod buffers;
use pecania::wgpu::{self, util::DeviceExt};
use pecania::workgroup::{
    MeshletLodOptions, MeshletOptions, MeshletReport, MeshletStatus,
    gpu::{MeshletInput, MeshletLodInput, Runtime, VertexAttributes},
};
use std::time::{Duration, Instant};

const WARMUPS: usize = 3;
const RUNS: usize = 15;

struct Mesh {
    name: &'static str,
    points: Vec<[f32; 4]>,
    triangles: Vec<[u32; 3]>,
}

// Match the torus in `tools/meshopt_reference/meshes.h`.
fn torus(name: &'static str, around: u32, across: u32) -> Mesh {
    let (mut points, mut triangles) = (Vec::new(), Vec::new());
    for i in 0..around {
        for j in 0..across {
            let a = std::f32::consts::TAU * i as f32 / around as f32;
            let b = std::f32::consts::TAU * j as f32 / across as f32;
            let wave = (9. * a).sin() * (5. * b).cos() + 0.3 * (41. * a + 23. * b).sin();
            let r = 0.4 + 0.03 * wave;
            let ring = 1. + r * b.cos();
            points.push([ring * a.cos(), ring * a.sin(), r * b.sin(), 1.]);
            let (p, q) = ((i + 1) % around, (j + 1) % across);
            let at = |i, j| i * across + j;
            triangles.push([at(i, j), at(p, j), at(p, q)]);
            triangles.push([at(i, j), at(p, q), at(i, q)]);
        }
    }
    Mesh {
        name,
        points,
        triangles,
    }
}

// Separate discs with all triangles in each disc sharing a center vertex.
fn fans(name: &'static str, discs: u32, sides: u32) -> Mesh {
    let (mut points, mut triangles) = (Vec::new(), Vec::new());
    for d in 0..discs {
        let hub = points.len() as u32;
        let x = 4. * d as f32;
        points.push([x, 0., 0., 1.]);
        for s in 0..sides {
            let angle = std::f32::consts::TAU * s as f32 / sides as f32;
            points.push([x + angle.cos(), angle.sin(), 0., 1.]);
            triangles.push([hub, hub + 1 + s, hub + 1 + (s + 1) % sides]);
        }
    }
    Mesh {
        name,
        points,
        triangles,
    }
}

fn measure(device: &wgpu::Device, queue: &wgpu::Queue, mesh: &Mesh) {
    let buffer = |contents| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            usage: wgpu::BufferUsages::STORAGE,
            contents,
        })
    };
    let source = MeshletInput {
        positions: &buffer(bytemuck::cast_slice(&mesh.points)),
        indices: &buffer(bytemuck::cast_slice(&mesh.triangles)),
    };
    let count = mesh.triangles.len() as u32;
    let pass = Runtime::new(device)
        .build_meshlets(source, count, MeshletOptions::default())
        .unwrap();

    // Exclude command recording. Time submission through GPU completion.
    let mut times: Vec<Duration> = (0..WARMUPS + RUNS)
        .map(|_| {
            let mut encoder = device.create_command_encoder(&Default::default());
            pass.encode(&mut encoder);
            let commands = encoder.finish();
            let start = Instant::now();
            queue.submit([commands]).unwrap();
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            start.elapsed()
        })
        .skip(WARMUPS)
        .collect();
    times.sort_unstable();

    // Check the final report so a refused build cannot pass as a fast result.
    let mut copy = pass.prepare_readback().unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    copy.encode(&mut encoder).unwrap();
    buffers::finish(device, queue, encoder, &[pass.report()]).unwrap();
    let reports: Vec<MeshletReport> = copy.try_readback().unwrap().unwrap();
    assert_eq!(reports[0].status, MeshletStatus::Built);
    assert_eq!(reports[0].triangles, count);

    let ms = |time: Duration| 1000. * time.as_secs_f64();
    println!(
        "{:<12} {count:>9} triangles  {:>7} meshlets  fastest {:>8.2} ms  median {:>8.2} ms  slowest {:>8.2} ms",
        mesh.name,
        reports[0].meshlets,
        ms(times[0]),
        ms(times[RUNS / 2]),
        ms(times[RUNS - 1]),
    );
}

// Weight the incident triangle normals by area before averaging.
fn normals(mesh: &Mesh) -> Vec<[f32; 3]> {
    let mut sums = vec![[0f32; 3]; mesh.points.len()];
    for corners in &mesh.triangles {
        let [a, b, c] = corners.map(|v| mesh.points[v as usize]);
        let (u, v) = (
            [0, 1, 2].map(|k| b[k] - a[k]),
            [0, 1, 2].map(|k| c[k] - a[k]),
        );
        for corner in corners {
            for (k, sum) in sums[*corner as usize].iter_mut().enumerate() {
                let (i, j) = ((k + 1) % 3, (k + 2) % 3);
                *sum += u[i] * v[j] - u[j] * v[i];
            }
        }
    }
    sums.iter()
        .map(|n| n.map(|x| x / n.iter().map(|x| x * x).sum::<f32>().sqrt()))
        .collect()
}

fn measure_levels(device: &wgpu::Device, queue: &wgpu::Queue, mesh: &Mesh, share_queue: bool) {
    let buffer = |contents| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            usage: wgpu::BufferUsages::STORAGE,
            contents,
        })
    };
    let source = MeshletLodInput {
        mesh: MeshletInput {
            positions: &buffer(bytemuck::cast_slice(&mesh.points)),
            indices: &buffer(bytemuck::cast_slice(&mesh.triangles)),
        },
        attributes: Some(VertexAttributes {
            values: &buffer(bytemuck::cast_slice(&normals(mesh))),
            weights: &[0.5; 3],
        }),
        locks: None,
    };
    let count = mesh.triangles.len() as u32;
    let runtime = Runtime::new(device);
    let options = MeshletLodOptions {
        share_queue,
        ..Default::default()
    };

    // Include buffer allocation and waits between levels. Discard the first run, which also
    // compiles pipelines.
    let mut times = Vec::new();
    let mut found = (0, 0);
    for run in 0..6 {
        let start = Instant::now();
        let lod = runtime
            .build_meshlet_lod(queue, source, count, options)
            .unwrap();
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        if run != 0 {
            times.push(start.elapsed());
        }
        let groups = &lod.hierarchy.groups;
        found = (
            lod.hierarchy.meshlets.len(),
            groups.iter().map(|group| group.level + 1).max().unwrap(),
        );
    }
    times.sort_unstable();
    let ms = |time: Duration| 1000. * time.as_secs_f64();
    println!(
        "{:<12} {count:>9} triangles  {:<12} {:>7} meshlets on {} levels  fastest {:>8.2} ms  median {:>8.2} ms  slowest {:>8.2} ms",
        mesh.name,
        if share_queue {
            "shared queue"
        } else {
            "own queue"
        },
        found.0,
        found.1,
        ms(times[0]),
        ms(times[times.len() / 2]),
        ms(times[times.len() - 1]),
    );
}

fn main() {
    let filter = std::env::args().nth(1).unwrap_or_default();
    let (device, queue) = buffers::device().unwrap();
    let meshes = [
        torus("torus20k", 144, 72),
        torus("torus1m", 1000, 501),
        fans("one fan", 1, 4096),
        fans("64 fans", 64, 4096),
    ];
    for mesh in &meshes {
        if format!("{} split", mesh.name).contains(&filter) {
            measure(&device, &queue, mesh);
        }
    }
    for mesh in &meshes[..2] {
        for (name, share_queue) in [("levels", false), ("levels shared", true)] {
            if format!("{} {name}", mesh.name).contains(&filter) {
                measure_levels(&device, &queue, mesh, share_queue);
            }
        }
    }
}
