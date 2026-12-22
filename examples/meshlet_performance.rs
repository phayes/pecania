//! Times the meshlet builder. The meshes are generated, so it needs no files. For
//! meshoptimizer's time on the same torus, run the `time` command of
//! tools/meshopt_reference. Close other programs first.
#[allow(dead_code)]
#[path = "support/buffers.rs"]
mod buffers;
use pecania::wgpu::{self, util::DeviceExt};
use pecania::workgroup::{
    MeshletOptions, MeshletReport, MeshletStatus,
    gpu::{MeshletInput, Runtime},
};
use std::time::{Duration, Instant};

const WARMUPS: usize = 3;
const RUNS: usize = 15;

struct Mesh {
    name: &'static str,
    points: Vec<[f32; 4]>,
    triangles: Vec<[u32; 3]>,
}

// The torus of tools/meshopt_reference/meshes.h.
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

// Discs far apart, each with all its triangles around one vertex.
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

    // Time from submitting the commands until the GPU has finished them.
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

    // A build that failed would look fast, so check the last one.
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

fn main() {
    let (device, queue) = buffers::device().unwrap();
    for mesh in [
        torus("torus20k", 144, 72),
        torus("torus1m", 1000, 501),
        fans("one fan", 1, 4096),
        fans("64 fans", 64, 4096),
    ] {
        measure(&device, &queue, &mesh);
    }
}
