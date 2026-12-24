//! Draws rows of rings and saves the last frame as a PPM image. Each meshlet has its own color
//! so you can see how the rings split into smaller pieces.
//!
//! ```sh
//! cargo run --release --features workgroup-gpu --example draw_meshlets -- meshlets.ppm
//! ```
#[allow(dead_code)]
#[path = "support/meshlets.rs"]
mod meshlets;
#[allow(dead_code)]
#[path = "support/workgroup.rs"]
mod support;
use meshlets::{Camera, Matrix, Renderer, Scene, Surface};
use pecania::workgroup::{
    MeshletLodOptions,
    gpu::{MeshletInput, MeshletLodInput, Runtime},
};
use std::f32::consts::TAU;

const IMAGE: [u32; 2] = [1280, 720];
const RINGS: u32 = 400;

// The ring wraps around the z axis and has 32,768 outward-facing triangles.
fn ring() -> (Vec<[f32; 4]>, Vec<u32>) {
    const AROUND: u32 = 256;
    const ACROSS: u32 = 64;
    let (mut points, mut indices) = (Vec::new(), Vec::new());
    for i in 0..AROUND {
        for j in 0..ACROSS {
            let (a, b) = (TAU * i as f32 / 256., TAU * j as f32 / 64.);
            let r = 0.4 + 0.03 * (9. * a).sin() * (5. * b).cos();
            let out = 1. + r * b.cos();
            points.push([out * a.cos(), out * a.sin(), r * b.sin(), 1.]);
            let at = |i, j| i % AROUND * ACROSS + j % ACROSS;
            let corners = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
            indices.extend([0, 1, 2, 0, 2, 3].map(|k: usize| corners[k]));
        }
    }
    (points, indices)
}

// Rotate each ring differently and move the camera to the right between frames.
fn instances(camera_x: f32) -> Vec<Matrix> {
    (0..RINGS)
        .map(|i| {
            let (column, row) = ((i % 20) as f32, (i / 20) as f32);
            let (s, c) = (1.7 * i as f32).sin_cos();
            let x = 2.2 * (column - 9.5) - camera_x;
            [
                [c, 0., -s, 0.],
                [0., 1., 0., 0.],
                [s, 0., c, 0.],
                [x, -0.8, -3.5 - 2.2 * row, 1.],
            ]
        })
        .collect()
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or("meshlets.ppm".into());
    let (device, queue) = support::device();
    let (points, indices) = ring();
    let positions = support::storage(&device, "positions", &points);
    let indices = support::storage(&device, "indices", &indices);
    let source = MeshletLodInput {
        mesh: MeshletInput {
            positions: &positions,
            indices: &indices,
        },
        attributes: None,
        locks: None,
    };
    let triangles = 2 * points.len() as u32;
    let lod = Runtime::new(&device)
        .build_meshlet_lod(&queue, source, triangles, MeshletLodOptions::default())
        .expect("build the levels of detail");
    let features = meshlets::shader_features(&device);
    let shader = support::linked("examples/shaders", "draw_meshlets", features);
    let renderer = Renderer::new(&device, &shader);

    // Depth runs from 1 at the near plane to 0 at infinity.
    let near = 0.1;
    let up = 1.5;
    let across = up * IMAGE[1] as f32 / IMAGE[0] as f32;
    let clip_from_view = [
        [across, 0., 0., 0.],
        [0., up, 0., 0.],
        [0., 0., 0., -1.],
        [0., 0., near, 0.],
    ];
    let camera = Camera::new(clip_from_view, IMAGE, near, 1.);

    let mut before = None;
    for n in 0..4 {
        let instances = instances(0.1 * n as f32);
        let scene = Scene {
            lod: &lod,
            positions: &positions,
            instances: &instances,
        };
        let mut encoder = device.create_command_encoder(&Default::default());
        let frame = renderer.encode(&mut encoder, camera, scene, before.as_ref());
        let words = support::finish(&device, &queue, encoder, &[&frame.rounds]);
        let (first, second, retested) = (words[0], words[1], words[2]);
        println!(
            "frame {n}: {first} meshlets in the first round, {second} in the second, {} hidden",
            retested - second
        );
        before = Some(frame);
    }

    // Write the final frame's pixel colors to the output file.
    let frame = before.unwrap();
    let encoder = device.create_command_encoder(&Default::default());
    let words = support::finish(&device, &queue, encoder, &[&frame.surfaces]);
    let mut image = format!("P6 {} {} 255\n", IMAGE[0], IMAGE[1]).into_bytes();
    for surface in bytemuck::cast_slice::<u32, Surface>(&words) {
        image.extend(&surface.color[..3]);
    }
    std::fs::write(&path, image).expect("write the image");
    println!("saved {path}");
}
