//! Check which meshlets the renderer draws and which triangles appear in the image.
#[path = "../examples/support/meshlets.rs"]
mod meshlets;
#[allow(dead_code)]
#[path = "../examples/support/workgroup.rs"]
mod support;
use meshlets::{Camera, Frame, Matrix, Renderer, Scene, Surface};
use pecania::wgpu::{self, util::DeviceExt};
use pecania::workgroup::{
    Meshlet, MeshletLodOptions,
    gpu::{MeshletInput, MeshletLod, MeshletLodInput, Runtime},
};
use std::collections::{HashMap, HashSet};

const IMAGE: [u32; 2] = [640, 448];

// The ring wraps around the z axis and has 20,736 outward-facing triangles. Its closed surface
// makes gaps easy to detect. An edge along a gap belongs to just one triangle.
fn torus() -> (Vec<[f32; 4]>, Vec<u32>) {
    const AROUND: u32 = 144;
    const ACROSS: u32 = 72;
    let (mut points, mut indices) = (Vec::new(), Vec::new());
    for i in 0..AROUND {
        for j in 0..ACROSS {
            let a = std::f32::consts::TAU * i as f32 / AROUND as f32;
            let b = std::f32::consts::TAU * j as f32 / ACROSS as f32;
            // The wavy side needs more detail than the smooth side.
            let wave = (1. + a.cos()) * (9. * a).sin() * (5. * b).cos();
            let r = 0.4 + 0.03 * wave;
            let ring = 1. + r * b.cos();
            points.push([ring * a.cos(), ring * a.sin(), r * b.sin(), 1.]);
            let at = |i, j| i % AROUND * ACROSS + j % ACROSS;
            let corners = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
            indices.extend([0, 1, 2, 0, 2, 3].map(|k: usize| corners[k]));
        }
    }
    (points, indices)
}

// Scale each axis, rotate by `angle` around y, then translate.
fn place(angle: f32, scale: [f32; 3], [x, y, z]: [f32; 3]) -> Matrix {
    let (s, c) = angle.sin_cos();
    [
        [c * scale[0], 0., -s * scale[0], 0.],
        [0., scale[1], 0., 0.],
        [s * scale[2], 0., c * scale[2], 0.],
        [x, y, z, 1.],
    ]
}

// Place rings at different distances, including mirrored and stretched rings, rings outside the
// view and rings around the camera.
fn instances() -> Vec<Matrix> {
    vec![
        place(0.4, [1.; 3], [-1.2, 0.3, -4.]),
        place(1.1, [-1., 1., 1.], [1.3, 0.2, -5.]),
        place(2., [0.5, 2., 1.], [0., -1., -9.]),
        place(0.2, [3.; 3], [-9., 5., -30.]),
        place(0.2, [1., 1., -4.], [12., -3., -40.]),
        place(0.3, [1.; 3], [0., 0., 6.]),
        place(0., [1.; 3], [40., 0., -10.]),
        place(1.5, [1.; 3], [0.9, 0., 0.]),
        place(0.7, [-3., 3., 3.], [1., 0., -2.]),
        place(2.5, [2., 8., 4.], [-1., 1., 1.]),
        // Sheared, so its axes are not perpendicular.
        [
            [1., 0., 0., 0.],
            [1.2, 1., 0., 0.],
            [0., 0.5, 1., 0.],
            [2.5, -1.5, -6., 1.],
        ],
    ]
}

// Instance 5 lies behind the camera. Instance 6 lies to the right of the view.
const OUTSIDE: [u32; 2] = [5, 6];

fn perspective(threshold: f32) -> Camera {
    let up = 1.5;
    let across = up * IMAGE[1] as f32 / IMAGE[0] as f32;
    let clip_from_view = [
        [across, 0., 0., 0.],
        [0., up, 0., 0.],
        [0., 0., 0., -1.],
        [0., 0., 0.05, 0.],
    ];
    Camera::new(clip_from_view, IMAGE, 0.05, threshold)
}

// Shows a box 20 units wide, 14 high and 100 deep.
fn orthographic(threshold: f32) -> Camera {
    let clip_from_view = [
        [0.1, 0., 0., 0.],
        [0., 1. / 7., 0., 0.],
        [0., 0., 0.01, 0.],
        [0., 0., 1., 1.],
    ];
    Camera::new(clip_from_view, IMAGE, 0.05, threshold)
}

// Model one eye of a tilted headset. The projection rotates the image, shifts its center,
// offsets the camera sideways and puts the far plane 25 units away.
fn tilted_eye(threshold: f32) -> Camera {
    let (sin, cos) = 0.5f32.sin_cos();
    let (across, up) = (1.1, 1.5);
    let (near, far) = (0.05, 25.);
    let aside = 0.4;
    let clip_from_view = [
        [cos * across, sin * across, 0., 0.],
        [-sin * up, cos * up, 0., 0.],
        [0.3 * cos, 0.3 * sin, near / (far - near), -1.],
        [
            aside * cos * across,
            aside * sin * across,
            near * far / (far - near),
            0.,
        ],
    ];
    Camera::new(clip_from_view, IMAGE, near, threshold)
}

// An oblique projection shifts points sideways with depth, as in a technical drawing.
fn oblique(threshold: f32) -> Camera {
    let mut camera = orthographic(threshold);
    camera.clip_from_view[2] = [0.05, 0.03, 0.01, 0.];
    camera.clip_from_view[3][0] = 0.4;
    camera
}

const CAMERAS: [fn(f32) -> Camera; 4] = [perspective, orthographic, tilted_eye, oblique];

struct World {
    gpu: (wgpu::Device, wgpu::Queue),
    renderer: Renderer,
    positions: wgpu::Buffer,
    lod: MeshletLod,
    vertices: Vec<u32>,
    triangles: Vec<u32>,
}

struct Image {
    drawn: Vec<[u32; 2]>,
    // Meshlets drawn in each round and meshlets retested in the second round.
    rounds: [u32; 2],
    retested: u32,
    // For each round, the triangles drawn from the index buffer and the meshlets that didn't fit.
    indexed: [u32; 2],
    unindexed: [u32; 2],
    visited: Vec<u32>,
    pixels: Vec<u32>,
    frame: Frame,
}

impl World {
    fn new() -> Self {
        let gpu = support::device();
        let (device, queue) = &gpu;
        let (points, indices) = torus();
        let positions = support::storage(device, "positions", &points);
        let indices = support::storage(device, "indices", &indices);
        let mesh = MeshletInput {
            positions: &positions,
            indices: &indices,
        };
        let lod = Runtime::new(device)
            .build_meshlet_lod(
                queue,
                MeshletLodInput {
                    mesh,
                    attributes: None,
                    locks: None,
                },
                points.len() as u32 * 2,
                MeshletLodOptions::default(),
            )
            .unwrap();
        let encoder = device.create_command_encoder(&Default::default());
        let lists = [&lod.vertices, &lod.triangles];
        let words = support::finish(device, queue, encoder, &lists);
        let (vertices, triangles) = words.split_at(lod.vertices.size() as usize / 4);
        let features = meshlets::shader_features(device);
        let shader = support::linked("examples/shaders", "draw_meshlets", features);
        Self {
            renderer: Renderer::new(device, &shader),
            positions,
            vertices: vertices.to_vec(),
            triangles: triangles.to_vec(),
            lod,
            gpu,
        }
    }

    fn draw(&self, camera: Camera, instances: &[Matrix]) -> Image {
        self.draw_after(camera, instances, None)
    }

    fn draw_after(&self, camera: Camera, instances: &[Matrix], before: Option<&Image>) -> Image {
        let (device, queue) = &self.gpu;
        let mut encoder = device.create_command_encoder(&Default::default());
        let scene = Scene {
            lod: &self.lod,
            positions: &self.positions,
            instances,
        };
        let before = before.map(|image| &image.frame);
        let frame = self.renderer.encode(&mut encoder, camera, scene, before);
        let buffers = [
            &frame.rounds,
            &frame.draws,
            &frame.drawn,
            &frame.visited,
            &frame.pixels,
        ];
        let words = support::finish(device, queue, encoder, &buffers);
        let mut rest = &words[..];
        let [first, second, retested] = support::take::<[u32; 3]>(&mut rest, 1)[0];
        let draws = support::take::<u32>(&mut rest, frame.draws.size() as usize / 4);
        let mut list = support::take::<[u32; 2]>(&mut rest, frame.drawn.size() as usize / 8);
        list.truncate((first + second) as usize);
        Image {
            drawn: list,
            rounds: [first, second],
            retested,
            indexed: [draws[0] / 3, draws[7] / 3],
            unindexed: [draws[15], draws[19]],
            visited: support::take(&mut rest, frame.visited.size() as usize / 4),
            pixels: rest.to_vec(),
            frame,
        }
    }

    fn surfaces(&self, image: &Image) -> Vec<Surface> {
        let (device, queue) = &self.gpu;
        let encoder = device.create_command_encoder(&Default::default());
        let words = support::finish(device, queue, encoder, &[&image.frame.surfaces]);
        support::take(&mut &words[..], image.pixels.len())
    }

    fn meshlet(&self, m: u32) -> Meshlet {
        self.lod.hierarchy.meshlets[m as usize]
    }

    fn corners(&self, m: u32, triangle: u32) -> [u32; 3] {
        let meshlet = self.meshlet(m);
        let packed = self.triangles[(meshlet.first_triangle + triangle) as usize];
        [0, 8, 16]
            .map(|shift| self.vertices[(meshlet.first_vertex + (packed >> shift & 255)) as usize])
    }

    // Compare instance and vertex indices at each pixel. Packed IDs depend on draw list order,
    // which can change between runs.
    fn seen(&self, image: &Image) -> Vec<Option<(u32, [u32; 3])>> {
        let name = |&packed: &u32| {
            let slot = (packed >> 8).checked_sub(1)?;
            let [instance, m] = image.drawn[slot as usize];
            Some((instance, self.corners(m, packed & 255)))
        };
        image.pixels.iter().map(name).collect()
    }
}

fn moved(m: &Matrix, p: [f32; 4]) -> [f32; 4] {
    [0, 1, 2, 3].map(|row| (0..4).map(|column| m[column][row] * p[column]).sum())
}

// Draw the original triangles on the CPU without meshlets. Record the instance and vertex
// indices of the nearest front face at each pixel. All instances must be in front of the
// camera.
fn drawn_on_cpu(camera: Camera, instances: &[Matrix]) -> Vec<Option<(u32, [u32; 3])>> {
    let (points, indices) = torus();
    let [width, height] = IMAGE.map(|x| x as f32);
    let mut pixels = vec![(0., None); (IMAGE[0] * IMAGE[1]) as usize];
    for (i, place) in instances.iter().enumerate() {
        // Project to pixel coordinates and store reciprocal depth, which varies linearly across
        // the projected triangle.
        let project = |&p: &[f32; 4]| {
            let [x, y, _, w] = moved(&camera.clip_from_view, moved(place, p));
            assert!(w > camera.near);
            [
                0.5 * width * (1. + x / w),
                0.5 * height * (1. - y / w),
                1. / w,
            ]
        };
        let corners: Vec<_> = points.iter().map(project).collect();
        let mirrored = place[0][0] * place[2][2] - place[2][0] * place[0][2] < 0.;
        for t in indices.chunks(3) {
            let [a, b, c] = [t[0], t[1], t[2]].map(|v| corners[v as usize]);
            let area = |p: [f32; 3], q: [f32; 3], x: f32, y: f32| {
                (q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0])
            };
            // Counterclockwise triangles have a negative area, because y points down.
            let whole = area(a, b, c[0], c[1]);
            if (whole < 0.) == mirrored || whole == 0. {
                continue;
            }
            let span = |k: usize, size: f32| {
                let low = a[k].min(b[k]).min(c[k]).clamp(0., size);
                let high = a[k].max(b[k]).max(c[k]).clamp(0., size);
                low as u32..high.ceil() as u32
            };
            for (y, x) in span(1, height).flat_map(|y| span(0, width).map(move |x| (y, x))) {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let weights = [area(b, c, px, py), area(c, a, px, py), area(a, b, px, py)]
                    .map(|part| part / whole);
                let near = weights[0] * a[2] + weights[1] * b[2] + weights[2] * c[2];
                let pixel = &mut pixels[(y * IMAGE[0] + x) as usize];
                if weights.iter().all(|&w| w >= 0.) && near > pixel.0 {
                    *pixel = (near, Some((i as u32, [t[0], t[1], t[2]])));
                }
            }
        }
    }
    pixels.into_iter().map(|(_, name)| name).collect()
}

#[test]
#[ignore = "requires a GPU adapter"]
fn full_detail_looks_like_the_original_mesh() {
    let world = World::new();
    let places = &instances()[..5];
    let turned = |name: Option<(u32, [u32; 3])>| {
        name.map(|(i, mut corners)| {
            corners.sort_unstable();
            (i, corners)
        })
    };
    let image = world.draw(perspective(0.), places);
    let expected = drawn_on_cpu(perspective(0.), places);
    let covered = expected.iter().flatten().count();
    let differ = world
        .seen(&image)
        .into_iter()
        .zip(expected)
        .filter(|&(a, b)| turned(a) != turned(b))
        .count();
    // Allow for edge pixels where the GPU rounds vertex positions to subpixel coordinates.
    println!("{differ} of {covered} pixels differ");
    assert!(covered > 40_000);
    assert!(differ * 50 < covered);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn skipping_unseen_meshlets_never_changes_the_image() {
    let world = World::new();
    let places = instances();
    // Limit the fraction of meshlets drawn for the first visible ring. Back-facing meshlets can
    // be skipped. The oblique view exposes more of the ring's side.
    let shares = [0.75, 0.75, 0.75, 0.8];
    for (which, camera) in CAMERAS.into_iter().enumerate() {
        for threshold in [0., 1., 20.] {
            let full = world.draw(camera(threshold).draw_unseen(), &places);
            let fast = world.draw(camera(threshold), &places);
            let expected = world.seen(&full);
            let differ = expected
                .iter()
                .zip(world.seen(&fast))
                .filter(|(a, b)| **a != *b)
                .count();
            assert_eq!(differ, 0, "pixels at threshold {threshold}");

            // Require at least four visible instances so the comparison covers several
            // placements.
            let shown: HashSet<_> = expected.iter().flatten().map(|(i, _)| i).collect();
            assert!(shown.len() >= 4, "only {shown:?} are visible");
            assert!(fast.drawn.iter().all(|[i, _]| !OUTSIDE.contains(i)));

            // Check the fraction at full detail. Coarse meshlets can wrap around the ring and
            // include both front and back faces.
            if threshold == 0. {
                let count = |image: &Image| image.drawn.iter().filter(|[i, _]| *i == 0).count();
                let (drawn, all) = (count(&fast), count(&full));
                assert!(
                    (drawn as f32) < shares[which] * all as f32,
                    "camera {which}: {drawn} of {all} meshlets drawn"
                );
            }
        }
    }
}

// Place rows of small rings behind a large nearby ring. Increase `aside` to move the large ring
// right.
fn crowd(aside: f32) -> Vec<Matrix> {
    let mut places = vec![place(0.1, [3.; 3], [aside - 3., 0., -4.])];
    for i in 0..24 {
        let (column, row) = ((i % 6) as f32, (i / 6) as f32);
        let depth = -12. - i as f32;
        places.push(place(
            i as f32,
            [1.; 3],
            [2.4 * column - 6., 2.4 * row - 3.6, depth],
        ));
    }
    places
}

#[test]
#[ignore = "requires a GPU adapter"]
fn skipping_hidden_meshlets_never_changes_the_image() {
    let world = World::new();
    let places = crowd(0.);

    // Compare five histories for the same scene. Use no frame, the same frame, a shifted large
    // ring, a nearby wall that hides much more, and an empty image.
    let wall = vec![place(0., [30.; 3], [-30., 0., -13.]); places.len()];
    let nothing = vec![place(0., [1.; 3], [0., 0., 9.]); places.len()];
    let mut late = [0; 5];
    for (which, camera) in CAMERAS.into_iter().enumerate() {
        for threshold in [0., 1., 5.] {
            let expected = world.draw(camera(threshold).draw_unseen(), &places);
            let first = world.draw(camera(threshold), &places);
            let befores = [
                world.draw(camera(threshold), &places),
                world.draw(camera(20.), &crowd(2.5)),
                world.draw(perspective(20.), &wall),
                world.draw(camera(threshold), &nothing),
            ];
            let mut images = vec![first];
            images.extend(
                befores
                    .iter()
                    .map(|before| world.draw_after(camera(threshold), &places, Some(before))),
            );
            for (i, image) in images.iter().enumerate() {
                let (a, b) = (world.seen(&expected), world.seen(image));
                let differ = a.iter().zip(&b).filter(|(a, b)| a != b).count();
                println!(
                    "camera {which}, threshold {threshold}, case {i}: {:?} drawn, {} tested again",
                    image.rounds, image.retested
                );
                assert_eq!(differ, 0, "camera {which}, {threshold}, case {i}");
                late[i] += image.rounds[1];
            }

            // With no previous depth or an empty image, the first draw handles everything in
            // view. Reusing the same frame defers hidden meshlets and leaves nothing new to
            // draw.
            let [all, _] = images[0].rounds;
            let [drawn, new] = images[1].rounds;
            assert_eq!([images[0].rounds[1], images[0].retested], [0; 2]);
            assert_eq!(images[4].rounds, [all, 0]);
            assert_eq!([drawn + images[1].retested, new], [all, 0]);
            if threshold == 0. {
                let most = [0.2, 0.8, 0.4, 0.85][which];
                assert!((drawn as f32) < most * all as f32, "{drawn} of {all} drawn");
            }
        }
    }

    // The shifted ring and the wall should each cause many visible meshlets to be deferred.
    assert!(late[2] > 500 && late[3] > 500, "{late:?}");

    // The small ring moves into view. Testing its old position against the previous frame must
    // defer it until the second draw.
    let pair = |x| vec![places[0], place(0.5, [1.; 3], [x, 0., -14.])];
    let before = world.draw(perspective(1.), &pair(0.));
    let image = world.draw_after(perspective(1.), &pair(8.), Some(&before));
    let (first, second) = image.drawn.split_at(image.rounds[0] as usize);
    assert!(first.iter().all(|&[instance, _]| instance == 0));
    assert!(second.iter().filter(|[instance, _]| *instance == 1).count() > 2);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn index_buffers_never_change_the_image() {
    let mut world = World::new();
    if meshlets::shader_features(&world.gpu.0).is_empty() {
        println!("skipped: this device has no PRIMITIVE_INDEX");
        return;
    }
    let places = instances();
    let crowded = crowd(0.);
    for (which, camera) in CAMERAS.into_iter().enumerate() {
        for threshold in [0., 5.] {
            // Without an index buffer, every meshlet is drawn the other way.
            world.renderer.most_indexed = 0;
            let expected = world.draw(camera(threshold), &places);
            assert_eq!(expected.indexed, [0; 2]);
            assert_eq!(expected.unindexed, expected.rounds);
            let triangles: u32 = (expected.drawn.iter())
                .map(|&[_, m]| world.meshlet(m).triangle_count)
                .sum();

            // Try a buffer with room for everything, for exactly everything and for a third.
            for most in [1 << 20, triangles, triangles / 3] {
                world.renderer.most_indexed = most;
                let image = world.draw(camera(threshold), &places);
                let (a, b) = (world.seen(&expected), world.seen(&image));
                let differ = a.iter().zip(&b).filter(|(a, b)| a != b).count();
                assert_eq!(differ, 0, "camera {which}, {threshold}, room for {most}");

                // Meshlets have at most 128 triangles, so a full buffer has less than that left.
                if most >= triangles {
                    assert_eq!((image.indexed, image.unindexed), ([triangles, 0], [0; 2]));
                } else {
                    let used = image.indexed[0];
                    assert!(used <= most && used + 128 > most, "{used} of {most}");
                    assert!(image.unindexed[0] > 0);
                }
            }
        }

        // Draw many meshlets in the second round, with room for none, all and half of them.
        let before = world.draw(camera(20.), &crowd(2.5));
        world.renderer.most_indexed = 0;
        let expected = world.draw_after(camera(0.), &crowded, Some(&before));
        world.renderer.most_indexed = 1 << 20;
        let whole = world.draw_after(camera(0.), &crowded, Some(&before));
        assert!(whole.indexed[1] > 0 && whole.unindexed == [0; 2]);
        world.renderer.most_indexed = whole.indexed[1] / 2;
        let part = world.draw_after(camera(0.), &crowded, Some(&before));
        assert!(part.indexed[1] > 0 && part.unindexed[1] > 0);
        for image in [whole, part] {
            let (a, b) = (world.seen(&expected), world.seen(&image));
            let differ = a.iter().zip(&b).filter(|(a, b)| a != b).count();
            assert_eq!(differ, 0, "camera {which}, second round");
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn only_boxes_behind_the_depth_buffer_are_hidden() {
    // Fill the upper left quarter at depth 0.5 and leave the rest empty. Each smaller level
    // keeps the farthest depth among four texels.
    const SIZE: u32 = 16;
    let (device, queue) = support::device();
    let levels = SIZE.ilog2() + 1;
    let depths = |far: f32| -> Vec<f32> {
        (0..levels)
            .flat_map(|n| {
                let size = SIZE >> n;
                (0..size * size).map(move |i| (i % size, i / size, size))
            })
            .map(|(x, y, size)| {
                if 2 * x.max(y) < size && size > 1 {
                    0.5
                } else {
                    far
                }
            })
            .collect()
    };
    let pyramid = |far| {
        let texture = device.create_texture_with_data(
            &queue,
            &wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: SIZE,
                    height: SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: levels,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            Default::default(),
            bytemuck::cast_slice(&depths(far)),
        );
        texture.create_view(&Default::default())
    };

    // Each case gives the minimum corner with its depth step, the maximum corner and the
    // expected visibility test result (true means hidden).
    let step = 1. / 65535.;
    #[rustfmt::skip]
    let cases = [
        ([-0.6, 0.3, 0.6, 0.], [-0.3, 0.6, 0.7, 0.], true, "behind"),
        ([-0.95, 0.1, 0.6, 0.], [-0.3, 0.9, 0.7, 0.], true, "large and behind"),
        ([-0.6, 0.3, 0.4, 0.], [-0.3, 0.6, 0.45, 0.], false, "in front"),
        ([-0.6, 0.3, 0.4, 0.], [-0.3, 0.6, 0.9, 0.], false, "partly in front"),
        ([0.3, 0.3, 0.6, 0.], [0.6, 0.6, 0.7, 0.], false, "to the right"),
        ([-0.6, -0.6, 0.6, 0.], [-0.3, -0.3, 0.7, 0.], false, "below"),
        ([-0.3, 0.3, 0.6, 0.], [0.3, 0.6, 0.7, 0.], false, "across the edge"),
        ([-0.6, 0.3, -0.1, 0.], [-0.3, 0.6, 0.9, 0.], false, "through the near plane"),
        ([-0.6, 0.3, 0.50001, 0.], [-0.3, 0.6, 0.7, 0.], true, "just behind"),
        ([-0.6, 0.3, 0.50001, step], [-0.3, 0.6, 0.7, 0.], false, "less than a step behind"),
        ([-0.6, 0.3, 0.500017, step], [-0.3, 0.6, 0.7, 0.], false, "barely a step behind"),
        ([-0.6, 0.3, 0.50003, step], [-0.3, 0.6, 0.7, 0.], true, "more than a step behind"),
    ];
    let boxes: Vec<[[f32; 4]; 2]> = cases.iter().map(|c| [c.0, c.1]).collect();
    let boxes = support::storage(&device, "boxes", &boxes);
    let hidden = support::storage(&device, "hidden", &[[2u32; 2]; 12]);

    let source = support::linked("tests/shaders", "hidden_meshlets", &[]);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        module: &module,
        entry_point: None,
        layout: None,
        cache: None,
        compilation_options: pecania::geometry_pipeline_options(&[]),
    });
    let resources = [
        wgpu::BindingResource::TextureView(&pyramid(1.)),
        wgpu::BindingResource::TextureView(&pyramid(0.)),
        boxes.as_entire_binding(),
        hidden.as_entire_binding(),
    ];
    let entries: Vec<_> = (0..)
        .zip(resources)
        .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
        .collect();
    let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bindings, &[]);
        pass.dispatch_workgroups(cases.len() as u32, 1, 1);
    }
    let found = support::finish(&device, &queue, encoder, &[&hidden]);
    for (found, (.., expected, name)) in found.chunks(2).zip(cases) {
        assert_eq!(found, [u32::from(expected); 2], "box {name}");
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn shading_finds_the_point_that_each_pixel_sees() {
    let world = World::new();
    let (points, _) = torus();
    let places = &instances()[..5];
    let camera = perspective(2.);
    let image = world.draw(camera, places);
    let surfaces = world.surfaces(&image);
    let point = |p: [f32; 4]| [p[0], p[1], p[2]].map(f64::from);
    let minus = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = |a: [f64; 3], b: [f64; 3]| {
        let part = |i: usize, j: usize| a[i] * b[j] - a[j] * b[i];
        [part(1, 2), part(2, 0), part(0, 1)]
    };

    let (mut checked, mut worst) = (0, [0f64; 3]);
    for (i, seen) in world.seen(&image).into_iter().enumerate() {
        let surface = surfaces[i];
        let Some((instance, corners)) = seen else {
            assert_eq!(surface.color, [0; 4]);
            continue;
        };
        assert_eq!(surface.color[3], 255);
        let mesh = corners.map(|v| point(points[v as usize]));
        let [a, b, c] =
            corners.map(|v| point(moved(&places[instance as usize], points[v as usize])));
        let normal = cross(minus(b, a), minus(c, a));

        // Intersect the camera ray through an image point with the triangle's plane.
        let [across, up] =
            [camera.clip_from_view[0][0], camera.clip_from_view[1][1]].map(f64::from);
        let hit = |x: f64, y: f64| {
            let ray = [
                (2. * x / IMAGE[0] as f64 - 1.) / across,
                (1. - 2. * y / IMAGE[1] as f64) / up,
                -1.,
            ];
            let reach = dot(a, normal) / dot(ray, normal);
            let p = ray.map(|x| x * reach);
            let share = |from: [f64; 3], to: [f64; 3]| {
                dot(cross(minus(to, from), minus(p, from)), normal) / dot(normal, normal)
            };
            let weights = [share(b, c), share(c, a), share(a, b)];
            [0, 1, 2].map(|k| (0..3).map(|j| weights[j] * mesh[j][k]).sum::<f64>())
        };
        let (x, y) = (i as u32 % IMAGE[0], i as u32 / IMAGE[0]);
        let (x, y) = (x as f64 + 0.5, y as f64 + 0.5);

        // Estimate each derivative by sampling just to either side of the pixel center.
        let e = 1e-3;
        let change = |a, b| minus(a, b).map(|x| x / (2. * e));
        let expected = [
            hit(x, y),
            change(hit(x + e, y), hit(x - e, y)),
            change(hit(x, y + e), hit(x, y - e)),
        ];
        let length = |a| dot(a, a).sqrt();
        let step = length(expected[1]).max(length(expected[2]));
        if step > 0.5 {
            // Skip nearly edge-on triangles where rounding a vertex can shift the intersection
            // substantially.
            continue;
        }
        let found = [surface.position, surface.ddx, surface.ddy].map(|v| v.map(f64::from));
        for k in 0..3 {
            let error = length(minus(found[k], expected[k])) / step;
            assert!(error < 1e-3, "pixel {i}: part {k} is off by {error}");
            worst[k] = worst[k].max(error);
        }
        checked += 1;
    }
    println!("{checked} pixels, worst errors {worst:?} of a pixel");
    assert!(checked > 40_000);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn every_instance_is_closed_and_detail_falls_with_distance() {
    let world = World::new();
    let places = instances();

    // Each triangle and the origin form a tetrahedron. Summing their signed volumes gives the
    // volume enclosed by the closed surface.
    let (points, indices) = torus();
    let cone_volume = |corners: [u32; 3]| {
        let [a, b, c] = corners.map(|v| points[v as usize].map(f64::from));
        let turned = |i: usize, j: usize| b[i] * c[j] - b[j] * c[i];
        (a[0] * turned(1, 2) + a[1] * turned(2, 0) + a[2] * turned(0, 1)) / 6.
    };
    let whole: f64 = indices
        .chunks(3)
        .map(|t| cone_volume([t[0], t[1], t[2]]))
        .sum();
    for camera in [perspective, orthographic] {
        let mut mixed = 0;
        for threshold in [0.25, 1., 2., 5., 20.] {
            let image = world.draw(camera(threshold).draw_unseen(), &places);
            let mut sides: HashMap<_, i32> = HashMap::new();
            let mut levels = vec![HashSet::new(); places.len()];
            let mut volumes = vec![0.; places.len()];
            let groups = &world.lod.hierarchy.groups;
            for &[instance, m] in &image.drawn {
                let meshlet = world.meshlet(m);
                levels[instance as usize].insert(groups[meshlet.group as usize].level);
                for t in 0..meshlet.triangle_count {
                    let [a, b, c] = world.corners(m, t);
                    volumes[instance as usize] += cone_volume([a, b, c]);
                    for (a, b) in [(a, b), (b, c), (c, a)] {
                        let way = if a < b { 1 } else { -1 };
                        *sides.entry((instance, a.min(b), a.max(b))).or_default() += way;
                    }
                }
            }
            let open = sides.values().filter(|&&balance| balance != 0).count();
            assert_eq!(open, 0, "open edges at threshold {threshold}");

            // The coarsest ring has 80 triangles and retains 77% of the original volume. The
            // next finer level retains 93%. No level exceeds the original volume. At the lowest
            // threshold the nearby first ring needs almost all its detail.
            let coarsest = groups.iter().map(|group| group.level).max().unwrap();
            for (i, &volume) in volumes.iter().enumerate() {
                let least = if i == 0 && threshold == 0.25 {
                    0.99
                } else if levels[i].contains(&coarsest) {
                    0.75
                } else {
                    0.9
                };
                let ratio = volume / whole;
                assert!(
                    (least..1.01).contains(&ratio),
                    "instance {i}: volume {ratio}"
                );
            }

            // Overlapping levels can leave every edge closed. Check separately that no selected
            // meshlet appears alongside any of its finer sources.
            let drawn: HashSet<_> = image.drawn.iter().copied().collect();
            assert_eq!(drawn.len(), image.drawn.len(), "a meshlet is listed twice");
            for &[instance, m] in &image.drawn {
                let mut finer = vec![world.meshlet(m).source];
                let mut seen = HashSet::new();
                while let Some(g) = finer.pop() {
                    let Some(group) = groups.get(g as usize).filter(|_| seen.insert(g)) else {
                        continue;
                    };
                    for n in group.first_meshlet..group.first_meshlet + group.meshlet_count {
                        assert!(!drawn.contains(&[instance, n]), "{m} and its source {n}");
                        finer.push(world.meshlet(n).source);
                    }
                }
            }
            assert!(levels.iter().all(|levels| !levels.is_empty()));
            mixed += levels.iter().filter(|levels| levels.len() > 1).count();
        }
        // Exercise transitions between levels, where gaps could open.
        assert!(mixed > 10, "only {mixed} instances mix levels");
    }

    // The same ring needs less detail far away.
    let near = place(0.4, [1.; 3], [0., 0., -4.]);
    let far = place(0.4, [1.; 3], [0., 0., -40.]);
    let count = |place| {
        world
            .draw(perspective(1.).draw_unseen(), &[place])
            .drawn
            .len()
    };
    assert!(count(far) * 4 < count(near));
}

#[test]
#[ignore = "requires a GPU adapter"]
fn walking_the_tree_finds_the_same_meshlets() {
    let world = World::new();
    let places = instances();
    let tables = &world.lod.hierarchy;
    for camera in [perspective, orthographic] {
        for threshold in [0.5, 2., 10.] {
            let image = world.draw(camera(threshold), &places);
            let (mut reached, mut tested) = (HashSet::new(), 0);
            for (i, passed) in image.visited.chunks(tables.nodes.len()).enumerate() {
                let mut open = vec![0];
                while let Some(n) = open.pop() {
                    tested += 1;
                    let node = tables.nodes[n as usize];
                    if passed[n as usize] == 0 {
                        continue;
                    }
                    open.extend(node.first_child..node.first_child + node.child_count);
                    if let Some(group) = tables.groups.get(node.group as usize) {
                        let first = group.first_meshlet;
                        reached.extend((first..first + group.meshlet_count).map(|m| [i as u32, m]));
                    }
                }
            }
            // A coarse meshlet's bounds can extend beyond its group's sphere. The tree may skip
            // a meshlet that passes its own test. Compare against an image drawn without
            // culling to catch any missing visible triangles.
            let full = world.draw(camera(threshold).draw_unseen(), &places);
            let slots = full.pixels.iter().filter_map(|x| (x >> 8).checked_sub(1));
            let visible: HashSet<_> = slots.map(|slot| full.drawn[slot as usize]).collect();
            assert!(visible.len() > 10);
            assert!(visible.is_subset(&reached), "threshold {threshold}");
            let all = places.len() * tables.meshlets.len();
            println!(
                "threshold {threshold}: {tested} nodes tested, {} of {all} meshlets reached, {} drawn",
                reached.len(),
                image.drawn.len()
            );
            assert!(reached.len() * 2 < all);
        }
    }
}
