//! Draws a scene of meshlets and checks the image and the choice of meshlets.
#[path = "../examples/support/meshlets.rs"]
mod meshlets;
#[allow(dead_code)]
#[path = "../examples/support/workgroup.rs"]
mod support;
use meshlets::{Camera, Frame, Matrix, Renderer, Scene};
use pecania::wgpu;
use pecania::workgroup::{
    Meshlet, MeshletLodOptions,
    gpu::{MeshletInput, MeshletLod, MeshletLodInput, Runtime},
};
use std::collections::{HashMap, HashSet};

const IMAGE: [u32; 2] = [640, 448];

// A wavy ring around the z axis with 20,736 triangles, facing outward. It is closed, so a gap
// between meshlets leaves an edge with a triangle on only one side.
fn torus() -> (Vec<[f32; 4]>, Vec<u32>) {
    const AROUND: u32 = 144;
    const ACROSS: u32 = 72;
    let (mut points, mut indices) = (Vec::new(), Vec::new());
    for i in 0..AROUND {
        for j in 0..ACROSS {
            let a = std::f32::consts::TAU * i as f32 / AROUND as f32;
            let b = std::f32::consts::TAU * j as f32 / ACROSS as f32;
            // One side is wavy and the other smooth, so they need different levels of detail.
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

// Turns by `angle` about the y axis after scaling each axis, then moves.
fn place(angle: f32, scale: [f32; 3], [x, y, z]: [f32; 3]) -> Matrix {
    let (s, c) = angle.sin_cos();
    [
        [c * scale[0], 0., -s * scale[0], 0.],
        [0., scale[1], 0., 0.],
        [s * scale[2], 0., c * scale[2], 0.],
        [x, y, z, 1.],
    ]
}

// Rings at several distances. Some are mirrored, stretched, outside the view or around the
// camera.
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

// These two instances lie behind the camera and to its right.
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

// One eye of a headset with its head tilted. The projection turns the image, shifts its center,
// moves the camera sideways and has a far plane 25 units away.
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

// Shows depth as a shift to the side, as in a technical drawing.
fn oblique(threshold: f32) -> Camera {
    let mut camera = orthographic(threshold);
    camera.clip_from_view[2] = [0.05, 0.03, 0.01, 0.];
    camera.clip_from_view[3][0] = 0.4;
    camera
}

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
    visited: Vec<u32>,
    pixels: Vec<u32>,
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
        Self {
            renderer: Renderer::new(device, &support::shader("draw_meshlets")),
            positions,
            vertices: vertices.to_vec(),
            triangles: triangles.to_vec(),
            lod,
            gpu,
        }
    }

    fn draw(&self, camera: Camera, instances: &[Matrix]) -> Image {
        let (device, queue) = &self.gpu;
        let mut encoder = device.create_command_encoder(&Default::default());
        let scene = Scene {
            lod: &self.lod,
            positions: &self.positions,
            instances,
        };
        let Frame {
            drawn,
            arguments,
            visited,
            pixels,
        } = self.renderer.encode(&mut encoder, camera, scene);
        let buffers = [&arguments, &drawn, &visited, &pixels];
        let words = support::finish(device, queue, encoder, &buffers);
        let mut rest = &words[..];
        let [_, count, ..] = support::take::<[u32; 4]>(&mut rest, 1)[0];
        let mut list = support::take::<[u32; 2]>(&mut rest, drawn.size() as usize / 8);
        list.truncate(count as usize);
        Image {
            drawn: list,
            visited: support::take(&mut rest, visited.size() as usize / 4),
            pixels: rest.to_vec(),
        }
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

    // The instance and mesh vertices seen in each pixel. Names in the image depend on the order
    // of the draw list, which changes from run to run.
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

// Draws the original mesh on the CPU, without meshlets. Each pixel gets the instance and mesh
// vertices of the nearest front face. All instances must lie in front of the camera.
fn drawn_on_cpu(camera: Camera, instances: &[Matrix]) -> Vec<Option<(u32, [u32; 3])>> {
    let (points, indices) = torus();
    let [width, height] = IMAGE.map(|x| x as f32);
    let mut pixels = vec![(0., None); (IMAGE[0] * IMAGE[1]) as usize];
    for (i, place) in instances.iter().enumerate() {
        // Pixel coordinates, and 1 over the distance, which is linear in the image.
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
    // The GPU rounds positions to a fraction of a pixel, so triangles can differ along edges.
    println!("{differ} of {covered} pixels differ");
    assert!(covered > 40_000);
    assert!(differ * 50 < covered);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn skipping_unseen_meshlets_never_changes_the_image() {
    let world = World::new();
    let places = instances();
    // At most this share of the meshlets of an instance in view may be drawn. The rest face
    // away. An oblique view shows more of the ring's side.
    let cameras: [(fn(f32) -> Camera, f32); 4] = [
        (perspective, 0.75),
        (orthographic, 0.75),
        (tilted_eye, 0.75),
        (oblique, 0.8),
    ];
    for (which, (camera, most)) in cameras.into_iter().enumerate() {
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

            // Seeing at least four instances shows that the comparison covers different places.
            let shown: HashSet<_> = expected.iter().flatten().map(|(i, _)| i).collect();
            assert!(shown.len() >= 4, "only {shown:?} are visible");
            assert!(fast.drawn.iter().all(|[i, _]| !OUTSIDE.contains(i)));

            // This instance is in view. Coarse meshlets bend too much to face away as a whole.
            if threshold == 0. {
                let count = |image: &Image| image.drawn.iter().filter(|[i, _]| *i == 0).count();
                let (drawn, all) = (count(&fast), count(&full));
                assert!(
                    (drawn as f32) < most * all as f32,
                    "camera {which}: {drawn} of {all} meshlets drawn"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn every_instance_is_closed_and_detail_falls_with_distance() {
    let world = World::new();
    let places = instances();

    // The volume between a triangle and the origin. The sum over a closed surface is the volume
    // inside it.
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

            // The coarsest version of the ring has 80 triangles and 77% of the volume. Finer ones
            // have more, but never more than the original.
            for (i, &volume) in volumes.iter().enumerate() {
                let ratio = volume / whole;
                assert!(
                    (0.75..1.01).contains(&ratio),
                    "instance {i}: volume {ratio}"
                );
            }

            // Drawing a part twice at different levels leaves no open edges. Look for meshlets
            // whose finer versions are drawn too.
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
        // Gaps could only open where levels meet.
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
            // The bounds of a coarse meshlet can reach outside its group's sphere, so the tree may
            // skip a meshlet that passes its own test. It must not skip anything visible.
            for slot in image.pixels.iter().filter_map(|x| (x >> 8).checked_sub(1)) {
                let drawn = image.drawn[slot as usize];
                assert!(reached.contains(&drawn), "{drawn:?} at {threshold}");
            }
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
