//! Shared GPU test fixtures and measurements for meshlet builds.
use super::{GpuBatch, MeshletInput, Preparation, PreparedSurface, Runtime};
use crate::workgroup::{Counts, Meshlet, MeshletBounds, MeshletOptions, MeshletReport};
use std::collections::HashMap;
use wgpu::{BufferUsages as Usage, util::DeviceExt};

pub type Gpu = (wgpu::Device, wgpu::Queue);

pub fn device() -> Gpu {
    device_with(wgpu::Limits::default())
}

pub fn device_with(required_limits: wgpu::Limits) -> Gpu {
    let adapter = pollster::block_on(
        wgpu::Instance::default().request_adapter(&wgpu::RequestAdapterOptions::default()),
    )
    .unwrap();
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits,
        ..Default::default()
    }))
    .unwrap()
}

pub fn upload<T: bytemuck::NoUninit>((device, _): &Gpu, rows: &[T]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        usage: Usage::STORAGE | Usage::COPY_SRC,
        contents: bytemuck::cast_slice(rows),
    })
}

pub const NONE: u32 = u32::MAX;
pub const UNUSED: Face = [NONE; 3];

pub type Face = [u32; 3];

pub fn collapsed([a, b, c]: Face) -> bool {
    a == b || b == c || c == a
}

/// Reserves space for `list` without uploading it. An empty list still needs one row so the shader
/// can bind the buffer.
pub fn bound(gpu: &Gpu, list: &[Face]) -> wgpu::Buffer {
    gpu.0.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 12 * list.len().max(1) as u64,
        usage: Usage::STORAGE | Usage::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Records three runs using the same triangle buffer. The first reverses row order, the second
/// supplies invalid indices and the last restores `list`. Checking the last result catches data
/// left over from earlier runs.
pub fn encode_after_others(
    gpu: &Gpu,
    list: &[Face],
    target: &wgpu::Buffer,
    encode: impl Fn(&mut wgpu::CommandEncoder),
) -> wgpu::CommandEncoder {
    let mut encoder = gpu.0.create_command_encoder(&Default::default());
    let reversed: Vec<_> = list.iter().rev().copied().collect();
    let bad = vec![[0, NONE, 1]; list.len()];
    for rows in [&reversed[..], &bad, list] {
        if !rows.is_empty() {
            let rows = upload(gpu, rows);
            encoder.copy_buffer_to_buffer(&rows, 0, target, 0, rows.size());
        }
        encode(&mut encoder);
    }
    encoder
}

pub fn scramble(seed: u32) -> u32 {
    let mixed = (seed ^ seed >> 16).wrapping_mul(0x45d9_f3b5);
    (mixed ^ mixed >> 15).wrapping_mul(0x2c1b_3c6d) >> 3
}

/// Builds a repeatable mix of triangles and unused rows. With few vertices, repeated indices
/// within a triangle and edges shared by many triangles become more likely.
pub fn tangle(faces: u32, vertices: u32) -> Vec<Face> {
    (0..faces)
        .map(|face| {
            if face % 17 == 5 {
                return UNUSED;
            }
            // Reuse some vertex triples, then vary the starting corner or reverse the order.
            let seed = if face % 5 == 2 { face / 3 } else { face };
            let [a, b, c] = [0, 1, 2].map(|k| scramble(3 * seed + k) % vertices);
            match scramble(face) % 4 {
                0 => [b, c, a],
                1 => [b, a, c],
                _ => [a, b, c],
            }
        })
        .collect()
}

/// Returns `faces` triangles in separate strips and the total vertex count. Each strip has
/// `length` triangles except possibly the last. Use a positive `length` and map each triangle
/// `i` to a unique output row `order(i)` in `0..faces`.
pub fn strips(faces: u32, length: u32, order: impl Fn(u32) -> u32) -> (Vec<Face>, u32) {
    let mut list = vec![UNUSED; faces as usize];
    for i in 0..faces {
        let first = i + 2 * (i / length);
        let turned = i % length % 2;
        list[order(i) as usize] = [first + turned, first + 1 - turned, first + 2];
    }
    (list, faces + 2 * faces.div_ceil(length))
}

/// Records commands to build a nonempty batch and prepare its surfaces for indexed searches.
/// Supply one `[vertex_count, face_count]` pair per mesh in `sizes`. Group points and faces in
/// the same mesh order. Restart vertex numbering at zero for each mesh.
pub fn indexed_surface(
    gpu: &Gpu,
    sizes: &[[u32; 2]],
    points: &[[f32; 4]],
    faces: &[Face],
) -> (PreparedSurface, wgpu::CommandEncoder) {
    let limit = sizes.iter().map(|size| size[1]).max().unwrap();
    let options = Preparation::new(limit).with_index();
    prepared_surface(gpu, sizes, points, faces, options)
}

/// Records commands to prepare a nonempty mesh batch with the supplied options. Use the same mesh
/// order and local vertex numbering as [`indexed_surface`]. Returns the surface and the encoder
/// holding the commands.
pub fn prepared_surface(
    gpu: &Gpu,
    sizes: &[[u32; 2]],
    points: &[[f32; 4]],
    faces: &[Face],
    options: Preparation,
) -> (PreparedSurface, wgpu::CommandEncoder) {
    let capacity = |&[vertices, faces]: &[u32; 2]| Counts {
        vertices,
        edges: vertices + faces,
        faces,
    };
    let capacities: Vec<_> = sizes.iter().map(capacity).collect();
    let mut encoder = gpu.0.create_command_encoder(&Default::default());
    let batch = GpuBatch::allocate_empty(&gpu.0, &mut encoder, &capacities).unwrap();
    let builder = batch.scratch.defaults.builder().unwrap();
    builder
        .for_batch(&batch, &upload(gpu, sizes), &upload(gpu, faces))
        .unwrap()
        .encode(&mut encoder);
    let positions = batch.positions(&upload(gpu, points)).unwrap();
    positions.mark_written(&mut encoder);
    let surface = batch.prepare_surface(&positions, options).unwrap();
    surface.encode(&mut encoder);
    (surface, encoder)
}

/// Runs the recorded commands, then returns the bytes of each buffer.
pub fn read<const N: usize>(
    (device, queue): &Gpu,
    mut encoder: wgpu::CommandEncoder,
    buffers: [&wgpu::Buffer; N],
) -> [Vec<u8>; N] {
    let copies = buffers.map(|buffer| {
        let copy = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: buffer.size(),
            usage: Usage::COPY_DST | Usage::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(buffer, 0, &copy, 0, buffer.size());
        copy
    });
    queue.submit([encoder.finish()]).unwrap();
    for copy in &copies {
        copy.map_async(wgpu::MapMode::Read, .., |result| result.unwrap());
    }
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(60)),
        })
        .unwrap();
    copies.map(|copy| copy.get_mapped_range(..).unwrap().to_vec())
}

pub struct Built {
    pub report: MeshletReport,
    pub meshlets: Vec<Meshlet>,
    pub vertices: Vec<u32>,
    pub triangles: Vec<u32>,
    pub bounds: Vec<MeshletBounds>,
}

impl Built {
    pub fn corners(&self, m: usize) -> impl Iterator<Item = [u32; 3]> + '_ {
        let meshlet = self.meshlets[m];
        let first = meshlet.first_triangle as usize;
        self.triangles[first..first + meshlet.triangle_count as usize]
            .iter()
            .map(move |packed| {
                [0, 8, 16].map(|shift| {
                    let local = packed >> shift & 255;
                    assert!(local < meshlet.vertex_count);
                    self.vertices[(meshlet.first_vertex + local) as usize]
                })
            })
    }
}

/// Builds one level of meshlets with default options.
pub fn build(
    gpu: &Gpu,
    points: &[[f32; 4]],
    list: &[[u32; 3]],
    lanes: impl Into<Option<u32>>,
) -> Built {
    let options = MeshletOptions::default();
    // Bind one entry even for an empty triangle list.
    let unused = [[u32::MAX; 3]];
    let bound = if list.is_empty() { &unused } else { list };
    let source = MeshletInput {
        positions: &upload(gpu, points),
        indices: &upload(gpu, bound),
    };
    let pass = Runtime::new(&gpu.0)
        .build_meshlets_with_lanes(source, list.len() as u32, options, lanes.into())
        .unwrap();
    let mut encoder = gpu.0.create_command_encoder(&Default::default());
    pass.encode(&mut encoder);
    let outputs = [
        pass.report(),
        pass.meshlets(),
        pass.vertices(),
        pass.triangles(),
        pass.bounds(),
    ];
    let [report, meshlets, vertices, triangles, bounds] = read(gpu, encoder, outputs);
    let report = MeshletReport::from_bytes(&report).unwrap();
    let mut built = Built {
        report,
        meshlets: bytemuck::pod_collect_to_vec(&meshlets),
        vertices: bytemuck::pod_collect_to_vec(&vertices),
        triangles: bytemuck::pod_collect_to_vec(&triangles),
        bounds: bytemuck::pod_collect_to_vec(&bounds),
    };
    built.meshlets.truncate(report.meshlets as usize);
    built.bounds.truncate(report.meshlets as usize);
    built.vertices.truncate(report.vertices as usize);
    built.triangles.truncate(report.triangles as usize);
    built
}

/// Reproduces `torus20k` from `tools/meshopt_reference/meshes.h`.
pub fn torus() -> (Vec<[f32; 4]>, Vec<[u32; 3]>) {
    const AROUND: u32 = 144;
    const ACROSS: u32 = 72;
    let (mut points, mut list) = (Vec::new(), Vec::new());
    for i in 0..AROUND {
        for j in 0..ACROSS {
            let a = std::f32::consts::TAU * i as f32 / AROUND as f32;
            let b = std::f32::consts::TAU * j as f32 / ACROSS as f32;
            let wave = (9. * a).sin() * (5. * b).cos() + 0.3 * (41. * a + 23. * b).sin();
            let r = 0.4 + 0.03 * wave;
            let ring = 1. + r * b.cos();
            points.push([ring * a.cos(), ring * a.sin(), r * b.sin(), 5.]);
            let (p, q) = ((i + 1) % AROUND, (j + 1) % ACROSS);
            let at = |i, j| i * ACROSS + j;
            list.push([at(i, j), at(p, j), at(p, q)]);
            list.push([at(i, j), at(p, q), at(i, q)]);
        }
    }
    (points, list)
}

/// Duplicates one ring of the torus so vertices on opposite sides of the seam have distinct
/// indices and identical positions.
pub fn seamed_torus() -> (Vec<[f32; 4]>, Vec<[u32; 3]>) {
    const RING: u32 = 72;
    let (mut points, mut list) = torus();
    let first = points.len() as u32;
    points.extend_from_within(..RING as usize);
    let last = list.len() - 2 * RING as usize;
    for corner in list[last..].as_flattened_mut() {
        if *corner < RING {
            *corner += first;
        }
    }
    (points, list)
}

pub fn distance(a: [f32; 4], b: [f32; 4]) -> f64 {
    (0..3)
        .map(|k| (f64::from(a[k]) - f64::from(b[k])).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// Returns the total length of edges shared by different pieces, counting each edge once. Pair
/// each triangle with its piece index.
pub fn border(points: &[[f32; 4]], triangles: impl Iterator<Item = ([u32; 3], usize)>) -> f64 {
    let mut sides: HashMap<[u32; 2], (usize, bool)> = HashMap::new();
    for (v, piece) in triangles {
        for k in 0..3 {
            let (a, b) = (v[k], v[(k + 1) % 3]);
            let side = sides.entry([a.min(b), a.max(b)]).or_insert((piece, false));
            side.1 |= side.0 != piece;
        }
    }
    sides
        .iter()
        .filter(|(_, side)| side.1)
        .map(|(edge, _)| distance(points[edge[0] as usize], points[edge[1] as usize]))
        .sum()
}
