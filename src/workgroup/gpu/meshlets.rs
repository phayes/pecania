//! Splits one mesh into meshlets. Triangles are sorted along a curve through
//! space and cut into chunks. One workgroup builds the meshlets of each chunk.
use super::{
    DEFAULT_LANES, DevicePass, Input, Kernel, ReportPass, ReportReadback, Runtime, SetupError,
    input, params, require, storage, storage_limit,
};
use crate::workgroup::{Meshlet, MeshletBounds, MeshletOptions, MeshletReport};
use nibe_gpu::plan::Dispatch;

// One `ChunkJob` in the shader.
pub(super) type ChunkRow = [u32; 8];
// The shader's `CHUNK_TRIANGLES`.
const CHUNK_TRIANGLES: u32 = 4096;
// The number of triangles that each `advance` dispatch places.
const TRIANGLES_PER_DISPATCH: u32 = 256;
// The number of triangles that one workgroup of `arrange` handles.
const TILE: u32 = 1024;
// These match `chunk_words` in the shader.
const STATE_WORDS: u64 = 16;
const WORDS_PER_TRIANGLE: u64 = 29;
const WORDS_PER_MESHLET: u64 = 4;

/// The mesh to split. Both buffers need STORAGE usage and stay unchanged. Even for
/// an empty mesh, bind room for one vertex and one index.
#[derive(Clone, Copy, Debug)]
pub struct MeshletInput<'a> {
    /// Four f32 per vertex. The fourth is ignored.
    pub positions: &'a wgpu::Buffer,
    /// Three u32 per triangle.
    pub indices: &'a wgpu::Buffer,
}

/// A prepared meshlet build and its output buffers. The buffers have room for the
/// largest possible result, so read the report to learn how much is in use. After a
/// refused build their contents mean nothing. Encoding again overwrites them.
#[derive(Debug)]
#[must_use = "encode the pass to build the meshlets"]
pub struct MeshletPass {
    arrange: Option<[DevicePass; 3]>,
    begin: ReportPass<MeshletReport>,
    advance: ReportPass<MeshletReport>,
    advances: u32,
    total: ReportPass<MeshletReport>,
    copy: ReportPass<MeshletReport>,
    finish: ReportPass<MeshletReport>,
    meshlets: wgpu::Buffer,
    vertices: wgpu::Buffer,
    triangles: wgpu::Buffer,
    bounds: wgpu::Buffer,
}

impl Runtime {
    /// Prepares a build that puts every triangle of a mesh in one meshlet. The
    /// first `triangles` triangles of the index list are used. Triangles keep
    /// their winding, and refer to the original vertices.
    ///
    /// Nearby triangles that share vertices end up together. Triangles share a
    /// vertex only if they use the same vertex number.
    pub fn build_meshlets(
        &self,
        source: MeshletInput<'_>,
        triangles: u32,
        options: MeshletOptions,
    ) -> Result<MeshletPass, SetupError> {
        self.build_meshlets_with_lanes(source, triangles, options, DEFAULT_LANES)
    }

    fn build_meshlets_with_lanes(
        &self,
        source: MeshletInput<'_>,
        triangles: u32,
        options: MeshletOptions,
        lanes: u32,
    ) -> Result<MeshletPass, SetupError> {
        if !options.valid() {
            return Err(SetupError::InvalidMeshletOptions);
        }
        let device = &self.0.device;
        let limit = storage_limit(&device.limits());
        let index_bytes = 12 * u64::from(triangles);
        require("indices", index_bytes, limit)?;
        let positions = Input::bound("positions", source.positions, 16);
        let indices = Input::bound("indices", source.indices, index_bytes.max(4));
        Input::check(&[positions, indices], None, &device.limits())?;

        // Cut the sorted triangles into chunks of nearly equal size.
        let chunks = triangles.div_ceil(CHUNK_TRIANGLES).max(1);
        let (mut first, mut words, mut most_meshlets) = (0, 0u64, 0u32);
        let mut rows: Vec<ChunkRow> = Vec::with_capacity(chunks as usize);
        for c in 0..chunks {
            let count = triangles / chunks + u32::from(c < triangles % chunks);
            let bound = options.most_meshlets(count);
            rows.push([
                3 * first,
                count,
                options.max_vertices,
                options.max_triangles,
                options.min_triangles,
                options.split_distance.to_bits(),
                words as u32,
                0,
            ]);
            first += count;
            words += STATE_WORDS
                + WORDS_PER_TRIANGLE * u64::from(count)
                + WORDS_PER_MESHLET * u64::from(bound);
            most_meshlets += bound;
        }
        let bounds_bytes = u64::from(most_meshlets.max(1)) * size_of::<MeshletBounds>() as u64;
        require("meshlet words", 4 * words, limit)?;
        require("meshlet bounds", bounds_bytes, limit)?;

        let buffer = |label, bytes: u64| storage(device, label, bytes.max(4));
        let meshlet_bytes = u64::from(most_meshlets.max(1)) * size_of::<Meshlet>() as u64;
        let meshlets = buffer("meshlets", meshlet_bytes);
        let vertices = buffer("meshlet vertices", index_bytes);
        let packed = buffer("meshlet triangles", 4 * u64::from(triangles));
        let bounds = buffer("meshlet bounds", bounds_bytes);
        let arranged = buffer("arranged triangles", index_bytes);
        let table = params(device, rows.as_flattened());
        let words = buffer("meshlet words", 4 * words);
        let offsets = buffer("meshlet offsets", 16 * u64::from(chunks));

        let arrange = (triangles != 0)
            .then(|| self.arrange_triangles([positions, indices], &arranged, triangles, lanes))
            .transpose()?;
        let kernel = |stage| self.0.pipeline(stage, lanes);
        let groups = u64::from(chunks);
        let table = input("meshlet chunks", &table);
        let words = input("meshlet words", &words);
        let begin = kernel(Kernel::MeshletsBegin)?.bind_rows(
            chunks,
            groups,
            [
                table,
                positions,
                input("arranged triangles", &arranged),
                words,
            ],
            None,
            None,
        )?;
        let reports = begin.reports();
        let advance = kernel(Kernel::MeshletsAdvance)?.bind_rows(
            chunks,
            groups,
            [table, words],
            Some(reports),
            None,
        )?;
        let total = kernel(Kernel::MeshletsTotal)?.bind_rows(
            1,
            1,
            [
                input("chunk reports", reports),
                input("meshlet offsets", &offsets),
            ],
            None,
            None,
        )?;
        let lists = [
            input("meshlet vertices", &vertices),
            input("meshlet triangles", &packed),
        ];
        let copy = kernel(Kernel::MeshletsCopy)?.bind_rows(
            chunks,
            groups,
            [
                table,
                words,
                input("meshlet offsets", &offsets),
                input("meshlets", &meshlets),
                lists[0],
                lists[1],
            ],
            Some(reports),
            None,
        )?;
        let finish = kernel(Kernel::MeshletsFinish)?.bind_rows(
            1,
            most_meshlets.div_ceil(lanes).into(),
            [
                input("meshlets", &meshlets),
                positions,
                lists[0],
                lists[1],
                input("meshlet bounds", &bounds),
            ],
            Some(total.reports()),
            None,
        )?;
        Ok(MeshletPass {
            arrange,
            begin,
            advance,
            advances: triangles.div_ceil(chunks).div_ceil(TRIANGLES_PER_DISPATCH),
            total,
            copy,
            finish,
            meshlets,
            vertices,
            triangles: packed,
            bounds,
        })
    }

    // Measure and make keys, sort, then write the triangles in the new order.
    fn arrange_triangles(
        &self,
        source: [Input<'_>; 2],
        arranged: &wgpu::Buffer,
        triangles: u32,
        lanes: u32,
    ) -> Result<[DevicePass; 3], SetupError> {
        let device = &self.0.device;
        let tiles = triangles.div_ceil(TILE);
        let extents = storage(device, "triangle extents", 32 * u64::from(tiles + 1));
        let keys = storage(device, "triangle keys", 4 * u64::from(triangles));
        let order = storage(device, "triangle order", 4 * u64::from(triangles));

        // Write one parameter record per phase, at the alignment the device needs.
        let stride = device.limits().min_uniform_buffer_offset_alignment.max(16);
        let mut parameters = vec![0u8; 4 * stride as usize];
        for (phase, record) in parameters.chunks_mut(stride as usize).enumerate() {
            record[..8].copy_from_slice(bytemuck::cast_slice(&[phase as u32, triangles]));
        }
        let steps = [tiles, 1, tiles, tiles].map(|groups| [groups, 1, 1]);
        let step = |phase: usize| Dispatch {
            parameter_offset: phase as u32 * stride,
            workgroups: steps[phase],
        };
        let pass = |phases: &[Dispatch]| {
            DevicePass::prepare(
                &self.0,
                Kernel::MeshletsArrange,
                lanes,
                &parameters,
                phases,
                [
                    source[0],
                    source[1],
                    input("triangle extents", &extents),
                    input("triangle keys", &keys),
                    input("triangle order", &order),
                    input("arranged triangles", arranged),
                ],
            )
        };
        Ok([
            pass(&[step(0), step(1), step(2)])?,
            self.sort_indices(&keys, &order, triangles)?,
            pass(&[step(3)])?,
        ])
    }
}

impl MeshletPass {
    /// Records the whole build. The outputs are complete once the commands finish.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        for pass in self.arrange.iter().flatten() {
            pass.encode(encoder);
        }
        self.begin.encode(encoder);
        for _ in 0..self.advances {
            self.advance.encode(encoder);
        }
        self.total.encode(encoder);
        self.copy.encode(encoder);
        self.finish.encode(encoder);
    }

    /// One [`Meshlet`] per meshlet.
    pub fn meshlets(&self) -> &wgpu::Buffer {
        &self.meshlets
    }

    /// The vertex lists of all meshlets, one u32 vertex number per entry.
    pub fn vertices(&self) -> &wgpu::Buffer {
        &self.vertices
    }

    /// One u32 per triangle, as [`Meshlet::first_triangle`] describes.
    pub fn triangles(&self) -> &wgpu::Buffer {
        &self.triangles
    }

    /// One [`MeshletBounds`] per meshlet.
    pub fn bounds(&self) -> &wgpu::Buffer {
        &self.bounds
    }

    /// The single [`MeshletReport`].
    pub fn report(&self) -> &wgpu::Buffer {
        self.total.reports()
    }

    /// Prepares a copy of the report. Encode the copy after this pass.
    pub fn prepare_readback(&self) -> Result<ReportReadback<MeshletReport>, SetupError> {
        self.total.prepare_readback()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workgroup::MeshletStatus;
    use std::collections::HashMap;
    use wgpu::{BufferUsages as Usage, util::DeviceExt};

    struct Built {
        report: MeshletReport,
        meshlets: Vec<Meshlet>,
        vertices: Vec<u32>,
        triangles: Vec<u32>,
        bounds: Vec<MeshletBounds>,
    }

    impl Built {
        fn corners(&self, m: usize) -> impl Iterator<Item = [u32; 3]> + '_ {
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

    fn device() -> (wgpu::Device, wgpu::Queue) {
        let adapter = pollster::block_on(
            wgpu::Instance::default().request_adapter(&wgpu::RequestAdapterOptions::default()),
        )
        .unwrap();
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap()
    }

    fn build(
        (device, queue): &(wgpu::Device, wgpu::Queue),
        points: &[[f32; 4]],
        list: &[[u32; 3]],
        lanes: u32,
    ) -> Built {
        let buffer = |contents: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                usage: Usage::STORAGE,
                contents,
            })
        };
        let positions = buffer(bytemuck::cast_slice(points));
        // A binding cannot be empty, even when no triangles are used.
        let unused = [[u32::MAX; 3]];
        let bound = if list.is_empty() { &unused } else { list };
        let indices = buffer(bytemuck::cast_slice(bound));
        let source = MeshletInput {
            positions: &positions,
            indices: &indices,
        };
        let pass = Runtime::new(device)
            .build_meshlets_with_lanes(source, list.len() as u32, MeshletOptions::default(), lanes)
            .unwrap();
        let outputs = [
            pass.report(),
            pass.meshlets(),
            pass.vertices(),
            pass.triangles(),
            pass.bounds(),
        ];
        let mut encoder = device.create_command_encoder(&Default::default());
        pass.encode(&mut encoder);
        let copies = outputs.map(|output| {
            let copy = device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: output.size(),
                usage: Usage::COPY_DST | Usage::MAP_READ,
                mapped_at_creation: false,
            });
            encoder.copy_buffer_to_buffer(output, 0, &copy, 0, output.size());
            copy
        });
        queue.submit([encoder.finish()]).unwrap();
        for copy in &copies {
            copy.map_async(wgpu::MapMode::Read, .., |result| result.unwrap());
        }
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let [report, meshlets, vertices, triangles, bounds] =
            copies.map(|copy| copy.get_mapped_range(..).unwrap().to_vec());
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

    // The mesh `torus20k` in tools/meshopt_reference/meshes.h.
    fn torus() -> (Vec<[f32; 4]>, Vec<[u32; 3]>) {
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

    fn distance(a: [f32; 4], b: [f32; 4]) -> f64 {
        (0..3)
            .map(|k| (f64::from(a[k]) - f64::from(b[k])).powi(2))
            .sum::<f64>()
            .sqrt()
    }

    // Total length of the edges between two different meshlets.
    fn border(points: &[[f32; 4]], built: &Built) -> f64 {
        let mut sides: HashMap<[u32; 2], (usize, bool)> = HashMap::new();
        for m in 0..built.meshlets.len() {
            for v in built.corners(m) {
                for k in 0..3 {
                    let (a, b) = (v[k], v[(k + 1) % 3]);
                    let side = sides.entry([a.min(b), a.max(b)]).or_insert((m, false));
                    side.1 |= side.0 != m;
                }
            }
        }
        sides
            .iter()
            .filter(|(_, side)| side.1)
            .map(|(edge, _)| distance(points[edge[0] as usize], points[edge[1] as usize]))
            .sum()
    }

    fn lowest_first(v: [u32; 3]) -> [u32; 3] {
        let k = (0..3).min_by_key(|&k| v[k]).unwrap();
        [v[k], v[(k + 1) % 3], v[(k + 2) % 3]]
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn meshlets_of_a_large_torus_are_as_good_as_meshoptimizer() {
        let gpu = device();
        let (points, list) = torus();
        let built = build(&gpu, &points, &list, DEFAULT_LANES);
        assert_eq!(built.report.status, MeshletStatus::Built);

        // Every triangle comes out once, with the same winding.
        let mut found: Vec<_> = (0..built.meshlets.len())
            .flat_map(|m| built.corners(m).map(lowest_first).collect::<Vec<_>>())
            .collect();
        let mut wanted: Vec<_> = list.iter().copied().map(lowest_first).collect();
        found.sort_unstable();
        wanted.sort_unstable();
        assert!(found == wanted);

        for (meshlet, bounds) in built.meshlets.iter().zip(&built.bounds) {
            assert!(meshlet.vertex_count <= 128 && meshlet.triangle_count <= 128);
            let first = meshlet.first_vertex as usize;
            let mut size: f64 = 0.;
            for &v in &built.vertices[first..first + meshlet.vertex_count as usize] {
                let p = points[v as usize];
                assert!(distance(p, bounds.sphere) <= f64::from(bounds.sphere[3]));
                assert!((0..3).all(|k| (bounds.low[k]..=bounds.high[k]).contains(&p[k])));
                size = size.max(distance(p, points[built.vertices[first] as usize]));
            }
            // A sphere of this size around the first vertex would hold them all.
            // The method does not find the smallest sphere, so allow some excess.
            assert!(f64::from(bounds.sphere[3]) < 1.2 * size, "{bounds:?}");
        }

        // The reference tool's `geometry torus20k` gives 127.2 triangles per
        // meshlet and a border of 130.2 for level 0. Cutting the mesh into chunks
        // makes the border longer.
        let fill = list.len() as f64 / built.meshlets.len() as f64;
        let border = border(&points, &built);
        println!("{fill:.1} triangles per meshlet, border {border:.1}");
        assert!(fill >= 0.95 * 127.2, "{fill} triangles per meshlet");
        assert!(border <= 1.13 * 130.2, "border {border}");
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn every_lane_count_builds_the_same_meshlets() {
        let gpu = device();
        let (points, list) = torus();
        // Two chunks of the largest size.
        let list = &list[..8192];
        let one = build(&gpu, &points, list, 1);
        assert_eq!(one.report.triangles, 8192);
        for lanes in [3, 64, 128, 256] {
            let other = build(&gpu, &points, list, lanes);
            assert_eq!(other.report, one.report, "{lanes} lanes");
            assert!(other.meshlets == one.meshlets, "{lanes} lanes");
            assert!(other.vertices == one.vertices, "{lanes} lanes");
            assert!(other.triangles == one.triangles, "{lanes} lanes");
            assert!(other.bounds == one.bounds, "{lanes} lanes");
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn meshlet_builds_refuse_bad_input_and_accept_none() {
        let gpu = device();
        let (points, mut list) = torus();
        let none = build(&gpu, &points, &list[..0], DEFAULT_LANES);
        assert_eq!(none.report.status, MeshletStatus::Built);
        assert_eq!(none.report.meshlets, 0);
        // One bad index refuses the whole mesh, although it is in one chunk.
        list[9000][1] = points.len() as u32;
        let bad = build(&gpu, &points, &list, DEFAULT_LANES);
        assert_eq!(bad.report.status, MeshletStatus::BadInput);
        assert_eq!(bad.report.meshlets, 0);
    }
}
