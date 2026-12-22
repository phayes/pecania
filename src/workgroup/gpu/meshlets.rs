//! Splits one mesh into meshlets. Triangles are sorted along a curve through
//! space and cut into chunks. One workgroup builds the meshlets of each chunk.
use super::{
    DEFAULT_LANES, DevicePass, Input, Kernel, ReportPass, ReportReadback, Runtime, SetupError,
    input, params, require, storage, storage_limit,
};
use crate::workgroup::{Meshlet, MeshletBounds, MeshletOptions, MeshletReport};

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
    chunks: ChunkPass,
}

/// Builds the meshlets of chunks of an index list. The outputs hold the chunks in
/// their given order.
#[derive(Debug)]
pub(super) struct ChunkPass {
    begin: ReportPass<MeshletReport>,
    advance: ReportPass<MeshletReport>,
    advances: u32,
    total: ReportPass<MeshletReport>,
    copy: ReportPass<MeshletReport>,
    finish: ReportPass<MeshletReport>,
    pub meshlets: wgpu::Buffer,
    pub vertices: wgpu::Buffer,
    pub triangles: wgpu::Buffer,
    pub bounds: wgpu::Buffer,
}

/// Appends chunks that cover `count` triangles from `first` to `chunks`, each given
/// by its first triangle and its number of triangles.
pub(super) fn cut_into_chunks(mut first: u32, count: u32, chunks: &mut Vec<[u32; 2]>) {
    // Chunks of nearly equal size waste the least.
    let parts = count.div_ceil(CHUNK_TRIANGLES).max(1);
    for c in 0..parts {
        let size = count / parts + u32::from(c < count % parts);
        chunks.push([first, size]);
        first += size;
    }
}

/// The temporary words that a chunk of `triangles` triangles needs.
pub(super) fn chunk_words(triangles: u32, options: &MeshletOptions) -> u64 {
    STATE_WORDS
        + WORDS_PER_TRIANGLE * u64::from(triangles)
        + WORDS_PER_MESHLET * u64::from(options.most_meshlets(triangles))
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
        self.build_meshlets_with_lanes(source, triangles, options, None)
    }

    /// Uses the fastest number of lanes for each step, unless `lanes` sets one.
    pub(super) fn build_meshlets_with_lanes(
        &self,
        source: MeshletInput<'_>,
        triangles: u32,
        options: MeshletOptions,
        lanes: Option<u32>,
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

        // Refuse a mesh that is too large before using memory for it.
        let mut chunks = Vec::new();
        cut_into_chunks(0, triangles, &mut chunks);
        let words: u64 = chunks.iter().map(|c| chunk_words(c[1], &options)).sum();
        require("meshlet words", 4 * words, limit)?;

        let arranged = storage(device, "arranged triangles", index_bytes.max(4));
        let arrange = (triangles != 0)
            .then(|| {
                let lanes = lanes.unwrap_or(DEFAULT_LANES);
                self.arrange_triangles([positions, indices], &arranged, triangles, lanes)
            })
            .transpose()?;
        let chunks = self.build_chunks(positions, &arranged, &chunks, options, lanes)?;
        Ok(MeshletPass { arrange, chunks })
    }

    /// Prepares the meshlets of the given chunks, as [`cut_into_chunks`] makes them.
    /// There must be at least one. The options must be valid. Uses the fastest number
    /// of lanes for each step, unless `lanes` sets one.
    pub(super) fn build_chunks(
        &self,
        positions: Input<'_>,
        arranged: &wgpu::Buffer,
        chunks: &[[u32; 2]],
        options: MeshletOptions,
        lanes: Option<u32>,
    ) -> Result<ChunkPass, SetupError> {
        let device = &self.0.device;
        let limits = device.limits();
        let limit = storage_limit(&limits);

        // A few chunks leave most of a GPU idle, so give each one more lanes. The
        // steps were timed on an M1 Max. Results do not depend on the lane count.
        let wide = match chunks.len() {
            0..=16 => 256,
            17..=64 => 128,
            _ => DEFAULT_LANES,
        };
        let supported = [Kernel::MeshletsBegin, Kernel::MeshletsAdvance]
            .iter()
            .all(|kernel| {
                wide <= limits.max_compute_invocations_per_workgroup
                    && wide <= limits.max_compute_workgroup_size_x
                    && kernel.workgroup_bytes(wide)
                        <= u64::from(limits.max_compute_workgroup_storage_size)
            });
        let wide = lanes.unwrap_or(if supported { wide } else { DEFAULT_LANES });
        let lanes = lanes.unwrap_or(DEFAULT_LANES);

        let (mut triangles, mut longest) = (0u32, 0u32);
        let (mut words, mut most_meshlets) = (0u64, 0u32);
        let mut rows: Vec<ChunkRow> = Vec::with_capacity(chunks.len());
        for &[first, count] in chunks {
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
            triangles += count;
            longest = longest.max(count);
            words += chunk_words(count, &options);
            most_meshlets += options.most_meshlets(count);
        }
        let chunks = chunks.len() as u32;
        let bounds_bytes = u64::from(most_meshlets.max(1)) * size_of::<MeshletBounds>() as u64;
        require("meshlet words", 4 * words, limit)?;
        require("meshlet bounds", bounds_bytes, limit)?;

        let buffer = |label, bytes: u64| storage(device, label, bytes.max(4));
        let meshlet_bytes = u64::from(most_meshlets.max(1)) * size_of::<Meshlet>() as u64;
        let meshlets = buffer("meshlets", meshlet_bytes);
        let vertices = buffer("meshlet vertices", 12 * u64::from(triangles));
        let packed = buffer("meshlet triangles", 4 * u64::from(triangles));
        let bounds = buffer("meshlet bounds", bounds_bytes);
        let table = params(device, rows.as_flattened());
        let words = buffer("meshlet words", 4 * words);
        let offsets = buffer("meshlet offsets", 16 * u64::from(chunks));

        let kernel = |stage| self.0.pipeline(stage, lanes);
        let groups = u64::from(chunks);
        let table = input("meshlet chunks", &table);
        let words = input("meshlet words", &words);
        let begin = self.0.pipeline(Kernel::MeshletsBegin, wide)?.bind_rows(
            chunks,
            groups,
            [
                table,
                positions,
                input("arranged triangles", arranged),
                words,
            ],
            None,
            None,
        )?;
        let reports = begin.reports();
        let advance = self.0.pipeline(Kernel::MeshletsAdvance, wide)?.bind_rows(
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
        Ok(ChunkPass {
            begin,
            advance,
            advances: longest.div_ceil(TRIANGLES_PER_DISPATCH),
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
    pub(super) fn arrange_triangles(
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

        let step = |phase: u32, workgroups: u32| ([phase, triangles, 0, 0], workgroups);
        let pass = |steps: &[([u32; 4], u32)]| {
            self.phases(
                Kernel::MeshletsArrange,
                lanes,
                steps,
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
            pass(&[step(0, tiles), step(1, 1), step(2, tiles)])?,
            self.sort_indices(&keys, &order, triangles)?,
            pass(&[step(3, tiles)])?,
        ])
    }
}

impl ChunkPass {
    /// One report per chunk.
    pub fn chunk_reports(&self) -> &wgpu::Buffer {
        self.begin.reports()
    }

    /// The report of the whole pass.
    pub fn report(&self) -> &wgpu::Buffer {
        self.total.reports()
    }

    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.begin.encode(encoder);
        for _ in 0..self.advances {
            self.advance.encode(encoder);
        }
        self.total.encode(encoder);
        self.copy.encode(encoder);
        self.finish.encode(encoder);
    }
}

impl MeshletPass {
    /// Records the whole build. The outputs are complete once the commands finish.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        for pass in self.arrange.iter().flatten() {
            pass.encode(encoder);
        }
        self.chunks.encode(encoder);
    }

    /// One [`Meshlet`] per meshlet.
    pub fn meshlets(&self) -> &wgpu::Buffer {
        &self.chunks.meshlets
    }

    /// The vertex lists of all meshlets, one u32 vertex number per entry.
    pub fn vertices(&self) -> &wgpu::Buffer {
        &self.chunks.vertices
    }

    /// One u32 per triangle, as [`Meshlet::first_triangle`] describes.
    pub fn triangles(&self) -> &wgpu::Buffer {
        &self.chunks.triangles
    }

    /// One [`MeshletBounds`] per meshlet.
    pub fn bounds(&self) -> &wgpu::Buffer {
        &self.chunks.bounds
    }

    /// The single [`MeshletReport`].
    pub fn report(&self) -> &wgpu::Buffer {
        self.chunks.report()
    }

    /// Prepares a copy of the report. Encode the copy after this pass.
    pub fn prepare_readback(&self) -> Result<ReportReadback<MeshletReport>, SetupError> {
        self.chunks.total.prepare_readback()
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{border, build, device, device_with, distance, torus};
    use crate::workgroup::MeshletStatus;

    fn lowest_first(v: [u32; 3]) -> [u32; 3] {
        let k = (0..3).min_by_key(|&k| v[k]).unwrap();
        [v[k], v[(k + 1) % 3], v[(k + 2) % 3]]
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn meshlets_of_a_large_torus_are_as_good_as_meshoptimizer() {
        let gpu = device();
        let (points, list) = torus();
        let built = build(&gpu, &points, &list, None);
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
        let pieces = (0..built.meshlets.len())
            .flat_map(|m| built.corners(m).map(move |corners| (corners, m)));
        let border = border(&points, pieces);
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

    // Few chunks would run with 256 lanes, but those need more workgroup memory.
    #[test]
    #[ignore = "requires a GPU adapter"]
    fn little_workgroup_memory_still_builds_a_small_mesh() {
        let gpu = device_with(wgpu::Limits {
            max_compute_workgroup_storage_size: 4096,
            ..Default::default()
        });
        let (points, list) = torus();
        let built = build(&gpu, &points, &list[..900], None);
        assert_eq!(built.report.status, MeshletStatus::Built);
        assert_eq!(built.report.triangles, 900);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn meshlet_builds_refuse_bad_input_and_accept_none() {
        let gpu = device();
        let (points, mut list) = torus();
        let none = build(&gpu, &points, &list[..0], None);
        assert_eq!(none.report.status, MeshletStatus::Built);
        assert_eq!(none.report.meshlets, 0);
        // One bad index refuses the whole mesh, although it is in one chunk.
        list[9000][1] = points.len() as u32;
        let bad = build(&gpu, &points, &list, None);
        assert_eq!(bad.report.status, MeshletStatus::BadInput);
        assert_eq!(bad.report.meshlets, 0);
    }
}
