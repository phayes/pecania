//! Split one mesh into meshlets. Sort nearby triangles together, then assign each chunk of
//! triangles to one workgroup.
use super::{
    DEFAULT_LANES, DevicePass, Input, Kernel, ReportPass, ReportReadback, Runtime, SetupError,
    input, params, require, storage, storage_limit,
};
use crate::workgroup::{Meshlet, MeshletBounds, MeshletOptions, MeshletReport};

// Match the shader's `ChunkJob` layout.
pub(super) type ChunkRow = [u32; 8];
// The shader's `CHUNK_TRIANGLES`.
const CHUNK_TRIANGLES: u32 = 4096;
// Maximum triangles placed per chunk by one `advance` dispatch.
const TRIANGLES_PER_DISPATCH: u32 = 256;
// Triangles per tile in the `arrange` kernel.
const TILE: u32 = 1024;
// These match `chunk_words` in the shader.
const STATE_WORDS: u64 = 16;
const WORDS_PER_TRIANGLE: u64 = 29;
const WORDS_PER_MESHLET: u64 = 4;

/// Read-only inputs with `STORAGE` usage. Even for an empty mesh, reserve space for one vertex
/// and one index.
#[derive(Clone, Copy, Debug)]
pub struct MeshletInput<'a> {
    /// Four f32 values per vertex in x, y, z order with the fourth ignored.
    pub positions: &'a wgpu::Buffer,
    /// Three u32 indices into `positions` per triangle.
    pub indices: &'a wgpu::Buffer,
}

/// A prepared build with output buffers sized for the largest possible result. Check the
/// [`MeshletReport`] for success and used lengths before reading them. Discard all output on
/// refusal. Running the pass again overwrites the buffers.
#[derive(Debug)]
#[must_use = "encode the pass to build the meshlets"]
pub struct MeshletPass {
    arrange: Option<[DevicePass; 5]>,
    chunks: ChunkPass,
}

/// Builds meshlets for chunks of an index list in the supplied chunk order.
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

/// Appends pairs of first triangle and triangle count covering `count` triangles starting at
/// `first`. An empty range produces one empty chunk.
pub(super) fn cut_into_chunks(mut first: u32, count: u32, chunks: &mut Vec<[u32; 2]>) {
    // Balance chunk sizes to keep workgroups busy for similar durations.
    let parts = count.div_ceil(CHUNK_TRIANGLES).max(1);
    for c in 0..parts {
        let size = count / parts + u32::from(c < count % parts);
        chunks.push([first, size]);
        first += size;
    }
}

/// Returns the temporary storage size of one chunk in u32 words.
pub(super) fn chunk_words(triangles: u32, options: &MeshletOptions) -> u64 {
    STATE_WORDS
        + WORDS_PER_TRIANGLE * u64::from(triangles)
        + WORDS_PER_MESHLET * u64::from(options.most_meshlets(triangles))
}

impl Runtime {
    /// Prepares to split the first `triangles` triangles into meshlets. Each triangle appears
    /// exactly once and retains its winding. Meshlets refer to the original vertices.
    ///
    /// The builder favors nearby triangles that share vertex indices. Equal coordinates alone
    /// do not establish a connection. Weld duplicate vertices first if you want them to count
    /// as shared.
    pub fn build_meshlets(
        &self,
        source: MeshletInput<'_>,
        triangles: u32,
        options: MeshletOptions,
    ) -> Result<MeshletPass, SetupError> {
        self.build_meshlets_with_lanes(source, triangles, options, None)
    }

    /// Selects lane counts per stage unless `lanes` overrides them.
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

    /// Prepares at least one chunk in the format returned by [`cut_into_chunks`]. Supply
    /// validated options. Set `lanes` to override the lane counts selected for each stage.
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

        // Give each chunk more lanes for small batches. The cutoffs were measured on an M1 Max.
        // Lane count does not change the result.
        let wide = match chunks.len() {
            0..=16 => 256,
            17..=64 => 128,
            _ => DEFAULT_LANES,
        };
        let kernels = [Kernel::MeshletsBegin, Kernel::MeshletsAdvance];
        let wide = lanes.unwrap_or_else(|| self.0.lanes_up_to(wide, &kernels));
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

    // Compute spatial keys from triangle centers, sort by key and reorder the triangles.
    pub(super) fn arrange_triangles(
        &self,
        source: [Input<'_>; 2],
        arranged: &wgpu::Buffer,
        triangles: u32,
        lanes: u32,
    ) -> Result<[DevicePass; 5], SetupError> {
        let device = &self.0.device;
        let tiles = triangles.div_ceil(TILE);
        let extents = storage(device, "triangle extents", 32 * u64::from(tiles + 1));
        let keys = storage(device, "triangle keys", 4 * u64::from(triangles));
        let order = storage(device, "triangle order", 4 * u64::from(triangles));

        let pass = |phase: u32, workgroups: u32| {
            self.phases(
                Kernel::MeshletsArrange(phase),
                lanes,
                &[([triangles, 0, 0, 0], workgroups)],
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
            pass(0, tiles)?,
            pass(1, 1)?,
            pass(2, tiles)?,
            self.sort_indices(&keys, &order, triangles)?,
            pass(3, tiles)?,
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

    /// Returns the number of parts you can record with [`Self::encode_part`].
    pub fn parts(&self) -> u32 {
        self.advances + 2
    }

    /// Records one part of the build. Call once for each index in `0..self.parts()`, in order.
    /// You can submit each part separately to let the GPU draw frames between parts.
    pub fn encode_part(&self, encoder: &mut wgpu::CommandEncoder, part: u32) {
        debug_assert!(part < self.parts());
        if part == 0 {
            self.begin.encode(encoder);
        } else if part <= self.advances {
            self.advance.encode(encoder);
        } else {
            self.total.encode(encoder);
            self.copy.encode(encoder);
            self.finish.encode(encoder);
        }
    }

    /// Records all parts of the build in order with a single call.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        for part in 0..self.parts() {
            self.encode_part(encoder, part);
        }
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

    /// One u32 index into the original mesh per vertex list entry.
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

    /// Returns the buffer containing one [`MeshletReport`] for the whole build.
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
            // Use the sphere centered on the first vertex as a reference. Allow extra room
            // because the computed sphere need not be minimal.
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

    // Small batches normally use 256 lanes. Exercise the fallback for limited workgroup
    // storage.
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
        // One invalid index in one chunk must cause the entire build to fail.
        list[9000][1] = points.len() as u32;
        let bad = build(&gpu, &points, &list, None);
        assert_eq!(bad.report.status, MeshletStatus::BadInput);
        assert_eq!(bad.report.meshlets, 0);
    }
}
