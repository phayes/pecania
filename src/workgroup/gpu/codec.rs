//! Compresses meshlets for storage or streaming, and restores them.
use super::{
    DEFAULT_LANES, Input, Kernel, MeshletError, ReportPass, Runtime, SetupError, input, require,
    storage, storage_limit, wait,
};
use crate::workgroup::{DecodeStatus, EncodedMeshlet, Meshlet};

// The numbers of meshlets that one workgroup of `measure` and `encode` handles.
const MEASURE_TILE: u32 = 256;
const ENCODE_TILE: u32 = 64;
// The status of `measure`.
const MEASURED: u32 = 1;
const BAD_INPUT: u32 = 2;
const TOO_LARGE: u32 = 3;

/// Meshlets and their lists, as [`Runtime::build_meshlets`] or
/// [`Runtime::build_meshlet_lod`] makes them. All buffers need STORAGE usage and must
/// be different. Even for no meshlets, bind room for one row in each.
#[derive(Clone, Copy, Debug)]
pub struct MeshletLists<'a> {
    /// One [`Meshlet`] per meshlet.
    pub meshlets: &'a wgpu::Buffer,
    /// The vertex lists, one u32 per entry.
    pub vertices: &'a wgpu::Buffer,
    /// One u32 per triangle.
    pub triangles: &'a wgpu::Buffer,
}

/// Compressed vertex lists and triangles. To store them, copy both buffers, which
/// have COPY_SRC usage. To load them again, fill two buffers with STORAGE usage.
/// Decoding also needs the [`Meshlet`] rows, so store those too.
#[derive(Clone, Debug)]
pub struct EncodedMeshlets {
    /// One [`EncodedMeshlet`] per meshlet, in the original order.
    pub table: wgpu::Buffer,
    /// The bytes of all meshlets. Each one starts at a whole word.
    pub stream: wgpu::Buffer,
}

/// A prepared decoder. Its reports are one [`DecodeStatus`] per meshlet.
pub type MeshletDecodePass = ReportPass<DecodeStatus>;

impl Runtime {
    /// Compresses the vertex lists and triangles of the first `count` meshlets,
    /// usually to less than half their size. Positions, bounds and the [`Meshlet`]
    /// rows are not included.
    ///
    /// This submits work to `queue` twice and waits for the first part, so call it
    /// where blocking is acceptable. It does not work in a browser. The queue must
    /// belong to the device of this runtime. Submit the commands that fill the source
    /// buffers first, and do not change those buffers from another thread until this
    /// returns.
    ///
    /// At default limits, one call can compress about 4 million meshlets. Fails with [`MeshletError::BadInput`] if
    /// a meshlet has more than 256 vertices or triangles, or lies outside its buffers.
    pub fn encode_meshlets(
        &self,
        queue: &wgpu::Queue,
        source: MeshletLists<'_>,
        count: u32,
    ) -> Result<EncodedMeshlets, MeshletError> {
        self.encode_meshlets_with_lanes(queue, source, count, DEFAULT_LANES)
    }

    fn encode_meshlets_with_lanes(
        &self,
        queue: &wgpu::Queue,
        source: MeshletLists<'_>,
        count: u32,
        lanes: u32,
    ) -> Result<EncodedMeshlets, MeshletError> {
        let device = &self.0.device;
        let limit = storage_limit(&device.limits());
        let inputs = source.inputs(count);
        Input::check(&inputs, None, &device.limits())?;
        let rows = u64::from(count.max(1));
        let table_bytes = rows * size_of::<EncodedMeshlet>() as u64;
        require("encoded meshlets", table_bytes, limit)?;
        // Refuse what the second part cannot dispatch before running the first.
        let most_groups = device.limits().max_compute_workgroups_per_dimension;
        let groups = count.div_ceil(ENCODE_TILE);
        require("dispatch groups", groups.into(), most_groups.into())?;
        let table = storage(device, "encoded meshlets", table_bytes);
        if count == 0 {
            let stream = storage(device, "meshlet bytes", 4);
            return Ok(EncodedMeshlets { table, stream });
        }

        // Find the size of each meshlet, and from that where each one starts.
        let tiles = count.div_ceil(MEASURE_TILE);
        let sums = storage(device, "encoded sizes", 4 * u64::from(tiles + 2));
        let [meshlets, vertices, triangles] = inputs;
        let step = |phase, workgroups| ([phase, count, 0, 0], workgroups);
        let measure = self.phases(
            Kernel::MeshletsMeasure,
            lanes,
            &[step(0, tiles), step(1, 1), step(2, tiles)],
            [
                meshlets,
                vertices,
                triangles,
                input("encoded meshlets", &table),
                input("encoded sizes", &sums),
            ],
        )?;
        let total = storage(device, "encoded total", 8);
        let mut encoder = device.create_command_encoder(&Default::default());
        measure.encode(&mut encoder);
        encoder.copy_buffer_to_buffer(&sums, 4 * u64::from(tiles), &total, 0, 8);
        let [total] =
            wait::read(device, queue, encoder, [(&total, 8)]).map_err(MeshletError::Device)?;
        let [words, status]: [u32; 2] = bytemuck::pod_read_unaligned(&total);
        match status {
            MEASURED => require("meshlet bytes", 4 * u64::from(words), limit)?,
            BAD_INPUT => return Err(MeshletError::BadInput),
            // The total does not fit in a word. This is the least it can be.
            TOO_LARGE => require("meshlet bytes", 1 << 32, limit)?,
            _ => return Err(MeshletError::Device("the sizes are missing".into())),
        }

        let stream = storage(device, "meshlet bytes", 4 * u64::from(words.max(1)));
        let encode = self.phases(
            Kernel::MeshletsEncode,
            lanes,
            &[([count, 0, 0, 0], groups)],
            [
                meshlets,
                vertices,
                triangles,
                input("encoded meshlets", &table),
                input("meshlet bytes", &stream),
            ],
        )?;
        let mut encoder = device.create_command_encoder(&Default::default());
        encode.encode(&mut encoder);
        wait::submit(queue, encoder).map_err(MeshletError::Device)?;
        Ok(EncodedMeshlets { table, stream })
    }

    /// Prepares to restore the first `count` meshlets. The `meshlets` of `target` say
    /// where the lists of each meshlet go, and are only read. Those places must not
    /// overlap. Its other two buffers are overwritten.
    ///
    /// Triangles keep their corners and winding, but may start at another corner.
    ///
    /// Damaged data is safe to decode, and is often reported. Some damage is not
    /// noticed, so for data that you do not trust, compare a checksum of your own, or
    /// check that vertex numbers and corners are in range.
    pub fn decode_meshlets(
        &self,
        source: &EncodedMeshlets,
        target: MeshletLists<'_>,
        count: u32,
    ) -> Result<MeshletDecodePass, SetupError> {
        self.decode_meshlets_with_lanes(source, target, count, DEFAULT_LANES)
    }

    fn decode_meshlets_with_lanes(
        &self,
        source: &EncodedMeshlets,
        target: MeshletLists<'_>,
        count: u32,
        lanes: u32,
    ) -> Result<MeshletDecodePass, SetupError> {
        let table_bytes = u64::from(count.max(1)) * size_of::<EncodedMeshlet>() as u64;
        let [meshlets, vertices, triangles] = target.inputs(count);
        self.0.pipeline(Kernel::MeshletsDecode, lanes)?.bind_rows(
            count,
            count.div_ceil(lanes).into(),
            [
                Input::bound("encoded meshlets", &source.table, table_bytes),
                Input::bound("meshlet bytes", &source.stream, 4),
                meshlets,
                vertices,
                triangles,
            ],
            None,
            None,
        )
    }
}

impl<'a> MeshletLists<'a> {
    fn inputs(&self, count: u32) -> [Input<'a>; 3] {
        let table_bytes = u64::from(count.max(1)) * size_of::<Meshlet>() as u64;
        [
            Input::bound("meshlets", self.meshlets, table_bytes),
            Input::bound("meshlet vertices", self.vertices, 4),
            Input::bound("meshlet triangles", self.triangles, 4),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{self, Gpu};
    use super::*;
    use crate::workgroup::MeshletLodOptions;
    use crate::workgroup::gpu::{MeshletInput, MeshletLod};

    fn hierarchy(gpu: &Gpu) -> MeshletLod {
        let (points, list) = testing::torus();
        let mesh = MeshletInput {
            positions: &testing::upload(gpu, &points),
            indices: &testing::upload(gpu, &list),
        };
        let options = MeshletLodOptions::default();
        Runtime::new(&gpu.0)
            .build_meshlet_lod(&gpu.1, mesh.into(), list.len() as u32, options)
            .unwrap()
    }

    fn lists(lod: &MeshletLod) -> MeshletLists<'_> {
        MeshletLists {
            meshlets: &lod.meshlets,
            vertices: &lod.vertices,
            triangles: &lod.triangles,
        }
    }

    fn words(gpu: &Gpu, buffer: &wgpu::Buffer) -> Vec<u32> {
        let encoder = gpu.0.create_command_encoder(&Default::default());
        let [bytes] = testing::read(gpu, encoder, [buffer]);
        bytemuck::pod_collect_to_vec(&bytes)
    }

    // Decodes into buffers that start out full of ones.
    fn decode(
        gpu: &Gpu,
        source: &EncodedMeshlets,
        lod: &MeshletLod,
        lanes: u32,
    ) -> (Vec<Option<DecodeStatus>>, Vec<u32>, Vec<u32>) {
        let ones =
            |like: &wgpu::Buffer| testing::upload(gpu, &vec![u32::MAX; like.size() as usize / 4]);
        let (vertices, triangles) = (ones(&lod.vertices), ones(&lod.triangles));
        let target = MeshletLists {
            meshlets: &lod.meshlets,
            vertices: &vertices,
            triangles: &triangles,
        };
        let count = lod.hierarchy.meshlets.len() as u32;
        let pass = Runtime::new(&gpu.0)
            .decode_meshlets_with_lanes(source, target, count, lanes)
            .unwrap();
        let mut encoder = gpu.0.create_command_encoder(&Default::default());
        pass.encode(&mut encoder);
        let [reports, vertices, triangles] =
            testing::read(gpu, encoder, [pass.reports(), &vertices, &triangles]);
        (
            reports.chunks(4).map(DecodeStatus::from_bytes).collect(),
            bytemuck::pod_collect_to_vec(&vertices),
            bytemuck::pod_collect_to_vec(&triangles),
        )
    }

    // The same corners and winding, whichever corner comes first.
    fn turned(packed: u32) -> [u32; 3] {
        let mut corners = [0, 8, 16].map(|shift| packed >> shift & 255);
        while corners[0] != *corners.iter().min().unwrap() {
            corners.rotate_left(1);
        }
        corners
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn a_hierarchy_survives_compression() {
        let gpu = testing::device();
        let runtime = Runtime::new(&gpu.0);
        let lod = hierarchy(&gpu);
        let count = lod.hierarchy.meshlets.len() as u32;
        assert!(count > MEASURE_TILE, "{count} meshlets fit in one tile");
        let (vertices, triangles) = (words(&gpu, &lod.vertices), words(&gpu, &lod.triangles));

        let mut first = None;
        for lanes in [1, 3, 64, 128, 256] {
            let encoded = runtime
                .encode_meshlets_with_lanes(&gpu.1, lists(&lod), count, lanes)
                .unwrap();
            let bytes = (words(&gpu, &encoded.table), words(&gpu, &encoded.stream));
            let same = first.get_or_insert_with(|| bytes.clone());
            assert!(*same == bytes, "{lanes} lanes");

            let (reports, got_vertices, got_triangles) = decode(&gpu, &encoded, &lod, lanes);
            assert!(reports.iter().all(|&r| r == Some(DecodeStatus::Decoded)));
            assert!(got_vertices == vertices, "{lanes} lanes");
            let turned = |list: &[u32]| list.iter().copied().map(turned).collect::<Vec<_>>();
            assert!(turned(&got_triangles) == turned(&triangles));
        }

        // The meshlets follow each other without gaps, and end with the stream.
        let (table, stream) = first.unwrap();
        let rows: Vec<EncodedMeshlet> = bytemuck::pod_collect_to_vec(&table);
        let mut at = 0;
        for (row, meshlet) in rows.iter().zip(&lod.hierarchy.meshlets) {
            assert_eq!(row.first_word, at);
            assert_eq!(row.vertex_count, meshlet.vertex_count);
            assert_eq!(row.triangle_count, meshlet.triangle_count);
            at += row.bytes.div_ceil(4);
        }
        assert_eq!(at as usize, stream.len());
        let before = vertices.len() + triangles.len();
        println!("{before} words become {}", stream.len());
        assert!(2 * stream.len() < before);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn damage_is_reported_for_the_affected_meshlets_only() {
        let gpu = testing::device();
        let lod = hierarchy(&gpu);
        let count = lod.hierarchy.meshlets.len() as u32;
        let encoded = Runtime::new(&gpu.0)
            .encode_meshlets(&gpu.1, lists(&lod), count)
            .unwrap();
        let mut rows: Vec<EncodedMeshlet> =
            bytemuck::pod_collect_to_vec(&words(&gpu, &encoded.table));
        // Wrong lengths, a place outside the stream, and counts that do not agree
        // with the meshlet. Some wrong lengths go unnoticed, but not these two.
        rows[1].bytes += 1;
        rows[3].bytes -= 1;
        rows[5].first_word = u32::MAX;
        rows[7].vertex_count += 1;
        rows[9].triangle_count = 1000;
        let damaged = EncodedMeshlets {
            table: testing::upload(&gpu, &rows),
            stream: encoded.stream,
        };

        let (reports, got_vertices, _) = decode(&gpu, &damaged, &lod, DEFAULT_LANES);
        let vertices = words(&gpu, &lod.vertices);
        for (m, (report, meshlet)) in reports.iter().zip(&lod.hierarchy.meshlets).enumerate() {
            let bad = [1, 3, 5, 7, 9].contains(&m);
            let want = [DecodeStatus::Decoded, DecodeStatus::Damaged][usize::from(bad)];
            assert_eq!(*report, Some(want), "meshlet {m}");
            let first = meshlet.first_vertex as usize;
            let range = first..first + meshlet.vertex_count as usize;
            assert!(bad || got_vertices[range.clone()] == vertices[range]);
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn a_stream_above_the_limit_is_refused() {
        const LIMIT: u32 = 1 << 16;
        let gpu = testing::device_with(wgpu::Limits {
            max_storage_buffer_binding_size: LIMIT.into(),
            ..Default::default()
        });
        // The first step takes a byte, and all others take none. With 64 bytes of
        // control bits and one for the triangle, a meshlet needs 66 bytes, or 17 words.
        let row = Meshlet {
            first_vertex: 0,
            vertex_count: 256,
            first_triangle: 0,
            triangle_count: 1,
            group: 0,
            source: 0,
        };
        let numbers: Vec<u32> = (7..7 + 256).collect();
        let source = MeshletLists {
            meshlets: &testing::upload(&gpu, &[row; 1000]),
            vertices: &testing::upload(&gpu, &numbers),
            triangles: &testing::upload(&gpu, &[0x020100u32]),
        };
        let encode = |count| Runtime::new(&gpu.0).encode_meshlets(&gpu.1, source, count);
        let most = LIMIT / 68;
        assert_eq!(encode(most).unwrap().stream.size(), u64::from(68 * most));
        let Err(MeshletError::Setup(SetupError::Limit { needed, .. })) = encode(most + 1) else {
            panic!("expected a limit");
        };
        assert_eq!(needed, u64::from(68 * (most + 1)));
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn meshlets_outside_their_buffers_are_not_encoded() {
        let gpu = testing::device();
        let runtime = Runtime::new(&gpu.0);
        // One more of each than a meshlet can have.
        let numbers: Vec<u32> = (7..7 + 257).collect();
        let (vertices, triangles) = (
            testing::upload(&gpu, &numbers),
            testing::upload(&gpu, &[0x020100u32; 257]),
        );
        let encode = |rows: &[Meshlet], count: u32| {
            let source = MeshletLists {
                meshlets: &testing::upload(&gpu, rows),
                vertices: &vertices,
                triangles: &triangles,
            };
            runtime.encode_meshlets(&gpu.1, source, count)
        };
        let good = Meshlet {
            first_vertex: 0,
            vertex_count: 3,
            first_triangle: 0,
            triangle_count: 1,
            group: 0,
            source: 0,
        };
        // Meshlets may share lists. The smallest one takes 17 bytes.
        let encoded = encode(&[good, good], 2).unwrap();
        assert_eq!(encoded.stream.size(), 40);
        assert_eq!(encode(&[good], 0).unwrap().stream.size(), 4);
        let largest = Meshlet {
            vertex_count: 256,
            triangle_count: 256,
            ..good
        };
        encode(&[good, largest], 2).unwrap();
        for bad in [
            Meshlet {
                first_vertex: 255,
                ..good
            },
            Meshlet {
                first_triangle: u32::MAX,
                ..good
            },
            Meshlet {
                vertex_count: 257,
                ..good
            },
            Meshlet {
                triangle_count: 257,
                ..good
            },
        ] {
            let result = encode(&[good, bad], 2);
            assert!(matches!(result, Err(MeshletError::BadInput)), "{bad:?}");
        }
        let short = encode(&[good], 2);
        assert!(matches!(
            short,
            Err(MeshletError::Setup(SetupError::TooShort { .. }))
        ));
    }
}
