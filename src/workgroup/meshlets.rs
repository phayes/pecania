//! Settings and results for [`super::gpu::Runtime::build_meshlets`].
use super::report::decode_words;

/// How large meshlets may be, and when one may end early.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshletOptions {
    /// Most vertices in a meshlet, from 3 to 256.
    pub max_vertices: u32,
    /// Most triangles in a meshlet, from 1 to 256.
    pub max_triangles: u32,
    /// A meshlet with this many triangles may end instead of continuing with a
    /// distant piece of the surface. From 1 to `max_triangles`. A larger value
    /// makes fewer meshlets, but some cover a wider area.
    pub min_triangles: u32,
    /// How distant such a piece must be, as a multiple of the usual radius of a
    /// meshlet. Finite and not negative. Zero never ends a meshlet early.
    pub split_distance: f32,
}

impl Default for MeshletOptions {
    /// Up to 128 vertices and 128 triangles.
    fn default() -> Self {
        Self {
            max_vertices: 128,
            max_triangles: 128,
            min_triangles: 42,
            split_distance: 2.,
        }
    }
}

impl MeshletOptions {
    pub(super) fn valid(&self) -> bool {
        (3..=256).contains(&self.max_vertices)
            && (1..=256).contains(&self.max_triangles)
            && (1..=self.max_triangles).contains(&self.min_triangles)
            && self.split_distance >= 0.
            && self.split_distance.is_finite()
    }

    /// The most meshlets that a run of triangles can produce. A meshlet only ends
    /// once it is nearly full, or has `min_triangles`.
    pub(super) fn most_meshlets(&self, triangles: u32) -> u32 {
        let fewest = self.min_triangles.min(self.max_vertices / 3).max(1);
        triangles.div_ceil(fewest)
    }
}

/// One meshlet, as stored in the output buffer.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "workgroup-gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Meshlet {
    /// First entry of its vertex list. Each entry is a vertex number in the mesh.
    pub first_vertex: u32,
    /// Length of its vertex list.
    pub vertex_count: u32,
    /// First of its packed triangles. Each is one word that holds three positions
    /// in the vertex list, 8 bits each, lowest first.
    pub first_triangle: u32,
    /// Number of triangles.
    pub triangle_count: u32,
    /// The group it is simplified with, or `u32::MAX` for none.
    pub group: u32,
    /// The group of finer meshlets it was made from, or `u32::MAX` for none.
    pub source: u32,
}

/// Where a meshlet is and which way it faces, as stored in the output buffer.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "workgroup-gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct MeshletBounds {
    /// Center of a sphere around the meshlet, then its radius.
    pub sphere: [f32; 4],
    /// Middle direction of the triangle normals, then a cutoff. With `d` the
    /// vector from the camera to the sphere's center, the whole meshlet faces away
    /// when `dot(d, direction) > cutoff * length(d) + radius`. A cutoff of 1 means
    /// that the test never helps. If `d` can be shorter than about 1e-19, compute
    /// its length in f64, because the squares are too small for f32.
    pub cone: [f32; 4],
    /// Lowest corner of a box around the meshlet. The fourth value is unused.
    pub low: [f32; 4],
    /// Highest corner of that box. The fourth value is unused.
    pub high: [f32; 4],
}

/// Whether a build succeeded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MeshletStatus {
    /// Every triangle is in a meshlet.
    Built,
    /// An index was out of range, or a position was not finite or exceeded 2³⁰ in
    /// magnitude.
    BadInput,
    /// A buffer was too small.
    Resource,
}

/// The outcome of a build. A refused build has no meshlets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshletReport {
    /// Whether the build succeeded.
    pub status: MeshletStatus,
    /// Number of meshlets.
    pub meshlets: u32,
    /// Total length of the vertex lists.
    pub vertices: u32,
    /// Number of triangles.
    pub triangles: u32,
}

impl MeshletReport {
    /// Size of one report in the output buffer.
    pub const BYTES: usize = 16;

    /// Decodes one little-endian report. Returns `None` for a report that was
    /// never written or is inconsistent.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let [status, meshlets, vertices, triangles] = decode_words(bytes)?;
        let status = match status {
            2 => MeshletStatus::Built,
            3 => MeshletStatus::BadInput,
            4 => MeshletStatus::Resource,
            _ => return None,
        };
        let empty = meshlets == 0 && vertices == 0 && triangles == 0;
        // Every meshlet has a vertex, every triangle adds at most three, and
        // neither count can exceed 256 in one meshlet.
        let most = 256 * u64::from(meshlets);
        let full = meshlets != 0
            && meshlets <= vertices.min(triangles)
            && u64::from(vertices) <= most.min(3 * u64::from(triangles))
            && u64::from(triangles) <= most;
        (empty || (full && status == MeshletStatus::Built)).then_some(Self {
            status,
            meshlets,
            vertices,
            triangles,
        })
    }
}

#[test]
fn meshlet_reports_reject_unwritten_and_inconsistent_rows() {
    let read =
        |words: [u32; 4]| MeshletReport::from_bytes(words.map(u32::to_le_bytes).as_flattened());
    let built = read([2, 3, 90, 200]).unwrap();
    assert_eq!(built.status, MeshletStatus::Built);
    assert_eq!(
        (built.meshlets, built.vertices, built.triangles),
        (3, 90, 200)
    );
    assert_eq!(read([2, 0, 0, 0]).unwrap().status, MeshletStatus::Built);
    assert_eq!(read([3, 0, 0, 0]).unwrap().status, MeshletStatus::BadInput);
    for bad in [
        [0; 4],
        [1, 0, 0, 0],
        [5, 0, 0, 0],
        [3, 3, 90, 200],
        [2, 3, 90, 2],
        [2, 0, 0, 7],
        [2, 1, 4, 1],
        [2, 2, 1, 2],
        [2, 1, 3, 257],
        [2, 1, 257, 200],
    ] {
        assert!(read(bad).is_none(), "{bad:?}");
    }
}

#[test]
fn meshlet_options_check_their_ranges() {
    let good = MeshletOptions::default();
    assert!(good.valid());
    let largest = MeshletOptions {
        max_vertices: 256,
        max_triangles: 256,
        min_triangles: 256,
        ..good
    };
    assert!(largest.valid());
    // Few vertices can fill a meshlet before it has `min_triangles`.
    assert_eq!(largest.most_meshlets(86), 2);
    for bad in [
        MeshletOptions {
            max_vertices: 2,
            ..good
        },
        MeshletOptions {
            max_vertices: 257,
            ..good
        },
        MeshletOptions {
            max_triangles: 257,
            ..good
        },
        MeshletOptions {
            min_triangles: 0,
            ..good
        },
        MeshletOptions {
            min_triangles: 129,
            ..good
        },
        MeshletOptions {
            split_distance: -1.,
            ..good
        },
        MeshletOptions {
            split_distance: f32::NAN,
            ..good
        },
    ] {
        assert!(!bad.valid(), "{bad:?}");
    }
    // 128 / 3 vertices allow 42 triangles without a shared vertex.
    assert_eq!(good.most_meshlets(85), 3);
    assert_eq!(good.most_meshlets(0), 0);
}
