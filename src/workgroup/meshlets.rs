//! Build limits, output layout and report for [`super::gpu::Runtime::build_meshlets`].
use super::report::decode_words;

/// Limits on meshlet size and when to split distant pieces of a surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshletOptions {
    /// Maximum vertex entries per meshlet, from 3 to 256.
    pub max_vertices: u32,
    /// Maximum triangles per meshlet, from 1 to 256.
    pub max_triangles: u32,
    /// Earliest triangle count for a distance-based split, from 1 to `max_triangles`. A higher
    /// value can produce fewer, wider meshlets. The vertex limit can still close a smaller
    /// meshlet.
    pub min_triangles: u32,
    /// Start a new meshlet beyond this many estimated meshlet radii when no triangle shares a
    /// vertex. Use a finite, nonnegative value. Zero disables distance-based splits.
    pub split_distance: f32,
}

impl Default for MeshletOptions {
    /// Allows 128 vertices and 128 triangles. Distance-based splits start at 42 triangles with
    /// a threshold of two estimated meshlet radii.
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

    /// Returns an upper bound on meshlet count for one chunk. Even with no shared vertices,
    /// each triangle consumes at most three vertex slots.
    pub(super) fn most_meshlets(&self, triangles: u32) -> u32 {
        let fewest = self.min_triangles.min(self.max_vertices / 3).max(1);
        triangles.div_ceil(fewest)
    }
}

/// One meshlet's list ranges and links to groups in the level-of-detail hierarchy.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "workgroup-gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Meshlet {
    /// Offset in u32 entries into the vertex buffer of meshlet lists. Each entry indexes the
    /// original mesh.
    pub first_vertex: u32,
    /// Length of its vertex list.
    pub vertex_count: u32,
    /// Offset in u32 words into the packed triangle buffer. Read the low three bytes of each
    /// word in order as indices into this meshlet's vertex list. For example, `0x00020100` uses
    /// entries 0, 1 and 2.
    pub first_triangle: u32,
    /// Number of triangles.
    pub triangle_count: u32,
    /// Index of the group that simplifies this meshlet with its neighbors, or `u32::MAX` for
    /// none.
    pub group: u32,
    /// Index of the finer group that produced this meshlet, or `u32::MAX` for an original
    /// meshlet.
    pub source: u32,
}

/// A meshlet's surface area and bounds. Use the bounds to skip meshlets outside the view
/// or facing away from the camera.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "workgroup-gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct MeshletBounds {
    /// Center of a sphere around the meshlet, then its radius.
    pub sphere: [f32; 4],
    /// Cone axis in the first three components and cutoff in the fourth. Let `d` point from the
    /// camera to the sphere center. With counterclockwise front faces, skip the meshlet when
    /// `dot(d, axis) > cutoff * length(d) + radius`. A cutoff of 1 disables this test. Compute
    /// the length in f64 if it can be below about 1e-19, since squaring can underflow in f32.
    pub cone: [f32; 4],
    /// Smallest x, y and z coordinates among the meshlet's vertices.
    pub low: [f32; 3],
    /// Sum of the triangle areas in square mesh units. The GPU may round areas below
    /// about 1e-38 to zero.
    pub area: f32,
    /// Componentwise maximum of the vertex positions. The fourth value is unused.
    pub high: [f32; 4],
}

/// Whether a build succeeded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MeshletStatus {
    /// Every triangle is in a meshlet.
    Built,
    /// An index was out of range or a position component was nonfinite or exceeded 2³⁰ in
    /// magnitude.
    BadInput,
    /// The build lacked space in a buffer or workgroup scratch.
    Resource,
}

/// The outcome of a build. A refused build has no meshlets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshletReport {
    /// Whether the build succeeded.
    pub status: MeshletStatus,
    /// Number of meshlets.
    pub meshlets: u32,
    /// Total vertex list entries. A vertex shared by two meshlets counts twice.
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
    // A low vertex limit can close a meshlet before it reaches `min_triangles`.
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
    // With 128 slots, 42 triangles fit even if each uses three new vertices.
    assert_eq!(good.most_meshlets(85), 3);
    assert_eq!(good.most_meshlets(0), 0);
}
