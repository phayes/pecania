use super::{INVALID, MeshDesc, report::decode_words};

/// One vertex of a validated mesh, as labeled by `boundary_loops`.
/// Use only live rows of a matching [BoundaryReport].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundaryLink {
    /// Interior or isolated vertex.
    OffBoundary,
    /// Mesh-local vertex IDs. `first` is the minimum ID on the loop.
    /// `next` follows the winding of the incident triangle.
    OnLoop { first: u32, next: u32 },
}

impl BoundaryLink {
    /// Number of scalar words per vertex.
    pub const WORDS: usize = 2;
    /// Size of one WESL link.
    pub const BYTES: usize = Self::WORDS * 4;

    /// Decode an exact little-endian row.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        Self::from_words(&decode_words::<{ Self::WORDS }>(bytes)?)
    }

    /// Decode one row. The caller must still check the live vertex range.
    pub fn from_words(words: &[u32]) -> Option<Self> {
        match *words {
            [INVALID, INVALID] => Some(Self::OffBoundary),
            [first, next] if first <= next && next != INVALID => Some(Self::OnLoop { first, next }),
            _ => None,
        }
    }
}

/// Result of labeling the boundaries of one validated mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BoundaryReport {
    /// At each live vertex, a link identifies its loop or records
    /// that it is off the boundary. Each loop has one start.
    Ready {
        revision: u32,
        vertices: u32,
        boundary_vertices: u32,
        loops: u32,
    },
    /// The descriptor or a binding range was invalid.
    Refused,
    /// The largest ordinary scratch shortfall in the workgroup.
    InsufficientScratch { missing_words: u32 },
}

impl BoundaryReport {
    /// Number of scalar words per mesh.
    pub const WORDS: usize = 6;
    /// Byte size of a GPU report.
    pub const BYTES: usize = Self::WORDS * 4;

    /// Check against the live descriptor for this same mesh. After GPU
    /// edits the original host layout can be stale.
    pub fn matches(self, d: &MeshDesc) -> bool {
        matches!(self, Self::Ready{revision,vertices,..} if revision==d.revision && vertices==d.vertex_count)
    }

    /// Decode one exact little-endian report.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        Self::from_words(&decode_words::<{ Self::WORDS }>(bytes)?)
    }

    /// Reject malformed and unwritten slots. Every boundary cycle
    /// contains at least three distinct vertices on a valid mesh.
    pub fn from_words(words: &[u32]) -> Option<Self> {
        match *words {
            [1, 0, revision, vertices, boundary_vertices, loops]
                if boundary_vertices <= vertices
                    && (loops == 0) == (boundary_vertices == 0)
                    && loops <= boundary_vertices / 3 =>
            {
                Some(Self::Ready {
                    revision,
                    vertices,
                    boundary_vertices,
                    loops,
                })
            }
            [2, 0, 0, 0, 0, 0] => Some(Self::Refused),
            [3, missing_words, 0, 0, 0, 0] if missing_words > 0 => {
                Some(Self::InsufficientScratch { missing_words })
            }
            _ => None,
        }
    }
}

#[test]
fn reject_unwritten_and_inconsistent_boundary_data() {
    for bad in [
        [0; 6],
        [1, 0, 1, 2, 3, 1],
        [1, 0, 0, 7, 5, 2],
        [1, 0, 0, 5, 3, 0],
        [2, 1, 0, 0, 0, 0],
        [3, 0, 0, 0, 0, 0],
    ] {
        assert_eq!(BoundaryReport::from_words(&bad), None);
    }
    assert_eq!(BoundaryReport::from_bytes(&[0; 23]), None);
    for bad in [[1, INVALID], [INVALID, 0], [5, 4]] {
        assert_eq!(BoundaryLink::from_words(&bad), None);
    }
    assert_eq!(
        BoundaryLink::from_bytes(&[255; 8]),
        Some(BoundaryLink::OffBoundary)
    );
    assert_eq!(
        BoundaryLink::from_words(&[0, 0]),
        Some(BoundaryLink::OnLoop { first: 0, next: 0 })
    );
}

#[test]
fn cpu_loops_follow_face_winding_and_skip_isolated_vertices() {
    use super::{AccessError, Batch, MeshInput};
    let triangles = [[5, 3, 4], [2, 1, 0]];
    let batch = Batch::build(&[MeshInput::new(7, &triangles)]).unwrap();
    let mesh = batch.mesh(0).unwrap();
    assert_eq!(
        mesh.boundary_loops().unwrap(),
        [vec![0, 2, 1], vec![3, 4, 5]]
    );
    assert_eq!(mesh.boundary_next(6).unwrap(), None);
    assert!(matches!(
        mesh.boundary_next(7),
        Err(AccessError::ElementOutOfRange { .. })
    ));
}
