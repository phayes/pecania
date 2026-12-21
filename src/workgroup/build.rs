use super::{Counts, INVALID};

/// Input failure reported before constructing any live rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BuildFailure {
    /// Invalid descriptor or insufficient claim/edit storage.
    Layout,
    /// The destination already has live rows.
    Occupied,
    /// Missing count or index rows.
    Input,
    /// First face with an out-of-range corner.
    Index { face: u32 },
    /// First face containing a vertex more than once.
    RepeatedCorner { face: u32 },
    /// Lowest face participating in a duplicated directed edge.
    DuplicateSide { face: u32 },
    /// Lowest vertex with multiple fans.
    VertexFan { vertex: u32 },
    /// Insufficient ordinary Nibe workgroup scratch.
    Scratch { missing_words: u32 },
}

/// One result of `pecania::kernels::mesh::build`. Only [Self::Built] means that
/// this attempt published a mesh. Other outcomes leave topology unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BuildReport {
    /// A valid topology, which may be empty.
    Built { counts: Counts, revision: u32 },
    /// Vertex and face requirements come from the input count row.
    /// Until the side scan finishes, edges is only a lower bound (possibly
    /// zero). For a conservative bound allow three edges per face.
    /// An exact edge count can still precede a vertex fan failure.
    /// Check the result again after growing the destination.
    Capacity { required: Counts, edges_exact: bool },
    /// The destination, input or workgroup configuration was unsuitable.
    Refused(BuildFailure),
}

impl BuildReport {
    /// Number of u32 words in each report.
    pub const WORDS: usize = 6;
    /// Number of bytes in each report.
    pub const BYTES: usize = Self::WORDS * 4;

    /// Decode one little-endian mapped slot.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        Self::from_words(&super::report::decode_words::<{ Self::WORDS }>(bytes)?)
    }

    /// Decode one freshly written slot. As with other reports, an old
    /// well-formed result cannot be distinguished from a new one.
    pub fn from_words(words: &[u32]) -> Option<Self> {
        let [status, detail, revision, vertices, edges, faces] = *words else {
            return None;
        };
        let counts = Counts {
            vertices,
            edges,
            faces,
        };
        if status == 1 && detail == 0 {
            let sides = 3 * u64::from(faces);
            let e = u64::from(edges);
            if sides > 2 * e || e > sides || (faces != 0 && vertices < 3) {
                return None;
            }
            return Some(Self::Built { counts, revision });
        }
        if status == 5 && detail <= 1 && revision == 0 {
            return Some(Self::Capacity {
                required: counts,
                edges_exact: detail == 1,
            });
        }
        if revision != 0 || counts != Counts::default() {
            return None;
        }
        let reason = match (status, detail) {
            (2, 0) => BuildFailure::Layout,
            (3, 0) => BuildFailure::Occupied,
            (4, 0) => BuildFailure::Input,
            (6, face) if face != INVALID => BuildFailure::Index { face },
            (7, face) if face != INVALID => BuildFailure::RepeatedCorner { face },
            (8, face) if face != INVALID => BuildFailure::DuplicateSide { face },
            (9, vertex) if vertex != INVALID => BuildFailure::VertexFan { vertex },
            (10, missing_words @ 1..) => BuildFailure::Scratch { missing_words },
            _ => return None,
        };
        Some(Self::Refused(reason))
    }
}
