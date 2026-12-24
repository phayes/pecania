//! Choose how to handle duplicate triangles and read GPU cleanup and connectivity reports.
use super::report::decode_words;

/// How [super::gpu::Runtime::clean_triangles] recognizes duplicates after any vertex remapping.
/// The first noncollapsed face in each matching group stays.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum RepeatedFaces {
    /// Keep duplicates. Remove only faces that repeat a vertex index.
    Keep = 0,
    /// Keep the first face in each winding direction. For example, `(a,b,c)` matches `(b,c,a)`
    /// but leaves `(a,c,b)` on the other side of a two-sided surface.
    #[default]
    SameWinding = 1,
    /// Keep only the first face with each set of three indices, in any order.
    AnyWinding = 2,
}

/// Check this status before using a pass's output buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum IndexListStatus {
    /// The pass completed and its outputs are usable.
    Ready,
    /// A buffer was too small, the input was unsupported or a required earlier pass failed.
    InvalidInput,
    /// `face` is the first input row with an out-of-range vertex index, possibly after remapping.
    VertexOutOfRange { face: u32 },
    /// A GPU search exhausted its attempts. `face` identifies the failing row when available.
    SearchLimit { face: Option<u32> },
    /// The workgroup ran out of temporary memory.
    Scratch,
}

impl IndexListStatus {
    fn decode(code: u32, bad: u32) -> Option<Self> {
        let face = (bad != u32::MAX).then_some(bad);
        match (code, face) {
            (1, None) => Some(Self::Ready),
            (2, None) => Some(Self::InvalidInput),
            (3, Some(face)) => Some(Self::VertexOutOfRange { face }),
            (4, face) => Some(Self::SearchLimit { face }),
            (5, None) => Some(Self::Scratch),
            _ => None,
        }
    }
}

/// Counts edges by how triangles share them. Use the ring only for [IndexListStatus::Ready]. All
/// counts are zero on failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EdgeReport {
    pub status: IndexListStatus,
    /// Used rows, including collapsed faces.
    pub faces: u32,
    /// Distinct edges, equal to `borders + pairs + flipped + crowded`.
    pub edges: u32,
    /// Edges used by just one face.
    pub borders: u32,
    /// Edges shared by two faces that traverse the edge in opposite directions (consistent
    /// winding).
    pub pairs: u32,
    /// Edges shared by two faces that traverse the edge in the same direction (inconsistent
    /// winding).
    pub flipped: u32,
    /// Edges shared by at least three faces.
    pub crowded: u32,
}

impl EdgeReport {
    pub const BYTES: usize = 32;

    /// Reads a little-endian report. Returns `None` for blank or inconsistent data.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let [code, faces, edges, borders, pairs, flipped, crowded, bad] = decode_words(bytes)?;
        let status = IndexListStatus::decode(code, bad)?;
        let sum = [borders, pairs, flipped, crowded]
            .into_iter()
            .try_fold(0u32, u32::checked_add)?;
        let empty = faces == 0 && edges == 0;
        // Each triangle supplies at most three corners. A crowded edge needs at least three.
        let [one, two, more] = [borders, pairs + flipped, crowded].map(u64::from);
        let places = one + 2 * two + 3 * more;
        let excess = places > 3 * u64::from(faces);
        if sum != edges || excess || (status != IndexListStatus::Ready && !empty) {
            return None;
        }
        Some(Self {
            status,
            faces,
            edges,
            borders,
            pairs,
            flipped,
            crowded,
        })
    }

    /// Returns true after a successful pass if every edge has exactly two faces that traverse it
    /// in opposite directions. This includes meshes with no edges. The check ignores collapsed
    /// faces and cannot detect intersecting surfaces or pieces touching at a single vertex.
    pub fn is_closed(&self) -> bool {
        self.status == IndexListStatus::Ready && self.pairs == self.edges
    }
}

/// Counts the entries in the per-vertex corner lists. Use the lists only for
/// [IndexListStatus::Ready].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CornerReport {
    pub status: IndexListStatus,
    /// Three per used row, including rows that repeat a vertex. Zero on failure.
    pub corners: u32,
}

impl CornerReport {
    pub const BYTES: usize = 16;

    /// Reads a little-endian report. Returns `None` for blank or inconsistent data.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let [code, corners, bad, 0] = decode_words(bytes)? else {
            return None;
        };
        let status = IndexListStatus::decode(code, bad)?;
        let live = status == IndexListStatus::Ready && corners.is_multiple_of(3);
        (live || corners == 0).then_some(Self { status, corners })
    }
}

/// Counts groups of faces connected by shared edges. Use the labels and lowest face indices only
/// for [IndexListStatus::Ready].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PieceReport {
    pub status: IndexListStatus,
    /// Number of groups, or zero if labeling failed.
    pub pieces: u32,
}

impl PieceReport {
    pub const BYTES: usize = 16;

    /// Reads a little-endian report. Returns `None` for blank or inconsistent data.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let [code, faces, pieces, 0] = decode_words(bytes)? else {
            return None;
        };
        let status = IndexListStatus::decode(code, u32::MAX)?;
        let live = status == IndexListStatus::Ready && pieces <= faces;
        (live || pieces == 0).then_some(Self { status, pieces })
    }
}

/// Reports how many triangles [super::gpu::EdgeRingPass::orient_triangles] flipped and where
/// neighbors may still disagree. Use the triangles and flip flags only for
/// [IndexListStatus::Ready].
/// On failure, all counts are zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrientReport {
    pub status: IndexListStatus,
    /// Number of occupied input rows, including triangles with repeated vertex indices.
    pub faces: u32,
    /// Number of pieces connected across edges shared by exactly two triangles. Each isolated
    /// triangle or triangle with a repeated index counts as one piece. This count can exceed
    /// [PieceReport::pieces] because that report also connects triangles across crowded edges.
    pub pieces: u32,
    /// Number of triangles whose second and third vertex indices swapped places.
    pub flipped: u32,
    /// Number of pieces where no set of flips can make all neighbors agree. The pass leaves
    /// these pieces unchanged. A Möbius strip is one example.
    pub twisted: u32,
    /// Number of edges shared by three or more triangles. The pass ignores these edges.
    pub crowded: u32,
}

impl OrientReport {
    pub const BYTES: usize = 32;

    /// Decodes one 32-byte little-endian report. Returns `None` for the wrong length, an unwritten
    /// or unknown status, nonzero padding or counts that fail the consistency checks.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let [code, faces, pieces, flipped, twisted, crowded, 0, 0] = decode_words(bytes)? else {
            return None;
        };
        let status = IndexListStatus::decode(code, u32::MAX)?;
        let counts = [faces, pieces, flipped, twisted, crowded];
        // Each piece flips at most half its triangles. Each triangle contributes up to three
        // edges, and each crowded edge uses at least three of those contributions.
        let fits = pieces <= faces
            && twisted <= pieces
            && flipped <= faces / 2
            && crowded <= faces
            && (faces == 0) == (pieces == 0);
        if !fits || (status != IndexListStatus::Ready && counts != [0; 5]) {
            return None;
        }
        Some(Self {
            status,
            faces,
            pieces,
            flipped,
            twisted,
            crowded,
        })
    }

    /// Returns `true` if the pass succeeded with no twisted pieces or crowded edges.
    /// Neighbors then list their shared edge in opposite directions. The mesh may still
    /// have open boundaries or face inward.
    pub fn is_consistent(&self) -> bool {
        self.status == IndexListStatus::Ready && self.twisted == 0 && self.crowded == 0
    }
}

/// Counts triangles kept and removed. Use the cleaned list and source rows only for
/// [IndexListStatus::Ready]. All counts are zero on failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CleanReport {
    pub status: IndexListStatus,
    /// Used input rows, equal to `kept + collapsed + repeated`.
    pub faces: u32,
    /// Rows at the start of `cleaned` that contain triangles.
    pub kept: u32,
    /// Faces that repeat a vertex index after any remapping.
    pub collapsed: u32,
    /// Faces that match an earlier face under the selected duplicate policy.
    pub repeated: u32,
}

impl CleanReport {
    pub const BYTES: usize = 32;

    /// Reads a little-endian report. Returns `None` for blank or inconsistent data.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let [code, faces, kept, collapsed, repeated, bad, 0, 0] = decode_words(bytes)? else {
            return None;
        };
        let status = IndexListStatus::decode(code, bad)?;
        let sum = kept.checked_add(collapsed)?.checked_add(repeated)?;
        if sum != faces || (status != IndexListStatus::Ready && faces != 0) {
            return None;
        }
        Some(Self {
            status,
            faces,
            kept,
            collapsed,
            repeated,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use IndexListStatus::{InvalidInput, Ready, SearchLimit, VertexOutOfRange};

    const NONE: u32 = u32::MAX;

    fn bytes<const N: usize>(words: [u32; N]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    #[test]
    fn reports_decode_every_field() {
        let edges = EdgeReport::from_bytes(&bytes([1, 10, 14, 2, 5, 3, 4, NONE])).unwrap();
        let expected = EdgeReport {
            status: Ready,
            faces: 10,
            edges: 14,
            borders: 2,
            pairs: 5,
            flipped: 3,
            crowded: 4,
        };
        assert_eq!(edges, expected);
        assert!(!edges.is_closed());
        let closed = EdgeReport::from_bytes(&bytes([1, 4, 6, 0, 6, 0, 0, NONE])).unwrap();
        assert!(closed.is_closed());

        let clean = CleanReport::from_bytes(&bytes([1, 10, 6, 3, 1, NONE, 0, 0])).unwrap();
        let expected = CleanReport {
            status: Ready,
            faces: 10,
            kept: 6,
            collapsed: 3,
            repeated: 1,
        };
        assert_eq!(clean, expected);
        let failed = CleanReport::from_bytes(&bytes([4, 0, 0, 0, 0, 8, 0, 0])).unwrap();
        assert_eq!(failed.status, SearchLimit { face: Some(8) });

        let corners = CornerReport::from_bytes(&bytes([3, 0, 7, 0])).unwrap();
        assert_eq!(corners.status, VertexOutOfRange { face: 7 });
        let pieces = PieceReport::from_bytes(&bytes([1, 5, 2, 0])).unwrap();
        assert_eq!((pieces.status, pieces.pieces), (Ready, 2));
        let pieces = PieceReport::from_bytes(&bytes([2, 5, 0, 0])).unwrap();
        assert_eq!(pieces.status, InvalidInput);

        let orient = OrientReport::from_bytes(&bytes([1, 10, 6, 5, 3, 2, 0, 0])).unwrap();
        let expected = OrientReport {
            status: Ready,
            faces: 10,
            pieces: 6,
            flipped: 5,
            twisted: 3,
            crowded: 2,
        };
        assert_eq!(orient, expected);
        for (words, consistent) in [
            ([1, 10, 6, 5, 0, 0, 0, 0], true),
            ([1, 10, 6, 5, 1, 0, 0, 0], false),
            ([1, 10, 6, 5, 0, 1, 0, 0], false),
            ([2, 0, 0, 0, 0, 0, 0, 0], false),
        ] {
            let report = OrientReport::from_bytes(&bytes(words)).unwrap();
            assert_eq!(report.is_consistent(), consistent, "{words:?}");
        }
    }

    #[test]
    fn unwritten_and_inconsistent_reports_are_refused() {
        // Reject blank reports, impossible edge totals, counts on failure and vertex errors
        // without a face index.
        for words in [
            [0; 8],
            [1, 10, 14, 2, 5, 3, 3, NONE],
            [1, 9, 14, 2, 5, 3, 4, NONE],
            [1, 0, 1, 0, 1, 0, 0, NONE],
            [2, 10, 14, 2, 5, 3, 4, NONE],
            [3, 0, 0, 0, 0, 0, 0, NONE],
        ] {
            assert_eq!(EdgeReport::from_bytes(&bytes(words)), None);
        }
        for words in [
            [0; 8],
            [1, 10, 6, 3, 2, NONE, 0, 0],
            [5, 10, 6, 3, 1, NONE, 0, 0],
        ] {
            assert_eq!(CleanReport::from_bytes(&bytes(words)), None);
        }
        for words in [[0; 4], [1, 4, NONE, 0], [2, 3, NONE, 0]] {
            assert_eq!(CornerReport::from_bytes(&bytes(words)), None);
        }
        for words in [[0; 4], [1, 5, 6, 0], [4, 5, 1, 0]] {
            assert_eq!(PieceReport::from_bytes(&bytes(words)), None);
        }
        // Reject unwritten reports, impossible count combinations, nonzero counts on failure and
        // nonzero padding.
        for words in [
            [0; 8],
            [1, 10, 2, 0, 0, 11, 0, 0],
            [1, 10, 0, 0, 0, 0, 0, 0],
            [1, 10, 11, 0, 0, 0, 0, 0],
            [1, 10, 2, 0, 3, 0, 0, 0],
            [1, 10, 2, 6, 0, 0, 0, 0],
            [4, 10, 2, 0, 0, 0, 0, 0],
            [1, 10, 2, 0, 0, 0, 0, 1],
        ] {
            assert_eq!(OrientReport::from_bytes(&bytes(words)), None);
        }
    }
}
