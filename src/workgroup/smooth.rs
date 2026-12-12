/// One successful publication of a position field on one mesh.
/// Compare stamps only for the same mesh in the same batch. Topology can
/// stay fixed while positions change.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PositionStamp {
    /// Topology revision when the positions were written.
    pub revision: u32,
    /// Live rows at the mesh's vertex base.
    pub vertices: u32,
    /// Identity of the position buffer.
    pub id: u32,
    /// Successful writes to that buffer for this mesh.
    pub generation: u32,
}

/// Status of one mesh's position or normal field. On failure discard
/// the entire field for this mesh, even if some rows were written.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum VertexReport {
    /// A position buffer is attached but no writer has run.
    Unpublished,
    /// All live positions are ready.
    Positions(PositionStamp),
    /// All live normals are ready for this position stamp.
    Normals(PositionStamp),
    /// Descriptor, binding range, field ID or factor failed preflight.
    Refused,
    /// Source positions were unavailable or stale for this topology.
    Stale,
    /// Frozen feature locks were unavailable or no longer fit this topology.
    StaleFeatures,
    /// Some rows failed, for example because of a fan walk limit.
    Incomplete { failed: u32 },
    /// A workgroup scratch allocation failed.
    InsufficientScratch,
    /// The generation would wrap. Use a new position field.
    Exhausted,
}

impl VertexReport {
    /// Six scalar words per mesh.
    pub const WORDS: usize = 6;
    /// Bytes per report.
    pub const BYTES: usize = Self::WORDS * 4;

    /// Compare the latest position and normal reports for this mesh.
    /// Also check the live topology if it may have changed.
    pub fn normals_match(self, normals: Self) -> bool {
        matches!((self, normals), (Self::Positions(p), Self::Normals(n)) if p == n)
    }

    /// Decode one complete little-endian slot.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        Self::from_words(&super::report::decode_words::<{ Self::WORDS }>(bytes)?)
    }

    /// Unwritten and malformed slots return None. A failed position
    /// write retains the field ID and counter for the next writer.
    pub fn from_words(words: &[u32]) -> Option<Self> {
        let &[status, revision, vertices, id, generation, failed] = words else {
            return None;
        };
        if id == 0 && generation != 0 {
            return None;
        }
        match status {
            0 if id != 0 && revision == 0 && vertices == 0 && generation == 0 && failed == 0 => {
                Some(Self::Unpublished)
            }
            1 | 2 if generation != 0 && failed == 0 => {
                let stamp = PositionStamp {
                    revision,
                    vertices,
                    id,
                    generation,
                };
                Some(if status == 1 {
                    Self::Positions(stamp)
                } else {
                    Self::Normals(stamp)
                })
            }
            _ if revision != 0 || vertices != 0 => None,
            5 if failed != 0 => Some(Self::Incomplete { failed }),
            _ if failed != 0 => None,
            3 => Some(Self::Refused),
            4 => Some(Self::Stale),
            6 => Some(Self::InsufficientScratch),
            7 if generation == u32::MAX => Some(Self::Exhausted),
            8 if id != 0 => Some(Self::StaleFeatures),
            _ => None,
        }
    }
}

#[test]
fn stamp_requires_the_same_buffer_version_and_topology() {
    assert_eq!(
        VertexReport::from_words(&[0, 0, 0, 5, 0, 0]),
        Some(VertexReport::Unpublished)
    );
    let positions = VertexReport::from_words(&[1, 0, 4, 1, 2, 0]).unwrap();
    let n = [2u32, 0, 4, 1, 2, 0];
    let normal =
        VertexReport::from_bytes(&n.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>())
            .unwrap();
    assert!(positions.normals_match(normal));
    assert!(!positions.normals_match(positions));
    for i in 1..5 {
        let mut other = n;
        other[i] += 1;
        assert!(!positions.normals_match(VertexReport::from_words(&other).unwrap()));
    }
    for invalid in [
        [0; 6],
        [1, 0, 0, 0, 1, 0],
        [1, 0, 0, 1, 0, 0],
        [2, 0, 0, 1, 1, 1],
        [3, 1, 0, 0, 0, 0],
        [4, 0, 0, 1, 1, 1],
        [5, 0, 0, 0, 0, 0],
        [7, 0, 0, 1, 1, 0],
    ] {
        assert_eq!(VertexReport::from_words(&invalid), None);
    }
    assert_eq!(VertexReport::from_bytes(&[0; 23]), None);
}
