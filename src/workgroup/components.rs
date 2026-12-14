//! Connected vertex components and regions of adjacent faces.
use super::{MeshDesc, report::decode_words};

/// One result of labeling the connected components of a validated mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ComponentReport {
    /// All live vertices have their final mesh-local labels.
    Ready {
        revision: u32,
        vertices: u32,
        /// Includes each isolated vertex as its own component.
        components: u32,
        /// Number of contraction rounds that merged at least two sets.
        rounds: u32,
    },
    /// Bad descriptor or binding range.
    Refused,
    /// Largest ordinary scratch shortfall in the workgroup.
    InsufficientScratch { missing_words: u32 },
}

impl ComponentReport {
    /// Number of scalar words per mesh.
    pub const WORDS: usize = 6;
    /// Byte size of a GPU report.
    pub const BYTES: usize = Self::WORDS * 4;

    /// Check the live descriptor of the same mesh in the same allocation.
    pub fn matches(self, d: &MeshDesc) -> bool {
        matches!(self, Self::Ready { revision, vertices, .. }
            if revision == d.revision && vertices == d.vertex_count)
    }

    /// Decode one exact little-endian report.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        Self::from_words(&decode_words::<{ Self::WORDS }>(bytes)?)
    }

    /// Reject malformed or unwritten slots. A component with edges
    /// includes at least one triangle in a valid mesh. An invalid input
    /// can produce undecodable slots. Check topology before labeling.
    pub fn from_words(words: &[u32]) -> Option<Self> {
        match *words {
            [1, 0, revision, vertices, components, rounds]
                if (vertices == components && rounds == 0)
                    || (components > 0
                        && components < vertices
                        && vertices - components >= 2
                        && rounds > 0
                        // All other components need at least one vertex each.
                        && rounds <= (vertices - components + 1).ilog2()) =>
            {
                Some(Self::Ready {
                    revision,
                    vertices,
                    components,
                    rounds,
                })
            }
            [2, 0, 0, 0, 0, 0] => Some(Self::Refused),
            [3, missing_words, 0, 0, 0, 0] if missing_words != 0 => {
                Some(Self::InsufficientScratch { missing_words })
            }
            _ => None,
        }
    }
}

#[test]
fn reject_bad_component_reports() {
    for bad in [
        [0; 6],
        [1, 1, 0, 3, 1, 1],
        [1, 0, 0, 0, 1, 1],
        [1, 0, 0, 1, 0, 0],
        [1, 0, 0, 4, 5, 1],
        [1, 0, 0, 3, 3, 1],
        [1, 0, 0, 5, 4, 1],
        [1, 0, 0, 5, 2, 0],
        [1, 0, 0, 7, 1, 3],
        [1, 0, 0, 64, 62, 6],
        [3, 0, 0, 0, 0, 0],
    ] {
        assert_eq!(ComponentReport::from_words(&bad), None);
    }
    assert_eq!(ComponentReport::from_bytes(&[0; 25]), None);
    assert!(matches!(
        ComponentReport::from_words(&[1, 0, 9, 3, 1, 1]),
        Some(ComponentReport::Ready { revision: 9, .. })
    ));
}

/// Labels for one mesh's face adjacency graph. A changed barrier mask
/// invalidates the labels even if the topology revision still matches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RegionReport {
    Ready {
        revision: u32,
        faces: u32,
        regions: u32,
        rounds: u32,
    },
    Refused,
    InsufficientScratch {
        missing_words: u32,
    },
}

impl RegionReport {
    pub const BYTES: usize = 24;

    /// Also keep the same allocation, mesh and barrier mask.
    pub fn matches(self, d: &MeshDesc) -> bool {
        matches!(self, Self::Ready {revision, faces, ..}
            if revision == d.revision && faces == d.face_count)
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        match decode_words::<6>(bytes)? {
            [1, 0, revision, faces, regions, rounds]
                if (faces == regions && rounds == 0)
                    || (regions > 0
                        && regions < faces
                        && rounds > 0
                        && rounds <= (faces - regions + 1).ilog2()) =>
            {
                Some(Self::Ready {
                    revision,
                    faces,
                    regions,
                    rounds,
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
