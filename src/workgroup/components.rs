//! Connected vertex components and regions of adjacent faces.
use super::{AccessError, MeshDesc, report::decode_words};

/// Labels for one validated CPU mesh.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Components {
    labels: Vec<u32>,
    count: u32,
}

impl Components {
    /// One entry per live vertex or face according to the query. Each
    /// label is the smallest local ID in that set. Labels can have gaps.
    pub fn labels(&self) -> &[u32] {
        &self.labels
    }

    /// Number of distinct labels, including isolated elements.
    pub fn count(&self) -> u32 {
        self.count
    }

    pub(super) fn from_edges(
        vertices: u32,
        edges: impl IntoIterator<Item = [u32; 2]>,
    ) -> Result<Self, AccessError> {
        fn root(labels: &mut [u32], mut v: u32) -> u32 {
            while labels[v as usize] != v {
                let parent = labels[v as usize];
                let next = labels[parent as usize];
                labels[v as usize] = next;
                v = next;
            }
            v
        }
        let mut labels = Vec::new();
        labels
            .try_reserve_exact(vertices as usize)
            .map_err(|_| AccessError::Allocation)?;
        labels.extend(0..vertices);
        let mut count = vertices;
        for [a, b] in edges {
            let x = root(&mut labels, a);
            let y = root(&mut labels, b);
            if x != y {
                labels[x.max(y) as usize] = x.min(y);
                count -= 1;
            }
        }
        // Parents never exceed their vertex ID. Lower IDs already
        // have their final label when we reach a child.
        for v in 0..labels.len() {
            labels[v] = labels[labels[v] as usize];
        }
        Ok(Self { labels, count })
    }
}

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
fn labels_use_the_smallest_live_vertex_and_include_isolated_vertices() {
    use super::{Batch, MeshInput};
    let triangles = [[8, 7, 6], [6, 7, 1], [4, 3, 5]];
    let batch = Batch::build(&[MeshInput::new(9, &triangles), MeshInput::new(0, &[])]).unwrap();
    let mesh = batch.mesh(0).unwrap();
    let parts = mesh.connected_components().unwrap();
    assert_eq!(parts.labels(), &[0, 1, 2, 3, 3, 3, 1, 1, 1]);
    assert_eq!(parts.count(), 4);
    let empty = batch.mesh(1).unwrap().connected_components().unwrap();
    assert_eq!(empty.count(), 0);
    assert!(empty.labels().is_empty());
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
