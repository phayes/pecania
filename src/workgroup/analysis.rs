use super::{PositionStamp, VertexReport};

/// One analysis face row. Read only the live range of a matching snapshot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceQuality {
    /// Oriented unit normal or zero for a negligible area vector.
    pub normal: [f32; 3],
    /// 4√3 times area divided by the sum of squared edge lengths.
    pub quality: f32,
}

impl FaceQuality {
    /// One vec4f.
    pub const BYTES: usize = 16;

    /// Decode an exact little-endian row with finite values and quality in [0, 1].
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let [x, y, z, quality] = super::report::decode_words::<4>(bytes)?.map(f32::from_bits);
        let normal = [x, y, z];
        (normal.iter().all(|v| v.is_finite()) && (0.0..=1.0).contains(&quality))
            .then_some(Self { normal, quality })
    }
}

/// One u32 per live vertex. Each set bit is a reason to pin this vertex.
/// Custom shaders can add bits starting at 16.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VertexFeatures(pub u32);

impl VertexFeatures {
    /// The vertex belongs to an open edge.
    pub const BOUNDARY: u32 = 1;
    /// Two incident faces on an edge exceed the crease angle.
    pub const CREASE: u32 = 2;
    /// At least one incident face has a zero computed normal.
    pub const UNDEFINED_NORMAL: u32 = 4;
    /// The caller supplied a nonzero lock for this vertex.
    pub const CALLER_LOCK: u32 = 8;

    /// Test for any of the specified flags.
    pub fn intersects(self, flags: u32) -> bool {
        self.0 & flags != 0
    }
}

/// One mesh's measurements and frozen motion constraints.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum AnalysisReport {
    /// Flags may be frozen through position changes on this topology.
    /// Face measurements and current flags require the exact source.
    Ready {
        source: PositionStamp,
        faces: u32,
        crease_cos: f32,
    },
    /// A range, descriptor or threshold was invalid.
    Refused,
    /// The source field was unpublished, failed or out of date.
    Stale,
    /// Discard all rows of this mesh, including any measured faces.
    Incomplete { failed: u32 },
    /// An ordinary workgroup scratch allocation failed.
    InsufficientScratch,
}

impl AnalysisReport {
    /// Number of scalar words per mesh.
    pub const WORDS: usize = 8;
    /// Size of one report slot.
    pub const BYTES: usize = Self::WORDS * 4;

    /// Compare live reports for this mesh. Also check topology revision
    /// and counts separately if the mesh may have changed.
    pub fn matches(self, positions: VertexReport) -> bool {
        matches!((self, positions), (Self::Ready { source, .. }, VertexReport::Positions(p)) if p == source)
    }

    /// Decode one exact little-endian slot.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        Self::from_words(&super::report::decode_words::<{ Self::WORDS }>(bytes)?)
    }

    /// Unwritten and malformed slots return None.
    pub fn from_words(words: &[u32]) -> Option<Self> {
        let &[
            _status,
            revision,
            vertices,
            id,
            generation,
            failed,
            faces,
            cosine,
        ] = words
        else {
            return None;
        };
        let crease_cos = f32::from_bits(cosine);
        match VertexReport::from_words(&words[..VertexReport::WORDS])? {
            VertexReport::Positions(source)
                if (-1.0..=1.0).contains(&crease_cos) && faces <= u32::MAX / 3 =>
            {
                Some(Self::Ready {
                    source,
                    faces,
                    crease_cos,
                })
            }
            _ if [revision, vertices, id, generation, faces, cosine] != [0; 6] => None,
            VertexReport::Refused => Some(Self::Refused),
            VertexReport::Stale => Some(Self::Stale),
            VertexReport::Incomplete { .. } => Some(Self::Incomplete { failed }),
            VertexReport::InsufficientScratch => Some(Self::InsufficientScratch),
            _ => None,
        }
    }
}

#[test]
fn reject_malformed_surface_data() {
    assert_eq!(AnalysisReport::from_words(&[0; 8]), None);
    assert_eq!(
        AnalysisReport::from_words(&[1, 1, 3, 4, 1, 0, 1, f32::NAN.to_bits()]),
        None
    );
    assert_eq!(AnalysisReport::from_words(&[2, 1, 3, 4, 1, 0, 1, 0]), None);
    assert_eq!(AnalysisReport::from_words(&[5, 0, 0, 1, 1, 2, 0, 0]), None);
    assert_eq!(
        AnalysisReport::from_words(&[5, 0, 0, 0, 0, 2, 0, 0]),
        Some(AnalysisReport::Incomplete { failed: 2 })
    );
    assert_eq!(FaceQuality::from_bytes(&[0; 12]), None);
    assert_eq!(FaceQuality::from_bytes(&[255; 16]), None);
}
