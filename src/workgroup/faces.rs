use super::BatchLayout;

/// One row of the `pecania::kernels::mesh::faces` geometry output.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceGeometry {
    /// Average of the three vertex positions.
    pub centroid: [f32; 3],
    /// Unsigned triangle area.
    pub area: f32,
    /// Oriented unit normal, or zero for a degenerate or very small triangle.
    pub normal: [f32; 3],
}

impl FaceGeometry {
    /// Two vec4f rows, including a final padding word of zero.
    pub const BYTES: usize = 32;
    /// Output storage at face capacity, including padding and at least one row.
    pub fn buffer_bytes(layout: &BatchLayout) -> u64 {
        u64::from(layout.sizes().rows.faces.max(1)) * Self::BYTES as u64
    }
    /// Decode a live row from mapped little-endian bytes. Requires a ready
    /// [FaceReport]. Spare output can still contain a previous execution.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let [x, y, z, area, nx, ny, nz, pad] = super::report::decode_words::<8>(bytes)?;
        (pad == 0).then(|| Self {
            centroid: [x, y, z].map(f32::from_bits),
            area: f32::from_bits(area),
            normal: [nx, ny, nz].map(f32::from_bits),
        })
    }
}

/// Range check for one mesh after querying faces. Assumes valid topology
/// and positions. Geometry-only changes have no effect on the revision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum FaceReport {
    /// Use the first `faces` rows starting at the mesh's face base.
    Ready { revision: u32, faces: u32 },
    /// Bad descriptor or insufficient position or output rows.
    Refused,
}

impl FaceReport {
    /// Words in one report, separate from the geometry output.
    pub const WORDS: usize = 4;
    /// Bytes per mesh report.
    pub const BYTES: usize = Self::WORDS * 4;
    /// Decode one complete slot from mapped little-endian bytes.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        Self::from_words(&super::report::decode_words::<{ Self::WORDS }>(bytes)?)
    }
    /// Unwritten and malformed slots return None.
    pub fn from_words(words: &[u32]) -> Option<Self> {
        match *words {
            [1, revision, faces, 0] if faces <= u32::MAX / 3 => {
                Some(Self::Ready { revision, faces })
            }
            [2, 0, 0, 0] => Some(Self::Refused),
            _ => None,
        }
    }
}

#[test]
fn face_reports_and_rows_are_distinct_and_exact_length() {
    assert_eq!(FaceReport::from_words(&[0; 4]), None);
    assert_eq!(FaceReport::from_words(&[1, 1, u32::MAX, 0]), None);
    assert_eq!(FaceReport::from_words(&[2, 1, 0, 0]), None);
    assert_eq!(FaceReport::from_words(&[1, 0, 0, 1]), None);
    assert_eq!(FaceReport::from_bytes(&[0; 32]), None);
    assert_eq!(FaceGeometry::from_bytes(&[0; 16]), None);
    assert_eq!(FaceGeometry::from_bytes(&[1; 32]), None);
    let words = [1u32, 5, 3, 0];
    let bytes = words
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
    assert_eq!(
        FaceReport::from_bytes(&bytes),
        Some(FaceReport::Ready {
            revision: 5,
            faces: 3
        })
    );
}
