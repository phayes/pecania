use super::Counts;

/// A topology snapshot. Legalization and the three-phase flip API publish
/// the revision after changes. Lower-level edits need explicit publication.
/// Geometry-only changes need a separate application revision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct TopologySummary {
    pub revision: u32,
    /// Live counts, including isolated vertices.
    pub counts: Counts,
    pub isolated_vertices: u32,
    pub boundary_edges: u32,
}

impl TopologySummary {
    /// V - E + F for the surface alone. Isolated vertices do not contribute.
    pub fn euler_characteristic(&self) -> i64 {
        i64::from(self.counts.vertices)
            - i64::from(self.isolated_vertices)
            - i64::from(self.counts.edges)
            + i64::from(self.counts.faces)
    }
}

/// One output slot of the WESL collective `pecania::mesh::summary::summarize_mesh`
/// or its packaged entry point `pecania::kernels::mesh::summary`.
/// A ready summary assumes a valid mesh. It is not a validation report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SummaryReport {
    Ready(TopologySummary),
    /// Bad header, descriptor or relation range.
    Refused,
    /// Largest ordinary scratch shortfall recorded by this workgroup.
    /// In a custom shader this can include an earlier failed allocation.
    InsufficientScratch {
        missing_words: u32,
    },
}

impl SummaryReport {
    /// Number of u32 words per shader result.
    pub const WORDS: usize = 8;

    /// Byte size of one GPU output slot.
    pub const BYTES: usize = Self::WORDS * 4;

    /// Decode one complete slot directly from mapped little-endian bytes.
    /// The same freshness and validity requirements as [Self::from_words] apply.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        Self::from_words(&super::report::decode_words::<{ Self::WORDS }>(bytes)?)
    }

    /// Decode one slot of little-endian u32 words. Reject unwritten, skipped, inconsistent or unknown
    /// outcomes. An old well-formed result must be checked by revision.
    pub fn from_words(words: &[u32]) -> Option<Self> {
        match *words {
            [
                1,
                0,
                revision,
                used,
                isolated_vertices,
                edges,
                faces,
                boundary_edges,
            ] if boundary_edges <= edges => Some(Self::Ready(TopologySummary {
                revision,
                counts: Counts {
                    vertices: used.checked_add(isolated_vertices)?,
                    edges,
                    faces,
                },
                isolated_vertices,
                boundary_edges,
            })),
            [2, 0, 0, 0, 0, 0, 0, 0] => Some(Self::Refused),
            [3, missing_words, 0, 0, 0, 0, 0, 0] if missing_words > 0 => {
                Some(Self::InsufficientScratch { missing_words })
            }
            _ => None,
        }
    }
}
