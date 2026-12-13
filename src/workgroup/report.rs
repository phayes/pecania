//! Decode reports written by `mopmesh::workgroup::validate` in WESL.
use super::{FaultKind, INVALID};

pub(super) fn decode_words<const N: usize>(bytes: &[u8]) -> Option<[u32; N]> {
    let (words, trailing) = bytes.as_chunks::<4>();
    let words: &[[u8; 4]; N] = words.try_into().ok()?;
    trailing.is_empty().then(|| words.map(u32::from_le_bytes))
}

impl FaultKind {
    /// Row domain of the offending ID in [ValidationReport::first_fault].
    pub fn element_kind(self) -> crate::ElementKind {
        use crate::ElementKind;
        match self {
            Self::EdgeVertex | Self::EdgeFace | Self::EdgeBacklink | Self::DuplicateEdge => {
                ElementKind::Edge
            }
            Self::FaceEdge | Self::FaceCycle | Self::FaceBacklink | Self::Pillow => {
                ElementKind::Face
            }
            Self::VertexEdge | Self::VertexFan => ElementKind::Vertex,
        }
    }

    /// Diagnostic precedence, also the order used in a shader report.
    pub const ALL: &'static [Self] = &[
        Self::EdgeVertex,
        Self::FaceEdge,
        Self::EdgeFace,
        Self::FaceCycle,
        Self::FaceBacklink,
        Self::EdgeBacklink,
        Self::VertexEdge,
        Self::VertexFan,
        Self::DuplicateEdge,
        Self::Pillow,
    ];
}

const KINDS: usize = FaultKind::ALL.len();

/// Outcome of one workgroup's validation attempt. Only `Valid` permits edits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
#[repr(u32)]
pub enum ValidationStatus {
    /// Invalid header, mesh ID, descriptor or relation range.
    Refused = 0,
    /// The bound claims cannot hold one word per live vertex.
    InsufficientScratch = 1,
    /// One or more topology checks failed.
    InvalidTopology = 2,
    /// All topology checks passed.
    Valid = 3,
}

/// One mesh's validation result. The shader stops at the first stage
/// that fails. A successful check says nothing about positions, attribute
/// ranges or overlapping storage between meshes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValidationReport {
    pub(crate) status: ValidationStatus,
    pub(crate) checked: u32,
    pub(crate) count: [u32; KINDS],
    pub(crate) first: [u32; KINDS],
}

impl ValidationReport {
    /// Number of u32 words per report in the matching WESL package.
    /// Use the decoder and shader from the same release. The slot layout
    /// includes one count and one first-row field per fault kind.
    pub const WORDS: usize = 2 + 2 * KINDS;

    /// Byte size of one GPU output slot.
    pub const BYTES: usize = Self::WORDS * 4;

    /// Decode one complete slot directly from mapped little-endian bytes.
    /// The same freshness and validity requirements as [Self::from_words] apply.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        Self::from_words(&super::report::decode_words::<{ Self::WORDS }>(bytes)?)
    }

    /// Decode exactly one slot. Reject inconsistent status, stage, count
    /// or sentinel fields, including an unwritten all-zero slot. Read only
    /// after dispatch. This cannot detect a stale, well-formed report.
    pub fn from_words(words: &[u32]) -> Option<Self> {
        if words.len() != Self::WORDS {
            return None;
        }
        let checked = words[1];
        let count: [u32; KINDS] = words[2..2 + KINDS].try_into().ok()?;
        let first: [u32; KINDS] = words[2 + KINDS..].try_into().ok()?;
        for i in 0..KINDS {
            if (count[i] == 0) != (first[i] == INVALID) || (i >= checked as usize && count[i] != 0)
            {
                return None;
            }
        }
        let failed_stage = count.iter().position(|&n| n != 0).map(|kind| match kind {
            0..=2 => 3,
            3..=5 => 6,
            k => k as u32 + 1,
        });
        let status = match (words[0], checked, failed_stage) {
            (0, 0, None) => ValidationStatus::Refused,
            (1, 0, None) => ValidationStatus::InsufficientScratch,
            (2, n, Some(failed)) if n == failed => ValidationStatus::InvalidTopology,
            (3, n, None) if n == FaultKind::Pillow as u32 || n == KINDS as u32 => {
                ValidationStatus::Valid
            }
            _ => return None,
        };
        Some(Self {
            status,
            checked,
            count,
            first,
        })
    }

    /// The outcome of this attempt.
    pub fn status(&self) -> ValidationStatus {
        self.status
    }

    /// Whether the shader completed all requested checks successfully.
    /// For a simplicial result also require
    /// `report.fault_count(FaultKind::Pillow) == Some(0)`.
    pub fn valid(&self) -> bool {
        self.status == ValidationStatus::Valid
    }

    /// Number of bad rows, or `None` when the check was skipped.
    pub fn fault_count(&self, kind: FaultKind) -> Option<u32> {
        ((kind as u32) < self.checked).then(|| self.count[kind as usize])
    }

    /// Lowest mesh-local row ID that failed this check, if any.
    pub fn first_bad_row(&self, kind: FaultKind) -> Option<u32> {
        let row = self.first[kind as usize];
        (row != INVALID).then_some(row)
    }

    /// First topology fault in CPU precedence order. Refusal and a lack
    /// of scratch report no row faults. Check [Self::status] separately.
    pub fn first_fault(&self) -> Option<(FaultKind, u32)> {
        FaultKind::ALL
            .iter()
            .copied()
            .find_map(|k| self.first_bad_row(k).map(|row| (k, row)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_or_unwritten_reports_never_decode_as_success() {
        let mut slot = [0; ValidationReport::WORDS];
        let decode = ValidationReport::from_words;
        assert!(decode(&slot).is_none());
        slot[2 + KINDS..].fill(INVALID);
        slot[0] = 3;
        slot[1] = 9;
        assert!(decode(&slot).unwrap().valid());
        assert!(decode(&slot[1..]).is_none());
        slot[2] = 1;
        assert!(decode(&slot).is_none());
        slot[2 + KINDS] = 0;
        assert!(decode(&slot).is_none());
        slot[0] = 2;
        assert!(decode(&slot).is_none());
        slot[1] = 3;
        assert_eq!(
            decode(&slot).unwrap().first_fault(),
            Some((FaultKind::EdgeVertex, 0))
        );
        slot[2 + 3] = 1;
        slot[2 + KINDS + 3] = 2;
        assert!(decode(&slot).is_none());
    }
}
