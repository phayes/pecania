//! Operation-independent classification of a pair of split solids.
use super::{INVALID, PairJob, PreparedReport, report::decode_words};

/// Relative membership of a fragment with respect to the other operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Side {
    Inside = 1,
    Outside = 2,
    Aligned = 3,
    Opposed = 4,
}

impl Side {
    pub fn from_word(word: u32) -> Option<Self> {
        Some(match word {
            1 => Self::Inside,
            2 => Self::Outside,
            3 => Self::Aligned,
            4 => Self::Opposed,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ClassificationStatus {
    Classified,
    NoSplit,
    Stale,
    Resource,
    Uncertain,
}

/// One report per ordered pair. Only Classified permits consuming labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClassificationReport {
    pub job: PairJob,
    pub status: ClassificationStatus,
    pub base: u32,
    pub capacity: u32,
    pub faces: [u32; 2],
    pub pieces: u32,
    /// Number of noncoincident regions probed.
    pub queries: u32,
    pub inside: u32,
    /// Counts both copies, one from each operand.
    pub coincident: u32,
    /// Number of exact ray tests after box filtering.
    pub tests: u32,
    /// Relative source face and local piece for an ambiguous sample.
    pub first: Option<[u32; 2]>,
    pub rounds: u32,
}

impl ClassificationReport {
    pub const BYTES: usize = 64;
    /// Compact only. Use `pair.layout().pieces()` for other split policies.
    pub const STRIDE: u32 = super::SplitLayout::Compact.pieces();

    /// Use the latest descriptors on this allocation.
    pub fn matches(self, slots: &[PreparedReport]) -> bool {
        self.status == ClassificationStatus::Classified && self.job.current(slots)
    }

    /// Decode using the default compact split layout.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        Self::from_bytes_with_layout(bytes, super::SplitLayout::Compact)
    }

    /// Raw buffer consumers must supply the layout used by the GPU pass.
    pub fn from_bytes_with_layout(bytes: &[u8], layout: super::SplitLayout) -> Option<Self> {
        use ClassificationStatus::*;
        let [
            a,
            b,
            ea,
            eb,
            s,
            base,
            na,
            nb,
            pieces,
            queries,
            inside,
            coincident,
            tests,
            first,
            rounds,
            capacity,
        ] = decode_words::<16>(bytes)?;
        let status = match s {
            1 => Classified,
            2 => NoSplit,
            3 => Stale,
            4 => Resource,
            5 => Uncertain,
            _ => return None,
        };
        base.checked_add(capacity)?;
        if na > 65536 || nb > 65536 || na + nb > capacity {
            return None;
        }
        // Early seam contractions can retire both faces of a source
        // edge. Keep the original source row numbers for provenance.
        let contracted = rounds >> 31 != 0;
        let rounds = rounds & 0x7fff_ffff;
        let stride = layout.pieces();
        if matches!(status, Classified | Uncertain) {
            base.checked_add(na + nb)?.checked_mul(stride)?;
            if ea == 0
                || eb == 0
                || pieces > (na + nb) * stride
                || contracted != (pieces < na + nb)
                || (contracted && (pieces < 8 || !(na + nb - pieces).is_multiple_of(2)))
                || coincident > pieces
                || !coincident.is_multiple_of(2)
                || inside > pieces - coincident
                || queries > pieces - coincident
                || (queries == 0) != (pieces == coincident)
                || rounds > pieces.max(1).ilog2()
                || (first != INVALID) != (status == Uncertain)
                || (first != INVALID && first >= (na + nb) * stride)
            {
                return None;
            }
        } else if contracted
            || [na, nb, pieces, queries, inside, coincident, tests, rounds] != [0; 8]
            || first != INVALID
        {
            return None;
        }
        Some(Self {
            job: PairJob::new(a, b, ea, eb),
            status,
            base,
            capacity,
            faces: [na, nb],
            pieces,
            queries,
            inside,
            coincident,
            tests,
            first: (first != INVALID).then_some([first / stride, first % stride]),
            rounds,
        })
    }
}
