/// Outcome of a single application-defined flip pass on validated topology.
/// Each request counts once as flipped, conflicting, undecided or already joined.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct FlipProgress {
    /// Live topology revision. Advances once if at least one edge flipped.
    pub revision: u32,
    /// Eligible offers for which the application requested a flip.
    pub requested: u32,
    /// Selected winners. The shader must apply every winner exactly once
    /// and complete its transfers. The report cannot check caller writes.
    pub flips: u32,
    /// Candidates that shared a vertex with a winner.
    pub conflicts: u32,
    /// Still pending at the round limit. A pass with zero flips and
    /// unchanged offers repeats the same selection. Change the rule
    /// or use WESL `flip_select_with` to change the round limit or seed.
    pub undecided: u32,
    /// The proposed edge already existed in the input.
    pub joined: u32,
}

/// Result returned to every lane by WESL `pecania::workgroup::flip::flip_end`.
/// The application decides whether and where to store it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FlipReport {
    /// The pass completed. Zero flips alone does not imply convergence.
    Committed(FlipProgress),
    /// The descriptor or a claim or edit range failed validation.
    RefusedLayout,
    /// The supplied topology revision no longer matches.
    Stale,
}

impl FlipReport {
    /// Number of u32 words in one shader result.
    pub const WORDS: usize = 7;
    /// Size in bytes of one shader result.
    pub const BYTES: usize = Self::WORDS * 4;

    /// Decode an exact slot from little-endian bytes, including unaligned slices.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        Self::from_words(&super::report::decode_words::<{ Self::WORDS }>(bytes)?)
    }

    /// Decode a fresh slot. Reject unknown statuses, unwritten slots and
    /// inconsistent totals. Check freshness separately. Use only with
    /// validated topology. A failed decode is not a topology diagnostic.
    pub fn from_words(words: &[u32]) -> Option<Self> {
        match *words {
            [1, revision, requested, flips, conflicts, undecided, joined] => {
                let outcomes = [flips, conflicts, undecided, joined].map(u64::from);
                if requested > super::MAX_EDGE_CAPACITY
                    || u64::from(requested) != outcomes.iter().sum::<u64>()
                    || (conflicts != 0 && flips == 0)
                {
                    return None;
                }
                Some(Self::Committed(FlipProgress {
                    revision,
                    requested,
                    flips,
                    conflicts,
                    undecided,
                    joined,
                }))
            }
            [2, 0, 0, 0, 0, 0, 0] => Some(Self::RefusedLayout),
            [3, 0, 0, 0, 0, 0, 0] => Some(Self::Stale),
            _ => None,
        }
    }
}
