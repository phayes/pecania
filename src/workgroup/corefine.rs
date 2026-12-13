//! Shared subdivision before Boolean selection.
use super::{INVALID, PairJob, report::decode_words};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RefinementStatus {
    Split,
    NoPair,
    Stale,
    Capacity,
    Resource,
    Failed,
    WorkLimit,
    Verified,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RefinementFault {
    TooManyVertices,
    Constraint,
    Precision,
    Weights,
    BadEdge,
    Crack,
    Intersection,
    Unresolved,
    Unmatched,
    Duplicate,
    CrossingOrder,
}

/// Subdivision diagnostics. Both sides use one range of source
/// face slots, with A first. Only Verified authorizes reading pieces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefinementReport {
    pub job: PairJob,
    pub status: RefinementStatus,
    pub base: u32,
    pub capacity: u32,
    pub faces: [u32; 2],
    pub pieces: [u32; 2],
    /// Directed comparisons after the box filter. Both directions check
    /// topology. The lower fragment ID owns the exact contact predicate.
    /// On failure a lane can stop early, so the count can vary by schedule.
    pub checks: u32,
    /// Other face relative to base when a comparison failed.
    pub second: Option<u32>,
    /// Index relative to base and the reason this face failed.
    pub failure: Option<(u32, RefinementFault)>,
}
impl RefinementReport {
    pub const BYTES: usize = 64;
    /// Check for a verified result and both live captures in this batch.
    pub fn matches(self, slots: &[super::PreparedReport]) -> bool {
        self.status == RefinementStatus::Verified && self.job.current(slots)
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        use RefinementStatus::*;
        let [
            a,
            b,
            ea,
            eb,
            s,
            base,
            capacity,
            na,
            nb,
            pa,
            pb,
            first,
            reason,
            second,
            checks,
            pad,
        ] = decode_words::<16>(bytes)?;
        let status = match s {
            1 => Split,
            2 => NoPair,
            3 => Stale,
            4 => Capacity,
            5 => Resource,
            6 => Failed,
            7 => WorkLimit,
            8 => Verified,
            _ => return None,
        };
        base.checked_add(capacity)?;
        if na > 65536
            || nb > 65536
            || pad != 0
            || (second != INVALID && (status != Failed || second >= na + nb))
        {
            return None;
        }
        if matches!(status, Split | Verified | Capacity | Failed | WorkLimit)
            && (ea == 0 || eb == 0 || (na + nb > capacity) != (status == Capacity))
        {
            return None;
        }
        if matches!(status, Split | Verified) {
            if !(na..=na * 43).contains(&pa) || !(nb..=nb * 43).contains(&pb) {
                return None;
            }
        } else if pa != 0 || pb != 0 {
            return None;
        }
        let failure = if status == Failed {
            if first >= na + nb {
                return None;
            }
            use RefinementFault::*;
            Some((
                first,
                match reason {
                    2 => TooManyVertices,
                    3 => Constraint,
                    4 => Precision,
                    5 => Weights,
                    6 => BadEdge,
                    7 => Crack,
                    8 => Intersection,
                    9 => Unresolved,
                    10 => Unmatched,
                    11 => Duplicate,
                    12 => CrossingOrder,
                    _ => return None,
                },
            ))
        } else {
            if first != INVALID || reason != 0 {
                return None;
            }
            None
        };
        Some(Self {
            job: PairJob::new(a, b, ea, eb),
            status,
            base,
            capacity,
            faces: [na, nb],
            pieces: [pa, pb],
            failure,
            checks,
            second: (second != INVALID).then_some(second),
        })
    }
}
