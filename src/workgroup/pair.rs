//! Batched direct intersections between two prepared snapshots.
use super::{INVALID, PreparedReport, QueryStatus, report::decode_words};

/// One ordered pair in the same batch. Epochs must be nonzero and
/// name the current captures, including any requested checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairJob {
    pub a: u32,
    pub b: u32,
    pub epoch_a: u32,
    pub epoch_b: u32,
}
impl PairJob {
    pub const BYTES: usize = 16;
    pub fn new(a: u32, b: u32, epoch_a: u32, epoch_b: u32) -> Self {
        Self {
            a,
            b,
            epoch_a,
            epoch_b,
        }
    }
    /// Check capture identity in the same batch and allocation.
    pub fn current(self, slots: &[PreparedReport]) -> bool {
        [(self.a, self.epoch_a), (self.b, self.epoch_b)]
            .into_iter()
            .all(|(i, epoch)| {
                epoch != 0
                    && slots.get(i as usize).is_some_and(|r| {
                        r.epoch == epoch
                            && matches!(r.status, QueryStatus::Hit | QueryStatus::Empty)
                    })
            })
    }

    pub fn words(self) -> [u32; 4] {
        [self.a, self.b, self.epoch_a, self.epoch_b]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PairStatus {
    Candidates,
    Intersections,
    Stale,
    NotSolid,
    VisitLimit,
    Capacity,
    Range,
    Resource,
}

/// One row per pair. The three intersection counts refer to face
/// pairs, before any sharing across adjacent faces. Only Intersections
/// authorizes consuming the cut rows. On Capacity retry with at
/// least `count` slots for this pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairReport {
    pub job: PairJob,
    pub status: PairStatus,
    pub count: u32,
    pub base: u32,
    pub capacity: u32,
    /// Per-axis binary exponents biased by 150. 512 marks a zero axis.
    pub units: [u32; 3],
    pub visits: u32,
    pub points: u32,
    pub segments: u32,
    pub areas: u32,
    /// Relative candidate index, if a particular triangle pair failed.
    pub first_unresolved: Option<u32>,
}
impl PairReport {
    pub const BYTES: usize = 64;

    /// Check the latest descriptors in slot order from this allocation.
    pub fn matches(self, slots: &[PreparedReport]) -> bool {
        self.status == PairStatus::Intersections && self.job.current(slots)
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        use PairStatus::*;
        let [
            a,
            b,
            epoch_a,
            epoch_b,
            kind,
            count,
            base,
            capacity,
            x,
            y,
            z,
            visits,
            points,
            segments,
            areas,
            first,
        ] = decode_words::<16>(bytes)?;
        let status = match kind {
            1 => Candidates,
            2 => Intersections,
            3 => Stale,
            4 => NotSolid,
            5 => VisitLimit,
            6 => Capacity,
            7 => Range,
            8 => Resource,
            _ => return None,
        };
        let cuts = points.checked_add(segments)?.checked_add(areas)?;
        if cuts > count
            || (status != Intersections && cuts != 0)
            || (first != INVALID && (status != Range || first >= count))
        {
            return None;
        }
        if matches!(status, Candidates | Intersections | Capacity | Range) {
            base.checked_add(capacity)?;
            if epoch_a == 0
                || epoch_b == 0
                || visits < count
                || (count > capacity) != (status == Capacity)
            {
                return None;
            }
        }
        if matches!(status, Candidates | Intersections)
            && [x, y, z]
                .iter()
                .any(|&u| u != 512 && !(1..=180).contains(&u))
        {
            return None;
        }
        Some(Self {
            job: PairJob {
                a,
                b,
                epoch_a,
                epoch_b,
            },
            status,
            count,
            base,
            capacity,
            units: [x, y, z],
            visits,
            points,
            segments,
            areas,
            first_unresolved: (first != INVALID).then_some(first),
        })
    }
}
