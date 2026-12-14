//! Shared subdivision before Boolean selection.
use super::{INVALID, PairJob, report::decode_words};

/// Choose local arithmetic and the shared physical layout for a batch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SplitPolicy {
    /// Up to 24 corners per source triangle. Smallest working set.
    #[default]
    Compact,
    /// Start every face with room for 32 corners.
    Wide,
    /// Try compact arithmetic first. Retry eligible jobs on the GPU
    /// using the same exact cuts. Reserves wide storage for all jobs.
    Adaptive,
}

impl SplitPolicy {
    pub const fn layout(self) -> SplitLayout {
        match self {
            Self::Compact => SplitLayout::Compact,
            Self::Adaptive | Self::Wide => SplitLayout::Wide,
        }
    }
}

/// Storage format shared by the split, links, classification and selection.
/// Compile consumers of wide FaceSplit rows with the WESL `wide_split` feature.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SplitLayout {
    #[default]
    Compact,
    Wide,
}

impl SplitLayout {
    pub const fn corners(self) -> u32 {
        match self {
            Self::Compact => 24,
            Self::Wide => 32,
        }
    }

    /// Piece slots per source face. Also the stride of labels and sides.
    pub const fn pieces(self) -> u32 {
        2 * self.corners() - 5
    }

    /// Extra face rows for one oversized transverse boundary, including
    /// its three original corners in `corners`. Sum the extra rows for
    /// all oversized faces in a job and add to its source face count.
    /// Only direct boundary selection uses this space. Above 128 corners
    /// the row needs another construction.
    pub const fn boundary_overflow_rows(self, corners: u32) -> Option<u32> {
        if corners > 128 {
            None
        } else if corners <= self.corners() {
            Some(0)
        } else {
            // Each donor page repeats the parent corners. Reserve for
            // the complete triangulation before selecting the live side.
            Some((2 * corners - 5).div_ceil((self.corners() - 3) / 3))
        }
    }

    /// Per-job capacity for direct selection. Start with the combined
    /// source face count. Supply one corner count per potentially
    /// oversized face, including its three parent vertices. Estimates
    /// may be conservative. Use the maximum per-job result for a batch.
    pub fn boundary_face_capacity(
        self,
        source_faces: u32,
        widths: impl IntoIterator<Item = u32>,
    ) -> Option<u32> {
        widths.into_iter().try_fold(source_faces, |rows, n| {
            rows.checked_add(self.boundary_overflow_rows(n)?)
        })
    }

    pub const fn face_bytes(self) -> u64 {
        32 * self.corners() as u64 + self.link_bytes() + 16
    }

    pub const fn link_bytes(self) -> u64 {
        16 * self.pieces() as u64
    }
}

#[test]
fn report_limits_and_witnesses_follow_the_split_layout() {
    use super::{BooleanReport, ClassificationReport};
    use SplitLayout::{Compact, Wide};
    assert_eq!(Compact.boundary_overflow_rows(24), Some(0));
    assert_eq!(Wide.boundary_overflow_rows(32), Some(0));
    assert_eq!(Compact.boundary_overflow_rows(35), Some(10));
    assert_eq!(Wide.boundary_overflow_rows(35), Some(8));
    assert_eq!(Wide.boundary_overflow_rows(128), Some(28));
    assert_eq!(Compact.boundary_overflow_rows(129), None);
    assert_eq!(Wide.boundary_face_capacity(512, [24, 35, 128]), Some(548));
    assert_eq!(Wide.boundary_face_capacity(512, [129]), None);
    assert_eq!(Compact.boundary_face_capacity(u32::MAX, [25]), None);
    let bytes = |w: [u32; 16]| w.map(u32::to_le_bytes).as_flattened().to_vec();
    assert_eq!((Compact.face_bytes(), Compact.link_bytes()), (1472, 688));
    assert_eq!((Wide.face_bytes(), Wide.link_bytes()), (1984, 944));
    let mut r = [0, 1, 1, 1, 8, 2, 2, 1, 1, 59, 1, INVALID, 0, INVALID, 7, 0];
    assert!(RefinementReport::from_bytes(&bytes(r)).is_none());
    assert!(RefinementReport::from_bytes_with_layout(&bytes(r), Wide).is_some());
    r[9] = 60;
    assert!(RefinementReport::from_bytes_with_layout(&bytes(r), Wide).is_none());
    r[9] = 1;
    r[15] = 1;
    assert!(RefinementReport::from_bytes_with_layout(&bytes(r), Wide).is_none());
    let mut c = [0, 1, 1, 1, 5, 2, 1, 1, 60, 1, 2, 0, 1, 117, 0, 2];
    assert!(ClassificationReport::from_bytes(&bytes(c)).is_none());
    let report = ClassificationReport::from_bytes_with_layout(&bytes(c), Wide).unwrap();
    assert_eq!(report.first, Some([1, 58]));
    c[13] = 118;
    assert!(ClassificationReport::from_bytes_with_layout(&bytes(c), Wide).is_none());
    let mut b = [0, 1, 1, 1, 1, 1, 120, 118, 0, 2, 1, 1, 0, 0, 0, 1];
    assert!(BooleanReport::from_bytes(&bytes(b)).is_none());
    assert!(BooleanReport::from_bytes_with_layout(&bytes(b), Wide).is_some());
    b[7] = 119;
    assert!(BooleanReport::from_bytes_with_layout(&bytes(b), Wide).is_none());
}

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
    /// Topology only. Independent fragment contact checks were omitted.
    Linked,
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
/// face slots, with A first. Linked authorizes classification only. Verified also checks contacts.
/// The matched splitter checks stored child winding before the verifier
/// checks embedding and incidence. With corefine_for_selection, pieces
/// can be too thin to use for projection or remeshing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefinementReport {
    pub job: PairJob,
    pub status: RefinementStatus,
    pub base: u32,
    pub capacity: u32,
    pub faces: [u32; 2],
    pub pieces: [u32; 2],
    /// Directed comparisons after filtering by shared corner (indexed
    /// topology only) or overlapping boxes (Verified and all scans).
    /// For Verified the lower fragment ID owns the exact contact predicate.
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

    /// Current adjacency and twin links, with or without verified contacts.
    pub fn linked_to(self, slots: &[super::PreparedReport]) -> bool {
        matches!(
            self.status,
            RefinementStatus::Verified | RefinementStatus::Linked
        ) && self.job.current(slots)
    }

    /// Decode using the default compact split layout.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        Self::from_bytes_with_layout(bytes, super::SplitLayout::Compact)
    }

    /// Raw buffer consumers must supply the layout used by the GPU pass.
    pub fn from_bytes_with_layout(bytes: &[u8], layout: super::SplitLayout) -> Option<Self> {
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
            9 => Linked,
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
        if matches!(
            status,
            Split | Verified | Linked | Capacity | Failed | WorkLimit
        ) && (ea == 0 || eb == 0 || (na + nb > capacity) != (status == Capacity))
        {
            return None;
        }
        if matches!(status, Split | Verified | Linked) {
            if !(na..=na * layout.pieces()).contains(&pa)
                || !(nb..=nb * layout.pieces()).contains(&pb)
            {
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
