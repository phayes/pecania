//! Input ranges and per-job reports for [`super::gpu::Runtime::simplify`].
use super::report::decode_words;

/// One range of the index buffer to simplify in place.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimplificationJob {
    /// Offset of the first index, measured in u32 entries.
    pub first_index: u32,
    /// Number of indices, three per triangle. At most 2²².
    pub index_count: u32,
    /// Upper bound on distinct vertex indices in this job. A tighter bound saves memory. The
    /// shader refuses the job if the bound is too low.
    pub vertices: u32,
    /// Target triangle count. A merge can remove several triangles and finish below the target.
    pub goal: u32,
    /// Maximum estimated error in position units, including attribute changes. Use a
    /// nonnegative value. The shader caps even positive infinity at 1e15 before scaling.
    pub max_error: f32,
    /// Allow merges at seam junctions and irregular positions. Vertices at a shared position
    /// move together, but UVs and other attributes can jump or stretch.
    pub permissive: bool,
    /// Reject merges that would join separate parts of the surface at a point or along an edge.
    /// This keeps closed shells intact. For example, a shell reduced to four triangles cannot
    /// shrink further, even if the target is lower.
    pub avoid_contacts: bool,
}

/// Why simplification ended. Check [`SimplificationReport::usable`] before reading indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SimplificationStop {
    /// Met the triangle goal.
    Reached,
    /// Stopped above the triangle goal because the last round removed no triangles. When
    /// many triangles or vertices share a position, the search may skip some possible merges.
    Constrained,
    /// Ran out of rounds above the goal.
    Budget,
    /// An index was out of range, a position or weighted attribute was not finite or
    /// exceeded 2³⁰ in magnitude, an attribute was missing, the error limit was
    /// negative, or a triangle was incomplete. The indices are unchanged.
    BadInput,
    /// The vertex bound or workspace was insufficient. The indices remain unchanged.
    Resource,
}

/// The outcome of one job.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimplificationReport {
    /// Why the job stopped.
    pub stop: SimplificationStop,
    /// Remaining triangles, or zero for a refusal. Read `3 * triangles` indices from the
    /// job's first index for a usable result. Later entries still hold input data.
    pub triangles: u32,
    /// Largest estimated merge error in position units, including weighted attribute changes.
    pub error: f32,
    /// Rounds used.
    pub rounds: u32,
}

impl SimplificationReport {
    /// Size of one report in the output buffer.
    pub const BYTES: usize = 16;

    /// Returns true for a usable result, even if the job stopped above its target.
    pub fn usable(self) -> bool {
        use SimplificationStop::*;
        matches!(self.stop, Reached | Constrained | Budget)
    }

    /// Decodes one little-endian report. Returns `None` for a report that was
    /// never written or is inconsistent.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let [status, triangles, error, rounds] = decode_words(bytes)?;
        let stop = match status {
            2 => SimplificationStop::Reached,
            3 => SimplificationStop::Constrained,
            4 => SimplificationStop::Budget,
            5 => SimplificationStop::BadInput,
            6 => SimplificationStop::Resource,
            _ => return None,
        };
        let report = Self {
            stop,
            triangles,
            error: f32::from_bits(error),
            rounds,
        };
        let empty = triangles == 0 && report.error == 0. && rounds == 0;
        (report.error.is_finite() && report.error >= 0. && (report.usable() || empty))
            .then_some(report)
    }
}

#[test]
fn simplification_reports_reject_unwritten_and_inconsistent_rows() {
    let read = |words: [u32; 4]| {
        SimplificationReport::from_bytes(words.map(u32::to_le_bytes).as_flattened())
    };
    let half = 0.5f32.to_bits();
    let reached = read([2, 40, half, 3]).unwrap();
    assert!(reached.usable());
    assert_eq!(
        (reached.triangles, reached.error, reached.rounds),
        (40, 0.5, 3)
    );
    let refused = read([5, 0, 0, 0]).unwrap();
    assert_eq!(refused.stop, SimplificationStop::BadInput);
    assert!(!refused.usable());
    for bad in [
        [0; 4],
        [1, 40, half, 3],
        [7, 0, 0, 0],
        [6, 40, 0, 0],
        [2, 40, f32::NAN.to_bits(), 3],
        [2, 40, (-0.5f32).to_bits(), 3],
    ] {
        assert!(read(bad).is_none(), "{bad:?}");
    }
}
