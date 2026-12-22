//! Jobs and results for [`super::gpu::Runtime::simplify`].
use super::report::decode_words;

/// One surface to simplify, given as a range of an index list.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimplificationJob {
    /// First entry of this surface in the index list.
    pub first_index: u32,
    /// Number of indices, three per triangle. At most 2²².
    pub index_count: u32,
    /// Upper bound on the number of different vertices the surface uses. A
    /// smaller bound saves memory. A bound that is too low refuses the job.
    pub vertices: u32,
    /// Stop at this many triangles or fewer.
    pub goal: u32,
    /// Largest allowed error, as a distance in the units of the positions. Use
    /// infinity for no limit.
    pub max_error: f32,
    /// Also simplify where several seams meet or the surface is irregular, which
    /// other jobs leave alone. Attributes such as UV coordinates can jump or stretch
    /// there, but no gaps open.
    pub permissive: bool,
}

/// Why a job stopped. The first three leave a usable result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SimplificationStop {
    /// Met the triangle goal.
    Reached,
    /// Stopped above the goal because no allowed edit remained.
    Constrained,
    /// Ran out of rounds above the goal.
    Budget,
    /// An index was out of range, a position or weighted attribute was not finite or
    /// exceeded 2³⁰ in magnitude, an attribute was missing, the error limit was
    /// negative, or a triangle was incomplete. The indices are unchanged.
    BadInput,
    /// The surface uses more vertices than the job allows. The indices are
    /// unchanged.
    Resource,
}

/// The outcome of one job.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimplificationReport {
    /// Why the job stopped.
    pub stop: SimplificationStop,
    /// Triangles left, zero for a refused job. Their indices start at the
    /// job's first index. The rest of its range is left over from the input.
    pub triangles: u32,
    /// Estimated distance between the old and new surface, in the units of the
    /// positions. It is larger where attributes changed.
    pub error: f32,
    /// Rounds used.
    pub rounds: u32,
}

impl SimplificationReport {
    /// Size of one report in the output buffer.
    pub const BYTES: usize = 16;

    /// Returns whether the indices hold a simplified surface.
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
