//! Point-independent ray and box jobs for prepared geometry.
use super::{INVALID, QueryStatus, report::decode_words};

/// An inclusive box in the same local frame as the captured mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoxJob {
    pub low: [f32; 3],
    pub high: [f32; 3],
    pub mesh: u32,
    pub epoch: u32,
}

impl BoxJob {
    pub const BYTES: usize = 32;
    pub fn words(self) -> [u32; 8] {
        let [a, b, c] = self.low.map(f32::to_bits);
        let [x, y, z] = self.high.map(f32::to_bits);
        [a, b, c, self.mesh, x, y, z, self.epoch]
    }
}

/// Box overlap counts. A capacity refusal reports the required count,
/// but does not authorize reading a prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoxReport {
    pub status: QueryStatus,
    pub epoch: u32,
    pub count: u32,
    pub visits: u32,
}

fn valid_epoch(status: QueryStatus, epoch: u32) -> bool {
    use QueryStatus::*;
    match status {
        Stale | Resource => true,
        Exhausted => epoch == INVALID,
        _ => epoch != 0,
    }
}

impl BoxReport {
    pub const BYTES: usize = 16;
    /// Word range in the face ID buffer for this successful job.
    /// Pass the same capacity used to build the overlap pass.
    pub fn face_range(self, job: usize, capacity: u32) -> Option<std::ops::Range<usize>> {
        if self.status != QueryStatus::Hit || self.count == 0 || self.count > capacity {
            return None;
        }
        let start = job.checked_mul(capacity as usize)?;
        Some(start..start.checked_add(self.count as usize)?)
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let [state, epoch, count, visits] = decode_words(bytes)?;
        let status = QueryStatus::decode(state)?;
        if !valid_epoch(status, epoch)
            || (count != 0) != matches!(status, QueryStatus::Hit | QueryStatus::Capacity)
        {
            return None;
        }
        Some(Self {
            status,
            epoch,
            count,
            visits,
        })
    }
}

/// Two-sided picking along origin + t * direction. Bounds are inclusive
/// on the computed f32 parameter. At grazing angles or long ranges
/// rounding can change even an interior hit.
/// Nonzero direction components must be in [2⁻³⁰, 2³⁰] in magnitude.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayJob {
    pub origin: [f32; 3],
    pub direction: [f32; 3],
    pub t_min: f32,
    pub t_max: f32,
    pub mesh: u32,
    pub epoch: u32,
}

impl RayJob {
    pub const BYTES: usize = 48;
    pub fn new(mesh: u32, epoch: u32, origin: [f32; 3], direction: [f32; 3]) -> Self {
        Self {
            origin,
            direction,
            t_min: 0.,
            t_max: f32::MAX,
            mesh,
            epoch,
        }
    }
    pub fn words(self) -> [u32; 12] {
        let [a, b, c] = self.origin.map(f32::to_bits);
        let [x, y, z] = self.direction.map(f32::to_bits);
        [
            a,
            b,
            c,
            self.mesh,
            x,
            y,
            z,
            self.epoch,
            self.t_min.to_bits(),
            self.t_max.to_bits(),
            0,
            0,
        ]
    }
}

/// Smallest in-range ray parameter, with ties broken by local face ID.
/// Only [QueryStatus::Hit] provides a triangle and weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHit {
    pub status: QueryStatus,
    pub epoch: u32,
    pub face: u32,
    pub t: f32,
    pub front: bool,
    pub barycentric: [f32; 3],
    /// Number of triangle tests after leaf box rejection.
    pub tested: u32,
    pub visits: u32,
}

impl RayHit {
    pub const BYTES: usize = 48;
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let [
            x,
            y,
            z,
            face,
            bits,
            side,
            state,
            epoch,
            tested,
            visits,
            _,
            _,
        ] = decode_words(bytes)?;
        let status = QueryStatus::decode(state)?;
        if status == QueryStatus::Capacity || !valid_epoch(status, epoch) {
            return None;
        }
        let barycentric = [x, y, z].map(f32::from_bits);
        let t = f32::from_bits(bits);
        if status == QueryStatus::Hit {
            if face == INVALID
                || tested == 0
                || !t.is_finite()
                || side > 1
                || !barycentric.iter().all(|v| (0.0..=1.0).contains(v))
                || (barycentric.iter().sum::<f32>() - 1.0).abs() >= 1e-5
            {
                return None;
            }
        } else if face != INVALID || [x, y, z, bits, side] != [0; 5] {
            return None;
        }
        Some(Self {
            status,
            epoch,
            face,
            t,
            front: side != 0,
            barycentric,
            tested,
            visits,
        })
    }
}

/// The winding number for one point in a closed mesh. Use [`is_inside`](Self::is_inside) for a yes
/// or no answer, or inspect `winding` to distinguish overlapping shells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PointWinding {
    /// [`QueryStatus::Hit`] means the count is valid, even for an outside point.
    /// [`QueryStatus::Empty`] means the mesh has no usable triangles. Other values indicate errors.
    pub status: QueryStatus,
    /// The mesh version used for this query.
    pub epoch: u32,
    /// The signed number of closed surfaces (shells) that enclose the point. Each outward-facing
    /// shell adds 1 and each inward-facing shell subtracts 1. Two outward-facing shells give 2
    /// where they overlap. An inward-facing shell inside an outward-facing one creates a cavity
    /// with a count of zero.
    ///
    /// An odd count means an odd number of shells enclose the point, regardless of which way they
    /// face. The count is zero outside all shells and whenever the status is not `Hit`.
    pub winding: i32,
    /// Number of steps through the search tree. Zero for a full scan, an empty mesh or an error.
    pub visits: u32,
}

impl PointWinding {
    pub const BYTES: usize = 16;

    /// Returns true for a successful query with a nonzero count, including negative counts. Check
    /// `status` to distinguish an outside point from an empty mesh or a failed query.
    pub fn is_inside(self) -> bool {
        self.status == QueryStatus::Hit && self.winding != 0
    }

    /// Decodes one 16-byte little-endian result. Returns `None` for the wrong length, an unwritten
    /// row, an unknown status or `Capacity`. Only `Hit` may have a nonzero winding or visit count.
    ///
    /// An invalid epoch also returns `None`. Only `Stale` and `Resource` allow zero. `Exhausted`
    /// requires `u32::MAX`.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let [state, epoch, winding, visits] = decode_words(bytes)?;
        let status = QueryStatus::decode(state)?;
        if status == QueryStatus::Capacity
            || !valid_epoch(status, epoch)
            || (status != QueryStatus::Hit && [winding, visits] != [0; 2])
        {
            return None;
        }
        Some(Self {
            status,
            epoch,
            winding: winding as i32,
            visits,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windings_decode_or_are_refused() {
        let decode = |words: [u32; 4]| {
            let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
            PointWinding::from_bytes(&bytes)
        };
        let hit = |words| decode(words).map(|hit| (hit.status, hit.winding, hit.is_inside()));
        assert_eq!(hit([1, 4, 2, 9]), Some((QueryStatus::Hit, 2, true)));
        assert_eq!(hit([1, 4, !0, 9]), Some((QueryStatus::Hit, -1, true)));
        assert_eq!(hit([1, 4, 0, 9]), Some((QueryStatus::Hit, 0, false)));
        assert_eq!(hit([2, 4, 0, 0]), Some((QueryStatus::Empty, 0, false)));

        // Reject unwritten rows, hits without a mesh version, counts on non-hit rows and unknown
        // statuses.
        for words in [
            [0; 4],
            [1, 0, 1, 9],
            [2, 4, 1, 0],
            [3, 4, 0, 1],
            [99, 4, 0, 0],
        ] {
            assert_eq!(decode(words), None, "{words:?}");
        }
        assert_eq!(PointWinding::from_bytes(&[1; 15]), None);
    }
}
