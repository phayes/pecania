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
