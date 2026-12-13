//! Point containment with distance to the nearest surface.
use super::{INVALID, report::decode_words};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DistanceJob {
    pub point: [f32; 3],
    pub mesh: u32,
    pub epoch: u32,
    /// Optional boundary band in length units. Zero tests exact incidence.
    pub tolerance: f32,
}

impl DistanceJob {
    pub const BYTES: usize = 32;

    pub fn new(mesh: u32, epoch: u32, point: [f32; 3]) -> Self {
        Self {
            point,
            mesh,
            epoch,
            tolerance: 0.,
        }
    }
    pub fn words(self) -> [u32; 8] {
        let [a, b, c] = self.point.map(f32::to_bits);
        [
            a,
            b,
            c,
            self.mesh,
            self.epoch,
            self.tolerance.to_bits(),
            0,
            0,
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Region {
    Inside,
    Outside,
    Boundary,
    Unresolved,
    Stale,
    NotSolid,
    BadPoint,
    Resource,
    Budget,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DistanceHit {
    pub region: Region,
    pub epoch: u32,
    /// Negative inside, positive outside, zero on the boundary.
    pub distance: Option<f32>,
    /// A containing face at exact incidence. Otherwise the nearest
    /// face, including on a positive tolerance band.
    pub face: Option<u32>,
    /// Crossing count on the last axis, complete only for Inside or Outside.
    pub crossings: u32,
    /// Last axis tried (x=0, y=1, z=2).
    pub axis: Option<u32>,
    /// BVH node visits for sign only.
    pub visits: u32,
    /// Triangle tests for sign only.
    pub tests: u32,
}

impl DistanceHit {
    pub const BYTES: usize = 32;

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        use Region::*;
        let [state, epoch, bits, face, crossings, axis, visits, tests] = decode_words(bytes)?;
        let region = match state {
            1 => Inside,
            2 => Outside,
            3 => Boundary,
            4 => Unresolved,
            5 => Stale,
            6 => NotSolid,
            7 => BadPoint,
            8 => Resource,
            9 => Budget,
            _ => return None,
        };
        let d = f32::from_bits(bits);
        let success = matches!(region, Inside | Outside | Boundary);
        if (epoch == 0 && !matches!(region, Stale | Resource))
            || !d.is_finite()
            || success != (face != INVALID)
            || (axis != INVALID && axis > 2)
            || crossings > tests
            || tests > visits
            || (axis == INVALID && visits != 0)
        {
            return None;
        }
        match region {
            Inside if d < 0. && crossings % 2 == 1 && axis != INVALID => {}
            Outside if d > 0. && crossings % 2 == 0 && axis != INVALID => {}
            Inside | Outside => return None,
            _ if bits != 0 => return None,
            _ => {}
        }
        Some(Self {
            region,
            epoch,
            distance: success.then_some(d),
            face: success.then_some(face),
            axis: (axis != INVALID).then_some(axis),
            crossings,
            visits,
            tests,
        })
    }
}
