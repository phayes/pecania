//! Independent, read-only properties of indexed triangle meshes.
use super::report::decode_words;
use std::ops::{BitOr, BitOrAssign};

/// Properties to check on the same immutable indexed geometry. Combine
/// with `|`. An unrequested property never counts as a successful check.
#[derive(Debug, Default, Copy, Clone, PartialEq, Eq)]
pub struct Checks(u32);

impl Checks {
    /// Simplicial faces, manifold edges and a single fan per vertex.
    pub const MANIFOLD: Self = Self(1);
    /// Two incident faces per edge.
    pub const CLOSED: Self = Self(2);
    /// Nonzero area of stored corners.
    pub const NONDEGENERATE: Self = Self(4);
    /// No overlap or contact beyond index-based adjacency.
    pub const SELF_INTERSECTION: Self = Self(8);
    /// Consistent direction across shared edges, allowing boundaries.
    pub const WINDING: Self = Self(16);
    /// Correct shell orientation including cavities. Requires topology
    /// and contact checks even when their reports aren't requested.
    pub const ORIENTATION: Self = Self(32);
    /// Usable triangle frames under the library's relative altitude rule.
    pub const QUALITY: Self = Self(64);
    /// Closed, oriented, nondegenerate and embedded, including cavity
    /// nesting. A diagnostic verdict alone cannot authorize signed queries.
    pub const SOLID: Self = Self(63);
    pub const ALL: Self = Self(127);
    pub const fn empty() -> Self {
        Self(0)
    }
    pub const fn bits(self) -> u32 {
        self.0
    }
    pub const fn from_bits(bits: u32) -> Option<Self> {
        if bits & !Self::ALL.0 == 0 {
            Some(Self(bits))
        } else {
            None
        }
    }
    pub const fn contains(self, flags: Self) -> bool {
        self.0 & flags.0 == flags.0
    }
    pub const fn intersects(self, flags: Self) -> bool {
        self.0 & flags.0 != 0
    }
}

impl BitOr for Checks {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}
impl BitOrAssign for Checks {
    fn bitor_assign(&mut self, rhs: Self) {
        *self = *self | rhs;
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum CheckResult {
    Passed,
    Failed,
    Unresolved,
    Unrequested,
}

/// Diagnostic evidence for one slot. Never use this as a solid handle.
/// Witnesses are mesh-local vertex IDs for topology and face IDs for
/// geometry. A contact also has a second face ID.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct MeshCheckReport {
    pub requested: Checks,
    pub failed: Checks,
    pub unresolved: Checks,
    pub issues: u32,
    pub vertices: u32,
    pub faces: u32,
    pub slot: u32,
    pub generation: u32,
    pub bad_face: Option<u32>,
    pub other_face: Option<u32>,
    pub shortest_edge: Option<f32>,
    pub min_altitude_ratio: Option<f32>,
    witnesses: [u32; 7],
    counts: [u32; 7],
}
impl MeshCheckReport {
    pub const BYTES: usize = 26 * 4;
    pub const UNAVAILABLE: u32 = 1;
    pub const BAD_INDEX: u32 = 2;
    pub const UNSUPPORTED: u32 = 4;
    pub const WORK_LIMIT: u32 = 8;
    pub const PREREQUISITE: u32 = 16;
    pub const EMPTY: u32 = 32;

    /// All requested flags whose verdict is conclusive and positive.
    pub fn passed(&self) -> Checks {
        Checks(self.requested.0 & !(self.failed.0 | self.unresolved.0))
    }
    /// For a combined mask, report the first of failure, uncertainty,
    /// unrequested work or success. An empty mask requests nothing.
    pub fn result(&self, mask: Checks) -> CheckResult {
        if self.failed.intersects(mask) {
            CheckResult::Failed
        } else if self.unresolved.intersects(mask) {
            CheckResult::Unresolved
        } else if mask == Checks::empty() || !self.requested.contains(mask) {
            CheckResult::Unrequested
        } else {
            CheckResult::Passed
        }
    }
    pub fn witness(&self, flag: Checks) -> Option<u32> {
        if !flag.0.is_power_of_two() {
            return None;
        }
        let i = self.witnesses[flag.0.trailing_zeros() as usize];
        (i != u32::MAX).then_some(i)
    }
    /// Violating vertices, faces or contact pairs found for a single check.
    pub fn violations(&self, flag: Checks) -> Option<u32> {
        (flag.0.is_power_of_two() && self.requested.contains(flag))
            .then(|| self.counts[flag.0.trailing_zeros() as usize])
    }
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let w = decode_words::<26>(bytes)?;
        let requested = Checks::from_bits(w[0])?;
        let failed = Checks::from_bits(w[1])?;
        let unresolved = Checks::from_bits(w[2])?;
        if !requested.contains(failed | unresolved)
            || failed.intersects(unresolved)
            || w[3] & !63 != 0
            || (unresolved != Checks::empty() && w[3] == 0)
        {
            return None;
        }
        let id = |v: u32| (v != u32::MAX).then_some(v);
        let distance = |v: u32| id(v).map(f32::from_bits);
        // Reject zeroed or malformed diagnostic rows. The tag only
        // correlates reports. It cannot establish buffer identity.
        if (w[3] & (Self::UNAVAILABLE | Self::BAD_INDEX) != 0 && requested != unresolved)
            || (w[3] & Self::BAD_INDEX != 0) != id(w[8]).is_some()
            || id(w[8]).is_some_and(|i| i >= w[5])
            || failed.contains(Checks::SELF_INTERSECTION) != id(w[9]).is_some()
            || id(w[9]).is_some_and(|j| j <= w[15] || j >= w[5])
            || w[10..12].iter().any(|&x| {
                distance(x).is_some_and(|d| {
                    !requested.contains(Checks::QUALITY) || !d.is_finite() || d < 0.
                })
            })
        {
            return None;
        }
        for i in 0..7 {
            let limit = if matches!(i, 0 | 1 | 4) { w[4] } else { w[5] };
            let violation = failed.contains(Checks(1 << i));
            if violation != (w[19 + i] != 0)
                || violation != id(w[12 + i]).is_some()
                || (violation && w[12 + i] >= limit)
            {
                return None;
            }
        }
        Some(Self {
            requested,
            failed,
            unresolved,
            issues: w[3],
            vertices: w[4],
            faces: w[5],
            slot: w[6],
            generation: w[7],
            bad_face: id(w[8]),
            other_face: id(w[9]),
            shortest_edge: distance(w[10]),
            min_altitude_ratio: distance(w[11]),
            witnesses: w[12..19].try_into().ok()?,
            counts: w[19..26].try_into().ok()?,
        })
    }
}
