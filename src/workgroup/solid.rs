//! Solid diagnostics. Use with the topology and contact reports
//! recorded in the same preparation for feature-level details.
use super::{INVALID, PreparedReport, QueryStatus, report::decode_words};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SolidStatus {
    Solid,
    InvalidTopology,
    Open,
    CaptureFailed,
    Empty,
    MissingContactCheck,
    GeometryDefects,
    Reversed,
    Unresolved,
    Budget,
    Unavailable,
}

impl SolidStatus {
    /// Decode a WESL solid-check result, including the codes embedded
    /// in Boolean and field reports. Zero means the check did not run.
    pub fn from_code(state: u32) -> Option<Self> {
        use SolidStatus::*;
        Some(match state {
            1 => Solid,
            2 => InvalidTopology,
            3 => Open,
            4 => CaptureFailed,
            5 => Empty,
            6 => MissingContactCheck,
            7 => GeometryDefects,
            8 => Reversed,
            9 => Unresolved,
            10 => Budget,
            11 => Unavailable,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SolidReport {
    pub status: SolidStatus,
    pub epoch: u32,
    /// Face and component counts are published after checking orientation.
    pub faces: u32,
    pub components: u32,
    pub reversed: u32,
    pub ambiguous: u32,
    pub first_reversed: Option<u32>,
    pub first_ambiguous: Option<u32>,
}

impl SolidReport {
    pub const BYTES: usize = 32;

    /// Compare with the live descriptor for the same mesh and allocation.
    pub fn matches(self, live: PreparedReport) -> bool {
        self.status == SolidStatus::Solid
            && self.epoch != 0
            && self.epoch == live.epoch
            && self.faces != 0
            && self.components != 0
            && live.status == QueryStatus::Hit
            && live.tree.is_some()
            && live.has_features
            && live
                .capture
                .is_some_and(|r| r.faces == self.faces && r.usable == self.faces)
    }
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        use SolidStatus::*;
        let [state, epoch, faces, components, reversed, ambiguous, a, b] = decode_words(bytes)?;
        let status = SolidStatus::from_code(state)?;
        if matches!(status, Solid | Reversed | Unresolved) {
            if epoch == 0
                || faces == 0
                || faces > 65536
                || components == 0
                || components > faces / 4
                || reversed.checked_add(ambiguous)? > faces
                || status
                    != if ambiguous != 0 {
                        Unresolved
                    } else if reversed != 0 {
                        Reversed
                    } else {
                        Solid
                    }
            {
                return None;
            }
        } else if faces != 0 || components != 0 || reversed != 0 || ambiguous != 0 {
            return None;
        }
        if (a == INVALID) != (reversed == 0)
            || (b == INVALID) != (ambiguous == 0)
            || (a != INVALID && (a >= faces || a == b))
            || (b != INVALID && b >= faces)
        {
            return None;
        }
        Some(Self {
            status,
            epoch,
            faces,
            components,
            reversed,
            ambiguous,
            first_reversed: (a != INVALID).then_some(a),
            first_ambiguous: (b != INVALID).then_some(b),
        })
    }
}
