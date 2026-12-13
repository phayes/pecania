//! Geometry diagnostics for an immutable prepared surface.
use super::{INVALID, PreparedReport, QueryStatus, report::decode_words};

/// Only a completed check publishes counts. Even a checked mesh
/// may contain contacts, skipped faces or unresolved candidates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContactStatus {
    Checked,
    Unavailable,
    /// At most 65,536 faces per mesh for the packed pair witnesses.
    TooManyFaces,
    /// A lane exceeded its test or BVH traversal budget.
    Budget,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContactReport {
    pub status: ContactStatus,
    pub epoch: u32,
    pub faces: u32,
    /// Unique unordered pairs with overlapping triangle boxes.
    pub tested: u32,
    /// Pairs meeting beyond their shared topological features.
    pub contacts: u32,
    /// Pairs outside the exact range or lacking a valid nondegenerate frame.
    pub unresolved: u32,
    /// Degenerate faces left out of the index.
    pub skipped: u32,
    pub first_contact: Option<[u32; 2]>,
    pub first_unresolved: Option<[u32; 2]>,
    pub first_skipped: Option<u32>,
}

fn pair(bits: u32, count: u32, faces: u32) -> Option<Option<[u32; 2]>> {
    if count == 0 {
        return (bits == INVALID).then_some(None);
    }
    let a = bits >> 16;
    let b = bits & 65535;
    (a < b && b < faces).then_some(Some([a, b]))
}

impl ContactReport {
    pub const BYTES: usize = 40;
    /// A prerequisite for a solid. Check topology and orientation separately.
    /// Compare only with the latest descriptor for the same mesh and allocation.
    pub fn contact_free(self, live: PreparedReport) -> bool {
        self.status == ContactStatus::Checked
            && live.status == QueryStatus::Hit
            && live.has_features
            && live.tree.is_some()
            && live
                .capture
                .is_some_and(|r| r.faces == self.faces && r.usable == r.faces)
            && live.epoch != 0
            && self.epoch == live.epoch
            && self.faces != 0
            && self.contacts == 0
            && self.unresolved == 0
            && self.skipped == 0
    }
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let [
            state,
            epoch,
            faces,
            tested,
            contacts,
            unresolved,
            skipped,
            a,
            b,
            c,
        ] = decode_words(bytes)?;
        let status = match state {
            1 if epoch != 0 => ContactStatus::Checked,
            2 => ContactStatus::Unavailable,
            3 if epoch != 0 => ContactStatus::TooManyFaces,
            4 if epoch != 0 => ContactStatus::Budget,
            _ => return None,
        };
        if status != ContactStatus::Checked && faces != 0 {
            return None;
        }
        let n = u64::from(faces.checked_sub(skipped)?);
        if faces > 65536
            || u64::from(tested) > n * n.saturating_sub(1) / 2
            || contacts.checked_add(unresolved)? > tested
            || (skipped == 0 && c != INVALID)
            || (skipped != 0 && c >= faces)
        {
            return None;
        }
        let first_contact = pair(a, contacts, faces)?;
        let first_unresolved = pair(b, unresolved, faces)?;
        if a == b && a != INVALID
            || [first_contact, first_unresolved]
                .into_iter()
                .flatten()
                .any(|p| p.contains(&c))
        {
            return None;
        }
        Some(Self {
            status,
            epoch,
            faces,
            tested,
            contacts,
            unresolved,
            skipped,
            first_contact,
            first_unresolved,
            first_skipped: (c != INVALID).then_some(c),
        })
    }
}
