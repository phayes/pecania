//! Vertex identity for [super::gpu::Runtime::weld].
use super::report::decode_words;

/// Equivalence relation on 16-byte input rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum WeldBy {
    /// Finite xyz floats, treating both signs of zero as equal. Ignore w.
    #[default]
    Position = 0,
    /// Also require the same 32 bits in w, for instance a seam or shell ID.
    PositionAndTag = 1,
    /// Match all 128 bits, for instance three integer cell IDs and a material.
    Key = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeldStatus {
    /// Both maps and the unique prefix are ready.
    Welded,
    /// Unknown mode or an out-of-bounds range.
    InvalidInput,
    /// Position includes a NaN or infinity.
    NonFinite,
    /// The hash table probe budget ran out. No partial results are live.
    ProbeLimit,
    /// Insufficient workgroup scratch.
    Scratch,
}

/// Only [WeldStatus::Welded] makes either map and the unique rows live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeldReport {
    pub status: WeldStatus,
    /// Requested input count, even on failure.
    pub rows: u32,
    /// Unique prefix length, zero on failure.
    pub vertices: u32,
    /// First failing row on a nonfinite coordinate or exhausted hash probe.
    pub first_bad: Option<u32>,
}
impl WeldReport {
    pub const BYTES: usize = 16;
    /// Decode one little-endian report. Unwritten or inconsistent rows return `None`.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let [code, rows, vertices, bad] = decode_words(bytes)?;
        let first_bad = (bad != u32::MAX).then_some(bad);
        use WeldStatus::*;
        let status = match code {
            1 if vertices <= rows && (rows == 0) == (vertices == 0) => Welded,
            2 => InvalidInput,
            3 if bad < rows => NonFinite,
            4 if bad < rows => ProbeLimit,
            5 => Scratch,
            _ => return None,
        };
        if (vertices != 0 && status != Welded)
            || (first_bad.is_some() != matches!(status, NonFinite | ProbeLimit))
        {
            return None;
        }
        Some(Self {
            status,
            rows,
            vertices,
            first_bad,
        })
    }
}

#[test]
fn weld_reports_require_consistent_live_counts_and_failures() {
    let read = |words: [u32; 4]| WeldReport::from_bytes(words.map(u32::to_le_bytes).as_flattened());
    let none = u32::MAX;
    assert_eq!(read([1, 0, 0, none]).unwrap().status, WeldStatus::Welded);
    assert_eq!(read([3, 7, 0, 6]).unwrap().first_bad, Some(6));
    for invalid in [
        [0; 4],
        [1, 2, 3, none],
        [1, 2, 0, none],
        [3, 7, 0, 7],
        [5, 2, 1, none],
        [4, 2, 0, none],
    ] {
        assert!(read(invalid).is_none());
    }
}
