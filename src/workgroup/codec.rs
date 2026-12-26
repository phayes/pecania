//! Table entries and per-meshlet results for [`super::gpu::Runtime::encode_meshlets`] and
//! [`super::gpu::Runtime::decode_meshlets`].
use super::report::decode_words;

/// Whether a meshlet could be decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodeStatus {
    /// Both lists were written. Some damage can pass the decoder's checks.
    Decoded,
    /// The decoder rejected the table entry, stream or output ranges. Discard both lists.
    Damaged,
}

impl DecodeStatus {
    /// Size of one status in the output buffer.
    pub const BYTES: usize = 4;

    /// Reads one little-endian status. Returns `None` for an unwritten or unknown status or a
    /// slice of the wrong length.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        match decode_words(bytes)? {
            [1] => Some(Self::Decoded),
            [2] => Some(Self::Damaged),
            _ => None,
        }
    }
}

#[test]
fn an_unwritten_status_is_rejected() {
    let read = |word: u32| DecodeStatus::from_bytes(&word.to_le_bytes());
    assert_eq!(read(1), Some(DecodeStatus::Decoded));
    assert_eq!(read(2), Some(DecodeStatus::Damaged));
    assert_eq!((read(0), read(3)), (None, None));
    assert_eq!(DecodeStatus::from_bytes(&[1, 0]), None);
}
