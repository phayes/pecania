//! Rows and results of [`super::gpu::Runtime::encode_meshlets`] and
//! [`super::gpu::Runtime::decode_meshlets`].
use super::report::decode_words;

/// Where one encoded meshlet is, and its size once decoded. This is a row of the
/// table that comes with the encoded bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "workgroup-gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct EncodedMeshlet {
    /// First u32 word of its bytes.
    pub first_word: u32,
    /// Its exact size in bytes. The last word can have up to three more.
    pub bytes: u32,
    /// Length of its vertex list.
    pub vertex_count: u32,
    /// Number of triangles.
    pub triangle_count: u32,
}

/// Whether a meshlet could be decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodeStatus {
    /// Its vertex list and triangles are written. This does not prove that the data
    /// was intact, because some damage goes unnoticed.
    Decoded,
    /// Its row or its bytes are damaged, or a list does not fit in its buffer. Do
    /// not use its vertex list and triangles.
    Damaged,
}

impl DecodeStatus {
    /// Size of one status in the output buffer.
    pub const BYTES: usize = 4;

    /// Decodes one little-endian status. Returns `None` for one that was never
    /// written.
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
