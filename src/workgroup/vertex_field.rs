//! Decode GPU reports for vertex normals, smoothing and curvature.
use super::report::decode_words;

/// Indicates whether the output buffer is ready to read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum VertexFieldStatus {
    /// The pass finished. Some individual measurements may still be undefined.
    Ready,
    /// The pass could not use its inputs. Check the reports from
    /// [`edges`](super::gpu::VertexFansPass::edges) and
    /// [`corners`](super::gpu::VertexFansPass::corners)
    /// for problems with the triangle list.
    InvalidInput,
    /// The area sum for a normal or a smoothed position contains NaN or infinity. Check the
    /// coordinates of `vertex` and its neighbors.
    NonFinite { vertex: u32 },
    /// More than 1,048,576 triangle corners refer to `vertex`. Repeated indices count separately.
    TooManyFaces { vertex: u32 },
}

/// Reports the outcome of a [vertex calculation](super::gpu::VertexFieldPass). Use the output only
/// when the status is [`Ready`](VertexFieldStatus::Ready). For vertex errors, the report
/// identifies the lowest affected index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexFieldReport {
    pub status: VertexFieldStatus,
    /// Number of vertices with usable faces but no reliable normal or curvature. Isolated vertices
    /// do not count. This is zero after smoothing or a failed pass.
    pub undefined: u32,
}

impl VertexFieldReport {
    pub const BYTES: usize = 16;

    /// Decodes exactly 16 little-endian bytes. Returns `None` for an unwritten report, an unknown
    /// status or fields inconsistent with the status.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let [code, undefined, bad, 0] = decode_words(bytes)? else {
            return None;
        };
        let status = match (code, bad) {
            (1, u32::MAX) => VertexFieldStatus::Ready,
            (2, _) => VertexFieldStatus::InvalidInput,
            (3 | 4, u32::MAX) => return None,
            (3, vertex) => VertexFieldStatus::NonFinite { vertex },
            (4, vertex) => VertexFieldStatus::TooManyFaces { vertex },
            _ => return None,
        };
        let live = status == VertexFieldStatus::Ready;
        (live || undefined == 0).then_some(Self { status, undefined })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use VertexFieldStatus::*;

    #[test]
    fn reports_decode_or_are_refused() {
        let decode = |words: [u32; 4]| {
            let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
            VertexFieldReport::from_bytes(&bytes).map(|report| (report.status, report.undefined))
        };
        const NONE: u32 = u32::MAX;
        assert_eq!(decode([1, 7, NONE, 0]), Some((Ready, 7)));
        assert_eq!(decode([2, 0, NONE, 0]), Some((InvalidInput, 0)));
        assert_eq!(decode([3, 0, 5, 0]), Some((NonFinite { vertex: 5 }, 0)));
        assert_eq!(decode([4, 0, 0, 0]), Some((TooManyFaces { vertex: 0 }, 0)));

        // Reject blank reports, missing or unexpected vertex indices, undefined counts on failure
        // and nonzero padding.
        for words in [
            [0; 4],
            [3, 0, NONE, 0],
            [1, 0, 5, 0],
            [2, 1, NONE, 0],
            [1, 0, NONE, 1],
        ] {
            assert_eq!(decode(words), None);
        }
    }
}
