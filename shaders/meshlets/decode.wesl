//! Restore meshlets that were compressed with
//! [`encode_meshlet`](package::meshlets::encode::encode_meshlet). Damaged input is
//! safe: it never causes a read or write out of range. It is often reported, but
//! not always.
//!
//! One lane decodes one meshlet.

// Provenance: ported from meshopt_decodeMeshlet in meshoptimizer's
// src/meshletcodec.cpp and demo/meshletdec.slang, MIT. See THIRD_PARTY_NOTICES.
import package::mesh::layout::EditWords;
import package::meshlets::internal::stream::{code_bytes, control_bytes, tail_bytes};
import package::meshlets::layout::{MESHLET_MAX_TRIANGLES, MESHLET_MAX_VERTICES};

/// Where one encoded meshlet is, and its size once decoded.
public struct EncodedMeshlet {
    /// First word of its bytes.
    first_word: u32,
    /// Its exact size in bytes.
    bytes: u32,
    /// Length of its vertex list.
    vertex_count: u32,
    /// Number of triangles.
    triangle_count: u32,
}

// The part of a meshlet's bytes whose length varies.
struct Reader {
    // Its first byte.
    begin: u32,
    // The next byte and the end, counted from `begin`. Damaged data can move `at`
    // past the end, and counting from the start of the buffer could then overflow.
    at: u32,
    end: u32,
}

/// Decodes one meshlet. Writes its vertex list from `first_vertex` and its packed
/// triangles from `first_triangle`. Each triangle has the same corners and winding as
/// before, but may start at another corner.
///
/// Returns false if the counts are too large, a range does not fit in its buffer, or
/// the contents do not add up to the given length. Rejecting the counts or a range
/// writes nothing. Otherwise the output of a failed call is garbage.
///
/// A result of true does not prove that the data is intact, not even that `bytes` is
/// right. Before trusting data from outside, compare a checksum of your own, or check
/// that the vertex numbers and corners are in range.
public fn decode_meshlet(
    encoded: EncodedMeshlet, stream: ptr<storage, array<u32>, read>,
    vertices: EditWords, first_vertex: u32, triangles: EditWords, first_triangle: u32,
) -> bool {
    let words = encoded.bytes / 4u + u32(encoded.bytes % 4u != 0u);
    if encoded.vertex_count > MESHLET_MAX_VERTICES || encoded.triangle_count > MESHLET_MAX_TRIANGLES
        || !range_fits(encoded.first_word, words, min(arrayLength(stream), 1u << 30u))
        || !range_fits(first_vertex, encoded.vertex_count, arrayLength(vertices))
        || !range_fits(first_triangle, encoded.triangle_count, arrayLength(triangles)) { return false; }
    let tail = tail_bytes(encoded.vertex_count, encoded.triangle_count);
    if encoded.bytes < tail { return false; }
    let begin = 4u * encoded.first_word;
    let end = begin + encoded.bytes;
    let codes = end - code_bytes(encoded.triangle_count);
    let control = codes - control_bytes(encoded.vertex_count);
    var reader = Reader(begin, 0u, encoded.bytes - tail);

    var last = 4294967295u;
    for (var i = 0u; i < encoded.vertex_count; i += 4u) {
        let bits = byte_at(stream, control + i / 4u);
        for (var k = 0u; k < 4u; k++) {
            let size = select(((bits >> k) & 1u) | ((bits >> (k + 3u)) & 2u), 4u, bits == 255u);
            let step = take(stream, &reader, size);
            last += ((step >> 1u) ^ (0u - (step & 1u))) + 1u;
            if i + k < encoded.vertex_count { (*vertices)[first_vertex + i + k] = last; }
        }
    }

    // The last three triangles, the newest first.
    var recent = vec3u();
    var next = 0u;
    for (var t = 0u; t < encoded.triangle_count; t++) {
        let code = (byte_at(stream, codes + t / 2u) >> (4u * (t % 2u))) & 15u;
        var corners: vec3u;
        if code < 12u {
            let near = recent[code / 4u];
            let old = vec3u(near, near >> 8u, near >> 16u) & vec3u(255u);
            let edge = select(old.xz, old.zy, (code & 2u) != 0u);
            let stored = take(stream, &reader, code & 1u);
            corners = vec3u(edge, select(next, stored, (code & 1u) != 0u));
            next += 1u - (code & 1u);
        } else {
            let count = code - 12u;
            let stored = take(stream, &reader, count);
            let known = vec3u(stored, stored >> 8u, stored >> 16u) & vec3u(255u);
            // New corners follow the stored ones.
            let fresh = vec3u(next) + vec3u(0u, 1u, 2u) - vec3u(count);
            corners = select(fresh, known, vec3u(0u, 1u, 2u) < vec3u(count));
            next += 3u - count;
        }
        let packed = (corners.x & 255u) | ((corners.y & 255u) << 8u) | ((corners.z & 255u) << 16u);
        (*triangles)[first_triangle + t] = packed;
        recent = vec3u(packed, recent.xy);
    }
    // An odd number of triangles leaves half a byte, which must be zero.
    let odd = encoded.triangle_count % 2u != 0u;
    return reader.at == reader.end && !(odd && byte_at(stream, end - 1u) > 15u);
}

fn range_fits(first: u32, count: u32, length: u32) -> bool {
    return first <= length && count <= length - first;
}

fn byte_at(stream: ptr<storage, array<u32>, read>, at: u32) -> u32 {
    return ((*stream)[at / 4u] >> (8u * (at % 4u))) & 255u;
}

// The next `count` bytes, the first one lowest. Bytes past the end are zero, but
// still count, so that the lengths no longer agree.
fn take(stream: ptr<storage, array<u32>, read>, reader: ptr<function, Reader>, count: u32) -> u32 {
    var value = 0u;
    for (var k = 0u; k < count; k++) {
        let at = (*reader).at + k;
        if at < (*reader).end { value |= byte_at(stream, (*reader).begin + at) << (8u * k); }
    }
    (*reader).at += count;
    return value;
}
