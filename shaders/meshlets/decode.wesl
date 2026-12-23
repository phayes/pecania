//! Restore a meshlet's vertex list and triangles from compressed data.
//! Decode one meshlet per lane from `encode_meshlet` in `meshlets::encode`.
//! Damaged input cannot cause out-of-bounds access, but some damage goes undetected.

// Provenance: ported from meshopt_decodeMeshlet in meshoptimizer's
// src/meshletcodec.cpp and demo/meshletdec.slang, MIT. See THIRD_PARTY_NOTICES.
import package::mesh::layout::EditWords;
import package::meshlets::internal::stream::{code_bytes, control_bytes, tail_bytes};
import package::meshlets::layout::{MESHLET_MAX_TRIANGLES, MESHLET_MAX_VERTICES};

/// Location in the compressed stream and list sizes needed for decoding.
public struct EncodedMeshlet {
    /// Index of the first u32 word in the stream.
    first_word: u32,
    /// Exact byte count, excluding unused bytes in the last word.
    bytes: u32,
    /// Length of its vertex list.
    vertex_count: u32,
    /// Number of triangles.
    triangle_count: u32,
}

// Cursor over the variable-length vertex steps and triangle corners.
struct Reader {
    // Its first byte.
    begin: u32,
    // Count from `begin` so that reading past the payload on damaged input cannot
    // overflow the cursor.
    at: u32,
    end: u32,
}

/// Writes the vertex list at `first_vertex` and packed triangles at `first_triangle`,
/// both in u32 words. Give each lane separate output ranges. Triangles keep their
/// winding but may start at a different corner.
///
/// Returns false without writing if either count exceeds 256, a range falls outside its
/// buffer, the input extends beyond the first 2^32 bytes, or the fixed sections do not
/// fit. Later checks can fail after writing. Discard both lists on any failure.
///
/// A true result cannot confirm the byte count or detect all damage. For untrusted
/// input, verify a checksum or check the decoded vertex numbers and local indices
/// before using them.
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

// Read up to four bytes, low byte first. Count missing bytes as zeros so the final
// length check catches the overrun.
fn take(stream: ptr<storage, array<u32>, read>, reader: ptr<function, Reader>, count: u32) -> u32 {
    var value = 0u;
    for (var k = 0u; k < count; k++) {
        let at = (*reader).at + k;
        if at < (*reader).end { value |= byte_at(stream, (*reader).begin + at) << (8u * k); }
    }
    (*reader).at += count;
    return value;
}
