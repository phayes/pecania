//! Compress the vertex list and the triangles of a meshlet, usually to less than
//! half their size. Use it to store or stream meshlets. See
//! [`decode_meshlet`](package::meshlets::decode::decode_meshlet) for the way back.
//!
//! The format works best when consecutive triangles share edges and vertex numbers
//! rise in small steps. The meshlet builder in this package orders triangles that
//! way.
//!
//! One lane encodes one meshlet. Call [`encoded_bytes`] first to learn how much
//! room it needs, then [`encode_meshlet`].

// Provenance: ported from meshopt_encodeMeshlet in meshoptimizer's
// src/meshletcodec.cpp, MIT. See THIRD_PARTY_NOTICES. The bytes are identical.
import package::mesh::layout::EditWords;
import package::meshlets::internal::stream::{code_bytes, control_bytes, tail_bytes};
import package::meshlets::layout::{Meshlet, unpack_triangle};

alias Words = ptr<storage, array<u32>, read>;

/// Returns the encoded size of a meshlet in bytes, at most 1,984. The meshlet may
/// have at most 256 vertices and 256 triangles, and its lists must lie within
/// `vertices` and `triangles`.
public fn encoded_bytes(meshlet: Meshlet, vertices: Words, triangles: Words) -> u32 {
    var bytes = 0u;
    for (var i = 0u; i < meshlet.vertex_count; i += 4u) {
        let sizes = step_bytes(vertex_steps(meshlet, vertices, i));
        bytes += sizes.x + sizes.y + sizes.z + sizes.w;
    }
    var coder = Coder();
    for (var t = 0u; t < meshlet.triangle_count; t++) {
        bytes += encode_triangle(&coder, (*triangles)[meshlet.first_triangle + t]).extra_count;
    }
    return bytes + tail_bytes(meshlet.vertex_count, meshlet.triangle_count);
}

/// Encodes a meshlet into `stream`, starting at `first_word`, and returns its size
/// in bytes. Unused bytes of the last word become zero. The caller must reserve
/// [`encoded_bytes`], rounded up to whole words, and check the meshlet as described
/// there. The first byte is the lowest one of the first word.
public fn encode_meshlet(
    meshlet: Meshlet, vertices: Words, triangles: Words, stream: EditWords, first_word: u32,
) -> u32 {
    var writer = Writer(4u * first_word, 0u);
    for (var i = 0u; i < meshlet.vertex_count; i += 4u) {
        let steps = vertex_steps(meshlet, vertices, i);
        let sizes = step_bytes(steps);
        for (var k = 0u; k < 4u; k++) { put(stream, &writer, steps[k], sizes[k]); }
    }

    // Write the corners now and keep the codes, eight per word, for the end.
    var codes: array<u32, 32>;
    var coder = Coder();
    for (var t = 0u; t < meshlet.triangle_count; t++) {
        let encoded = encode_triangle(&coder, (*triangles)[meshlet.first_triangle + t]);
        put(stream, &writer, encoded.extra, encoded.extra_count);
        codes[t / 8u] |= encoded.code << (4u * (t % 8u));
    }

    let fixed = control_bytes(meshlet.vertex_count) + code_bytes(meshlet.triangle_count);
    for (var gap = fixed; gap < 16u; gap++) { put(stream, &writer, 0u, 1u); }
    for (var i = 0u; i < meshlet.vertex_count; i += 4u) {
        let steps = vertex_steps(meshlet, vertices, i);
        put(stream, &writer, control_byte(step_bytes(steps)), 1u);
    }
    for (var b = 0u; b < code_bytes(meshlet.triangle_count); b++) {
        put(stream, &writer, codes[b / 4u] >> (8u * (b % 4u)), 1u);
    }
    if writer.at % 4u != 0u { (*stream)[writer.at / 4u] = writer.word; }
    return writer.at - 4u * first_word;
}

struct Writer {
    // The next byte, counted from the start of the buffer.
    at: u32,
    // The bytes of the current word so far.
    word: u32,
}

fn put(stream: EditWords, writer: ptr<function, Writer>, bytes: u32, count: u32) {
    for (var k = 0u; k < count; k++) {
        let at = (*writer).at;
        (*writer).word |= ((bytes >> (8u * k)) & 255u) << (8u * (at % 4u));
        (*writer).at = at + 1u;
        if at % 4u == 3u {
            (*stream)[at / 4u] = (*writer).word;
            (*writer).word = 0u;
        }
    }
}

// How far four vertex numbers are from one more than the number before them. The
// lowest bit is the sign. Missing vertices give zero.
fn vertex_steps(meshlet: Meshlet, vertices: Words, first: u32) -> vec4u {
    var steps = vec4u();
    var last = 4294967295u;
    if first != 0u { last = (*vertices)[meshlet.first_vertex + first - 1u]; }
    for (var k = 0u; k < min(4u, meshlet.vertex_count - first); k++) {
        let vertex = (*vertices)[meshlet.first_vertex + first + k];
        let step = vertex - last - 1u;
        steps[k] = (step << 1u) ^ bitcast<u32>(bitcast<i32>(step) >> 31u);
        last = vertex;
    }
    return steps;
}

// The bytes each step takes. Three is the most for one of them alone, so a larger
// step gives all of them four. Four steps of three bytes also become four, because
// their control byte already has that meaning.
fn step_bytes(steps: vec4u) -> vec4u {
    let sizes = vec4u(steps > vec4u(0u)) + vec4u(steps > vec4u(255u)) + vec4u(steps > vec4u(65535u));
    let wide = any(steps > vec4u(16777215u)) || all(sizes == vec4u(3u));
    return select(sizes, vec4u(4u), wide);
}

fn control_byte(sizes: vec4u) -> u32 {
    let codes = min(sizes, vec4u(3u));
    let low = (codes & vec4u(1u)) << vec4u(0u, 1u, 2u, 3u);
    let high = (codes >> vec4u(1u)) << vec4u(4u, 5u, 6u, 7u);
    let bits = low | high;
    return bits.x | bits.y | bits.z | bits.w;
}

struct Coder {
    // The last three triangles, the newest first, with rotated corners.
    recent: array<u32, 3>,
    known: u32,
    // The lowest corner number that has not been used.
    next: u32,
}

struct TriangleCode {
    code: u32,
    // Corners to store, one byte each, the first one lowest.
    extra: u32,
    extra_count: u32,
}

// Codes 0 to 11 continue from one of the six newest edges. Codes 12 to 15 start
// over and store 0 to 3 corners.
fn encode_triangle(coder: ptr<function, Coder>, packed: u32) -> TriangleCode {
    let corners = unpack_triangle(packed);
    var result = TriangleCode();
    var turned = corners;
    let edge = shared_edge(coder, corners);
    if edge.x < 6u {
        turned = rotate(corners, edge.y);
        let stored = u32(turned.z != (*coder).next);
        (*coder).next += 1u - stored;
        result = TriangleCode(2u * edge.x + stored, turned.z, stored);
    } else {
        // Put the largest corner last. New corners get the next numbers in turn.
        turned = rotate(corners, turn_to_largest(corners));
        let next = (*coder).next;
        var stored = 3u;
        if all(turned == vec3u(next, next + 1u, next + 2u)) {
            stored = 0u;
        } else if all(turned.yz == vec2u(next, next + 1u)) {
            stored = 1u;
        } else if turned.z == next {
            stored = 2u;
        }
        (*coder).next = next + 3u - stored;
        result = TriangleCode(12u + stored, pack(turned), stored);
    }
    (*coder).recent[2] = (*coder).recent[1];
    (*coder).recent[1] = (*coder).recent[0];
    (*coder).recent[0] = pack(turned);
    (*coder).known = min((*coder).known + 1u, 3u);
    return result;
}

// The newest of the six recent edges that this triangle also has, and the corner
// where that edge starts. The edge number is 6 if there is none.
fn shared_edge(coder: ptr<function, Coder>, corners: vec3u) -> vec2u {
    for (var t = 0u; t < (*coder).known; t++) {
        let recent = unpack_triangle((*coder).recent[t]);
        let starts = vec2u(recent.x, recent.z);
        let ends = vec2u(recent.z, recent.y);
        for (var e = 0u; e < 2u; e++) {
            for (var k = 0u; k < 3u; k++) {
                if corners[k] == starts[e] && corners[(k + 1u) % 3u] == ends[e] { return vec2u(2u * t + e, k); }
            }
        }
    }
    return vec2u(6u, 0u);
}

fn pack(v: vec3u) -> u32 {
    return v.x | (v.y << 8u) | (v.z << 16u);
}

fn turn_to_largest(v: vec3u) -> u32 {
    if v.x > v.y && v.x > v.z { return 1u; }
    return select(0u, 2u, v.y > v.z);
}

fn rotate(v: vec3u, first: u32) -> vec3u {
    if first == 1u { return v.yzx; }
    return select(v, v.zxy, first == 2u);
}
