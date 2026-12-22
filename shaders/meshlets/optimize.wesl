//! Reorder the triangles and vertices of a meshlet so that neighbors sit close
//! together. Hardware can draw the result faster, and it compresses better. The
//! surface stays the same.

// Provenance: ported from meshopt_optimizeMeshletLevel in meshoptimizer's
// src/meshletutils.cpp at level 1, MIT. See THIRD_PARTY_NOTICES. The order must
// match exactly, because the compressed size depends on it.
import package::mesh::layout::EditWords;
import package::meshlets::layout::{Meshlet, unpack_triangle, MESHLET_MAX_VERTICES, MESHLET_MAX_TRIANGLES};

// A vertex counts as recent for this many triangles after its last use.
const RECENT = 3u;

/// Reorders one meshlet in place. A triangle may start at a different corner, but
/// keeps its winding. Every triangle must refer to entries of the vertex list, and
/// every entry must be used. A meshlet with more than 256 triangles or vertices is
/// left as it is. Lanes may call this independently, each for a different meshlet.
public fn optimize_meshlet(vertices: EditWords, triangles: EditWords, meshlet: Meshlet) {
    if meshlet.triangle_count > MESHLET_MAX_TRIANGLES || meshlet.vertex_count > MESHLET_MAX_VERTICES { return; }
    // Small arrays matter here, because each lane has its own copy in slow memory.
    var faces: array<u32, MESHLET_MAX_TRIANGLES>;
    // When each vertex was last used, in the low 16 bits, and how many triangles
    // still need it, in the high ones. The original keeps both in 8 bits, and
    // wraps around.
    var state: array<u32, MESHLET_MAX_VERTICES>;
    let count = meshlet.triangle_count;
    for (var f = 0u; f < count; f++) {
        faces[f] = (*triangles)[meshlet.first_triangle + f];
        let v = unpack_triangle(faces[f]);
        for (var k = 0u; k < 3u; k++) { state[v[k]] = (state[v[k]] + 0x10000u) & 0xff00ffu; }
    }

    // Pick each next triangle, and move the ones before it back by one.
    var now = 128u;
    for (var i = 0u; i < count; i++) {
        var next = i;
        var best = -1;
        for (var j = i; j < count; j++) {
            let v = unpack_triangle(faces[j]);
            let states = vec3u(state[v.x], state[v.y], state[v.z]);
            let age = (vec3u(now) - states) & vec3u(255u);
            let shared_corners = dot(vec3u(age < vec3u(RECENT)), vec3u(1u));
            let needed = states >> vec3u(16u);
            let least = min(needed.x, min(needed.y, needed.z));
            let near = i32(shared_corners * 1024u + 1023u) - i32(age.x + age.y + age.z);
            let score = near * 256 + 255 - i32(least);
            if score > best {
                best = score;
                next = j;
            }
            if shared_corners >= 2u { break; }
        }
        let chosen = faces[next];
        for (var j = next; j > i; j--) { faces[j] = faces[j - 1u]; }
        faces[i] = chosen;
        let v = unpack_triangle(chosen);
        now = (now + 1u) & 255u;
        for (var k = 0u; k < 3u; k++) { state[v[k]] = ((state[v[k]] - 0x10000u) & 0xff0000u) | now; }
    }

    // Rotate triangles so that new vertices follow each other, and so that the
    // edge shared with a later triangle is one that a strip can reuse.
    for (var v = 0u; v < MESHLET_MAX_VERTICES; v++) { state[v] = 0u; }
    for (var i = 0u; i < count; i++) {
        let v = unpack_triangle(faces[i]);
        let seen = vec3<bool>(state[v.x] != 0u, state[v.y] != 0u, state[v.z] != 0u);
        var turned = v;
        if !seen.x && seen.y && !seen.z {
            turned = v.yzx;
        } else if !any(seen) {
            var shares = vec3<bool>();
            for (var j = i + 1u; j < count && j <= i + RECENT; j++) {
                let other = unpack_triangle(faces[j]);
                shares.x |= has_edge(other, v.y, v.x);
                shares.y |= has_edge(other, v.z, v.y);
                shares.z |= has_edge(other, v.x, v.z);
            }
            if shares.x && !shares.y {
                turned = v.yzx;
            } else if (shares.x && !shares.z) || (!shares.x && shares.y && !shares.z) {
                turned = v.zxy;
            }
        }
        faces[i] = dot(turned, vec3u(1u, 1u << 8u, 1u << 16u));
        for (var k = 0u; k < 3u; k++) { state[v[k]] = 1u; }
    }

    // Number the vertices by first use. `state` now holds the new number plus one.
    for (var v = 0u; v < MESHLET_MAX_VERTICES; v++) { state[v] = 0u; }
    var list: array<u32, MESHLET_MAX_VERTICES>;
    var total = 0u;
    for (var f = 0u; f < count; f++) {
        let v = unpack_triangle(faces[f]);
        var packed = 0u;
        for (var k = 0u; k < 3u; k++) {
            if state[v[k]] == 0u {
                list[total] = (*vertices)[meshlet.first_vertex + v[k]];
                total++;
                state[v[k]] = total;
            }
            packed |= (state[v[k]] - 1u) << (8u * k);
        }
        (*triangles)[meshlet.first_triangle + f] = packed;
    }
    for (var i = 0u; i < total; i++) { (*vertices)[meshlet.first_vertex + i] = list[i]; }
}

fn has_edge(v: vec3u, a: u32, b: u32) -> bool {
    return (v.x == a && v.y == b) || (v.y == a && v.z == b) || (v.z == a && v.x == b);
}
