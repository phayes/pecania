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
    var faces: array<vec3u, MESHLET_MAX_TRIANGLES>;
    // When each vertex was last used, and how many triangles still need it. The
    // original keeps both in 8 bits, and wraps around.
    var used: array<u32, MESHLET_MAX_VERTICES>;
    var needed: array<u32, MESHLET_MAX_VERTICES>;
    let count = meshlet.triangle_count;
    for (var f = 0u; f < count; f++) {
        let v = unpack_triangle((*triangles)[meshlet.first_triangle + f]);
        faces[f] = v;
        for (var k = 0u; k < 3u; k++) { needed[v[k]] = (needed[v[k]] + 1u) & 255u; }
    }

    // Pick each next triangle, and move the ones before it back by one.
    var now = 128u;
    for (var i = 0u; i < count; i++) {
        var next = i;
        var best = -1;
        for (var j = i; j < count; j++) {
            let v = faces[j];
            let age = (vec3u(now) - vec3u(used[v.x], used[v.y], used[v.z])) & vec3u(255u);
            let shared_corners = dot(vec3u(age < vec3u(RECENT)), vec3u(1u));
            let least = min(needed[v.x], min(needed[v.y], needed[v.z]));
            let near = i32(shared_corners * 1024u + 1023u) - i32(age.x + age.y + age.z);
            let score = near * 256 + 255 - i32(least);
            if score > best {
                best = score;
                next = j;
            }
            if shared_corners >= 2u { break; }
        }
        let v = faces[next];
        for (var j = next; j > i; j--) { faces[j] = faces[j - 1u]; }
        faces[i] = v;
        now = (now + 1u) & 255u;
        for (var k = 0u; k < 3u; k++) {
            used[v[k]] = now;
            needed[v[k]] = (needed[v[k]] - 1u) & 255u;
        }
    }

    // Rotate triangles so that new vertices follow each other, and so that the
    // edge shared with a later triangle is one that a strip can reuse.
    for (var v = 0u; v < MESHLET_MAX_VERTICES; v++) { used[v] = 0u; }
    for (var i = 0u; i < count; i++) {
        let v = faces[i];
        let seen = vec3<bool>(used[v.x] != 0u, used[v.y] != 0u, used[v.z] != 0u);
        if !seen.x && seen.y && !seen.z {
            faces[i] = v.yzx;
        } else if !any(seen) {
            var shares = vec3<bool>();
            for (var j = i + 1u; j < count && j <= i + RECENT; j++) {
                shares.x |= has_edge(faces[j], v.y, v.x);
                shares.y |= has_edge(faces[j], v.z, v.y);
                shares.z |= has_edge(faces[j], v.x, v.z);
            }
            if shares.x && !shares.y {
                faces[i] = v.yzx;
            } else if (shares.x && !shares.z) || (!shares.x && shares.y && !shares.z) {
                faces[i] = v.zxy;
            }
        }
        for (var k = 0u; k < 3u; k++) { used[v[k]] = 1u; }
    }

    // Number the vertices by first use. `used` now holds the new number plus one,
    // and `needed` the reordered list.
    for (var v = 0u; v < MESHLET_MAX_VERTICES; v++) { used[v] = 0u; }
    var total = 0u;
    for (var f = 0u; f < count; f++) {
        var packed = 0u;
        for (var k = 0u; k < 3u; k++) {
            let v = faces[f][k];
            if used[v] == 0u {
                needed[total] = (*vertices)[meshlet.first_vertex + v];
                total++;
                used[v] = total;
            }
            packed |= (used[v] - 1u) << (8u * k);
        }
        (*triangles)[meshlet.first_triangle + f] = packed;
    }
    for (var i = 0u; i < total; i++) { (*vertices)[meshlet.first_vertex + i] = needed[i]; }
}

fn has_edge(v: vec3u, a: u32, b: u32) -> bool {
    return (v.x == a && v.y == b) || (v.y == a && v.z == b) || (v.z == a && v.x == b);
}
