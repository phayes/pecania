// Test support for the flat mesh tests: builds a one-mesh packed buffer from
// triangles on the GPU, with the same edge numbering as the Rust builder
// (edges in the order the faces first use them).
import mopmesh::workgroup::layout::{
    INVALID, MESH_MAGIC, MESH_LAYOUT_VERSION, HEADER_WORDS, DESC_WORDS, MeshWords,
};

// Where the single mesh's relations start: right after its descriptor.
const FIRST_RELATION: u32 = 24u;

// Writes a packed buffer holding one mesh with `vertex_count` vertices and
// the `face_count` triangles stored as three words each in `tris`. Edge
// capacity is three per face, so unused edge rows follow the used ones; the
// buffer must hold `24 + 15 * face_count + vertex_count` words, already
// filled with INVALID. VE follows the Rust builder's rule: a vertex's lowest
// edge, or for a boundary vertex its boundary edge with a face on its side.
// Run from one lane. Claim and edit bases are zero.
fn build_mesh(mesh: MeshWords, tris: ptr<storage, array<u32>, read_write>, face_count: u32, vertex_count: u32) {
    // Header and descriptor, with the edge count filled in at the end.
    let ecap = 3u * face_count;
    let ev = FIRST_RELATION;
    let fe = ev + 2u * ecap;
    let ef = fe + 3u * face_count;
    let ve = ef + 2u * ecap;
    let total = ve + vertex_count;
    let header = array(MESH_MAGIC, MESH_LAYOUT_VERSION, total, 1u, HEADER_WORDS, DESC_WORDS, 0u, 0u);
    for (var i = 0u; i < 8u; i++) {
        (*mesh)[i] = header[i];
    }
    let desc = array(
        ev, fe, ef, vertex_count, 0u, face_count, vertex_count, ecap, face_count,
        0u, 0u, 0u, 0u, 0u, 0u, ve,
    );
    for (var i = 0u; i < 16u; i++) {
        (*mesh)[HEADER_WORDS + i] = desc[i];
    }

    // Each directed edge reuses an edge stored the other way, or adds one.
    var edges = 0u;
    for (var f = 0u; f < face_count; f++) {
        for (var i = 0u; i < 3u; i++) {
            let tail = (*tris)[3u * f + i];
            let head = (*tris)[3u * f + (i + 1u) % 3u];
            var edge = INVALID;
            for (var e = 0u; e < edges; e++) {
                if (*mesh)[ev + 2u * e] == head && (*mesh)[ev + 2u * e + 1u] == tail {
                    edge = e;
                }
            }
            var reversed = 1u;
            if edge == INVALID {
                edge = edges;
                edges++;
                reversed = 0u;
                (*mesh)[ev + 2u * edge] = tail;
                (*mesh)[ev + 2u * edge + 1u] = head;
            }
            (*mesh)[fe + 3u * f + i] = (edge << 1u) | reversed;
            (*mesh)[ef + 2u * edge + reversed] = f;
        }
    }
    (*mesh)[HEADER_WORDS + 4u] = edges;

    // VE: each vertex's lowest edge, then for a boundary vertex the boundary
    // edge whose one face starts the edge there.
    for (var e = 0u; e < edges; e++) {
        for (var end = 0u; end < 2u; end++) {
            let v = (*mesh)[ev + 2u * e + end];
            if (*mesh)[ve + v] == INVALID {
                (*mesh)[ve + v] = (e << 1u) | end;
            }
        }
    }
    for (var e = 0u; e < edges; e++) {
        let missing = vec2((*mesh)[ef + 2u * e] == INVALID, (*mesh)[ef + 2u * e + 1u] == INVALID);
        if missing.x != missing.y {
            let end = select(0u, 1u, missing.x);
            (*mesh)[ve + (*mesh)[ev + 2u * e + end]] = (e << 1u) | end;
        }
    }
}

// Writes the triangles of an `n` x `n` vertex grid into `tris`, vertex
// `x + n * y`, two per square: (a, a + 1, a + n) and (a + 1, a + n + 1,
// a + n). Returns the triangle count.
fn grid_triangles(tris: ptr<storage, array<u32>, read_write>, n: u32) -> u32 {
    var f = 0u;
    for (var y = 0u; y + 1u < n; y++) {
        for (var x = 0u; x + 1u < n; x++) {
            let a = x + n * y;
            let t = array(a, a + 1u, a + n, a + 1u, a + n + 1u, a + n);
            for (var i = 0u; i < 6u; i++) {
                (*tris)[6u * f + i] = t[i];
            }
            f++;
        }
    }
    return 2u * f;
}

@group(1) @binding(0) var<storage, read_write> support_mesh: array<u32>;
@group(1) @binding(1) var<storage, read_write> support_tris: array<u32>;

const TWO = array<u32, 6>(0u, 1u, 2u, 1u, 0u, 3u);

fn build_two() {
    for (var i = 0u; i < 6u; i++) { support_tris[i] = TWO[i]; }
    build_mesh(&support_mesh, &support_tris, 2u, 4u);
}

// The builder lays out two triangles as the Rust builder would, with one
// unused edge row: header, descriptor, then EV, FE, EF and VE. Every vertex
// is on the boundary, so each names the boundary edge leaving it.
@buffer(support_mesh, 64u, 0xffffffffu)
@buffer(support_tris, 8u, 0u)
@setup(build_two)
@expects(array<u32, 58>(
    0x4d4f504du, 2u, 58u, 1u, 8u, 16u, 0u, 0u,
    24u, 36u, 42u, 4u, 5u, 2u, 4u, 6u, 2u, 0u, 0u, 0u, 0u, 0u, 0u, 54u,
    0u, 1u, 1u, 2u, 2u, 0u, 0u, 3u, 3u, 1u, 0xffffffffu, 0xffffffffu,
    0u, 2u, 4u, 1u, 6u, 8u,
    0u, 1u, 0u, 0xffffffffu, 0u, 0xffffffffu, 1u, 0xffffffffu, 1u, 0xffffffffu, 0xffffffffu, 0xffffffffu,
    6u, 2u, 4u, 8u,
))
fn test_builder_writes_two_triangles() -> array<u32, 58> {
    var words: array<u32, 58>;
    for (var i = 0u; i < 58u; i++) {
        words[i] = support_mesh[i];
    }
    return words;
}

// Returns the mesh-local edge joining `u` and `v` in either order, or
// INVALID. Run after `build_mesh`.
fn find_edge(mesh: MeshWords, u: u32, v: u32) -> u32 {
    let d_ev = (*mesh)[HEADER_WORDS];
    let edges = (*mesh)[HEADER_WORDS + 4u];
    for (var e = 0u; e < edges; e++) {
        let a = (*mesh)[d_ev + 2u * e];
        let b = (*mesh)[d_ev + 2u * e + 1u];
        if (a == u && b == v) || (a == v && b == u) {
            return e;
        }
    }
    return INVALID;
}
