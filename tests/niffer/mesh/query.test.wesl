// Use `support::mesh::build_mesh` during setup to build small test meshes.
// Check one step across an edge in a walk around a vertex, then test
// which vertices, edges and faces are connected.
import pecania::mesh::layout::{INVALID, MeshDesc, mesh_desc, edge_vertices};
import pecania::mesh::fan::{
    FAN_EDGE_CROSSED, FAN_EDGE_BOUNDARY, FAN_EDGE_BAD_EDGE, FAN_EDGE_BAD_FACE, fan_edge,
};
import pecania::mesh::query::{
    VERTEX_FAN_WALKING, VERTEX_FAN_DONE, VERTEX_FAN_BROKEN, VERTEX_FAN_LIMIT, VertexFan,
    vertex_fan_begin, vertex_fan_from_seed, vertex_fan_next, vertex_valence, vertex_is_boundary,
    edge_is_boundary, edge_diamond, face_neighbours, face_corners,
};
import package::support::mesh::{build_mesh, find_edge};

@group(1) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(1) @binding(1) var<storage, read_write> tris: array<u32>;

// Two triangles sharing edge 0, which runs 0 -> 1: (0, 1, 2) and (1, 0, 3),
// with a fifth vertex, 4, that no face uses.
const TWO = array<u32, 6>(0u, 1u, 2u, 1u, 0u, 3u);
fn two_triangles() {
    for (var i = 0u; i < 6u; i++) { tris[i] = TWO[i]; }
    build_mesh(&mesh, &tris, 2u, 5u);
}

// A 4 x 4 vertex grid: vertex `x + 4y`, two triangles per square, 33 edges.
// Vertex 5 is interior with six edges; vertex 1 is on the boundary with four.
fn grid4() {
    var f = 0u;
    for (var y = 0u; y < 3u; y++) {
        for (var x = 0u; x < 3u; x++) {
            let a = x + 4u * y;
            let t = array(a, a + 1u, a + 4u, a + 1u, a + 5u, a + 4u);
            for (var i = 0u; i < 6u; i++) { tris[6u * f + i] = t[i]; }
            f++;
        }
    }
    build_mesh(&mesh, &tris, 18u, 16u);
}

// What a whole walk met: how it ended, its steps, the sum of the far ends,
// the faces met, the steps with no face after them, and the first and last
// far ends.
struct Walk {
    state: u32,
    steps: u32,
    far_sum: u32,
    faces: u32,
    open: u32,
    first_far: u32,
    last_far: u32,
}

fn walk(fan_start: VertexFan, d: MeshDesc) -> Walk {
    var w = Walk(0u, 0u, 0u, 0u, 0u, INVALID, INVALID);
    var fan = fan_start;
    loop {
        fan = vertex_fan_next(&mesh, d, fan);
        if fan.state != VERTEX_FAN_WALKING {
            break;
        }
        w.far_sum += fan.far;
        w.faces += select(1u, 0u, fan.face == INVALID);
        w.open += select(0u, 1u, fan.face == INVALID);
        if w.first_far == INVALID {
            w.first_far = fan.far;
        }
        w.last_far = fan.far;
    }
    w.state = fan.state;
    w.steps = fan.steps;
    return w;
}

fn walk_words(w: Walk) -> array<u32, 7> {
    return array(w.state, w.steps, w.far_sum, w.faces, w.open, w.first_far, w.last_far);
}

// One step each way from vertex 0's word for edge 0, then a boundary side,
// then an edge past the count.
@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 64u, 0u)
@setup(two_triangles)
@expects(array<u32, 9>(0u, 0u, 5u, 1u, 0u, 1u, 6u, 1u, 2u))
fn test_fan_edge_steps_both_ways() -> array<u32, 9> {
    let d = mesh_desc(&mesh, 0u);
    let forward = fan_edge(&mesh, d, 0u, true);
    let backward = fan_edge(&mesh, d, 0u, false);
    return array(
        forward.state, forward.face, forward.next, forward.far,
        backward.state, backward.face, backward.next,
        fan_edge(&mesh, d, 2u, false).state, fan_edge(&mesh, d, d.edge_count << 1u, true).state,
    );
}

// A face that does not hold the edge as EF says is a bad face; so is one
// past the face count.
@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 64u, 0u)
@setup(two_triangles)
@expects(array<u32, 2>(3u, 3u))
fn test_fan_edge_reports_a_bad_face() -> array<u32, 2> {
    let d = mesh_desc(&mesh, 0u);
    mesh[d.ef] = 1u;
    let wrong = fan_edge(&mesh, d, 0u, true).state;
    mesh[d.ef] = 2u;
    return array(wrong, fan_edge(&mesh, d, 0u, true).state);
}

// Interior vertex 5 of the grid: six edges to 1, 2, 4, 6, 8 and 9, six faces,
// a closed fan.
@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 128u, 0u)
@setup(grid4)
@expects(array<u32, 9>(1u, 6u, 30u, 6u, 0u, 6u, 0u, 6u, 6u))
fn test_walk_around_an_interior_vertex() -> array<u32, 9> {
    let d = mesh_desc(&mesh, 0u);
    let w = walk_words(walk(vertex_fan_begin(&mesh, d, 5u, 64u), d));
    let seed_edge = find_edge(&mesh, 5u, 9u);
    let seed = (seed_edge << 1u) | select(1u, 0u, edge_vertices(&mesh, d, seed_edge).x == 5u);
    return array(
        w[0], w[1], w[2], w[3], w[4], vertex_valence(&mesh, d, 5u, 64u),
        select(0u, 1u, vertex_is_boundary(&mesh, d, 5u)),
        // From any other seed, the same six edges.
        walk(vertex_fan_from_seed(5u, seed, 64u), d).steps,
        vertex_valence(&mesh, d, 5u, 6u),
    );
}

// Boundary vertex 1: edges to 0, 2, 4 and 5 and three faces. The walk
// starts at the boundary edge 1 -> 2 and ends at the boundary edge 0 -> 1,
// whose step has no face after it.
@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 128u, 0u)
@setup(grid4)
@expects(array<u32, 9>(1u, 4u, 11u, 3u, 1u, 2u, 0u, 1u, 1u))
fn test_walk_around_a_boundary_vertex() -> array<u32, 9> {
    let d = mesh_desc(&mesh, 0u);
    let w = walk_words(walk(vertex_fan_begin(&mesh, d, 1u, 64u), d));
    return array(
        w[0], w[1], w[2], w[3], w[4], w[5], w[6],
        select(0u, 1u, vertex_is_boundary(&mesh, d, 1u)),
        select(0u, 1u, vertex_is_boundary(&mesh, d, 0u)),
    );
}

// The isolated vertex 4 is done at once with no edges; vertex 5, past the
// vertex count, is broken; and a limit of three on six edges stops at three.
@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 64u, 0u)
@setup(two_triangles)
@expects(array<u32, 7>(1u, 0u, 0u, 0u, 2u, 0xffffffffu, 0u))
fn test_walks_with_no_edges_or_no_vertex() -> array<u32, 7> {
    let d = mesh_desc(&mesh, 0u);
    let isolated = walk(vertex_fan_begin(&mesh, d, 4u, 64u), d);
    let missing = walk(vertex_fan_begin(&mesh, d, 5u, 64u), d);
    return array(
        isolated.state, isolated.steps, vertex_valence(&mesh, d, 4u, 64u),
        select(0u, 1u, vertex_is_boundary(&mesh, d, 4u)),
        missing.state, vertex_valence(&mesh, d, 5u, 64u),
        select(0u, 1u, vertex_is_boundary(&mesh, d, 5u)),
    );
}

@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 128u, 0u)
@setup(grid4)
@expects(array<u32, 3>(3u, 3u, 0xffffffffu))
fn test_walk_stops_at_its_limit() -> array<u32, 3> {
    let d = mesh_desc(&mesh, 0u);
    let w = walk(vertex_fan_begin(&mesh, d, 5u, 3u), d);
    return array(w.state, w.steps, vertex_valence(&mesh, d, 5u, 5u));
}

// Relations that disagree end a walk broken: a VE word naming an edge not at
// the vertex, an EF word past the face count, and an EV word past the
// vertex count at the far end.
@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 128u, 0u)
@setup(grid4)
@expects(array<u32, 6>(2u, 0u, 2u, 2u, 1u, 6u))
fn test_walk_breaks_on_relations_that_disagree() -> array<u32, 6> {
    let d = mesh_desc(&mesh, 0u);
    var out: array<u32, 6>;

    // VE of 5 naming edge 0 -> 1, which is not at 5.
    let kept = mesh[d.ve + 5u];
    mesh[d.ve + 5u] = (find_edge(&mesh, 0u, 1u) << 1u);
    let wrong = walk(vertex_fan_begin(&mesh, d, 5u, 64u), d);
    out[0] = wrong.state;
    out[1] = wrong.steps;
    mesh[d.ve + 5u] = kept;

    // The face after 5 -> 6 past the face count.
    let edge = find_edge(&mesh, 5u, 6u);
    let end = select(1u, 0u, edge_vertices(&mesh, d, edge).x == 5u);
    let face = mesh[d.ef + 2u * edge + end];
    mesh[d.ef + 2u * edge + end] = d.face_count;
    out[2] = walk(vertex_fan_begin(&mesh, d, 5u, 64u), d).state;
    mesh[d.ef + 2u * edge + end] = face;

    // The far end of 5 -> 6 past the vertex count.
    mesh[d.ev + 2u * edge + 1u - end] = d.vertex_count;
    out[3] = walk(vertex_fan_begin(&mesh, d, 5u, 64u), d).state;
    mesh[d.ev + 2u * edge + 1u - end] = 6u;

    // Restored, the walk is done again with six edges.
    let restored = walk(vertex_fan_begin(&mesh, d, 5u, 64u), d);
    out[4] = restored.state;
    out[5] = restored.steps;
    return out;
}

// A loop that never comes back to its first edge. Around vertex 5, with
// edges w0, w1, w2, w3, ... in walk order, the face after w2 is changed to
// lead back to w1 by giving it the FE word w1 reversed, which the face
// before w1 also holds. The walk then cycles w1, w2, w1, ... and is stopped
// by the edge count (33) when the limit is larger, by the limit otherwise.
@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 128u, 0u)
@setup(grid4)
@expects(array<u32, 4>(2u, 33u, 3u, 10u))
fn test_walk_that_never_returns_is_stopped() -> array<u32, 4> {
    let d = mesh_desc(&mesh, 0u);

    // The first four words of the walk, and the face after the third.
    var words: array<u32, 4>;
    var face_after_w2 = INVALID;
    var fan = vertex_fan_begin(&mesh, d, 5u, 64u);
    for (var i = 0u; i < 4u; i++) {
        fan = vertex_fan_next(&mesh, d, fan);
        let end = select(1u, 0u, edge_vertices(&mesh, d, fan.edge).x == 5u);
        words[i] = (fan.edge << 1u) | end;
        if i == 2u {
            face_after_w2 = fan.face;
        }
    }

    // In that face, the word for w3 reversed becomes w1 reversed.
    for (var slot = 0u; slot < 3u; slot++) {
        let at = d.fe + 3u * face_after_w2 + slot;
        if mesh[at] == (words[3] ^ 1u) {
            mesh[at] = words[1] ^ 1u;
        }
    }
    let unlimited = walk(vertex_fan_begin(&mesh, d, 5u, 1000u), d);
    let limited = walk(vertex_fan_begin(&mesh, d, 5u, 10u), d);
    return array(unlimited.state, unlimited.steps, limited.state, limited.steps);
}

// One triangle, (0, 1, 2).
fn one_triangle() {
    for (var i = 0u; i < 3u; i++) { tris[i] = i; }
    build_mesh(&mesh, &tris, 1u, 3u);
}

// Sets to `0xfffffffe` the FE word, in the face after `v`'s VE edge, of the
// edge before that one, so the walk's first crossing leads to the edge
// word `INVALID`.
fn break_first_crossing(d: MeshDesc, v: u32) {
    let word = mesh[d.ve + v];
    let edge = word >> 1u;
    let face = mesh[d.ef + 2u * edge + (word & 1u)];
    for (var slot = 0u; slot < 3u; slot++) {
        if mesh[d.fe + 3u * face + slot] == word {
            mesh[d.fe + 3u * face + (slot + 2u) % 3u] = 0xfffffffeu;
        }
    }
}

// A crossing whose next edge word is `INVALID` ends the walk broken, not
// done, on a boundary vertex of one triangle and on an interior vertex of
// the grid alike; valence is `INVALID`.
@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 64u, 0u)
@setup(one_triangle)
@expects(array<u32, 3>(2u, 0u, 0xffffffffu))
fn test_walk_breaks_when_a_crossing_leads_to_invalid() -> array<u32, 3> {
    let d = mesh_desc(&mesh, 0u);
    break_first_crossing(d, 0u);
    let w = walk(vertex_fan_begin(&mesh, d, 0u, 64u), d);
    return array(w.state, w.steps, vertex_valence(&mesh, d, 0u, 64u));
}

@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 128u, 0u)
@setup(grid4)
@expects(array<u32, 3>(2u, 0u, 0xffffffffu))
fn test_interior_walk_cut_short_is_not_done() -> array<u32, 3> {
    let d = mesh_desc(&mesh, 0u);
    break_first_crossing(d, 5u);
    let w = walk(vertex_fan_begin(&mesh, d, 5u, 64u), d);
    return array(w.state, w.steps, vertex_valence(&mesh, d, 5u, 64u));
}

// Edges, diamonds, neighbours and corners on two triangles.
@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 64u, 0u)
@setup(two_triangles)
@expects(array<u32, 16>(
    0u, 1u, 0u, 1u, 2u, 3u,
    1u, 0xffffffffu, 0xffffffffu, 0u, 0xffffffffu, 0xffffffffu, 0xffffffffu,
    1u, 0u, 3u,
))
fn test_edges_faces_and_corners() -> array<u32, 16> {
    let d = mesh_desc(&mesh, 0u);
    let q = edge_diamond(&mesh, d, 0u);
    let first = face_neighbours(&mesh, d, 0u);
    let second = face_neighbours(&mesh, d, 1u);
    let corners = face_corners(&mesh, d, 1u);
    return array(
        select(0u, 1u, edge_is_boundary(&mesh, d, 0u)), select(0u, 1u, edge_is_boundary(&mesh, d, 1u)),
        q.a, q.b, q.c, q.d,
        first.x, first.y, first.z, second.x, second.y, second.z, face_neighbours(&mesh, d, 2u).x,
        corners.x, corners.y, corners.z,
    );
}

// A face past the count, or one whose edge is past the edge count, has no
// corners; an edge past the count is not on the boundary.
@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 64u, 0u)
@setup(two_triangles)
@expects(array<u32, 3>(0xffffffffu, 0xffffffffu, 0u))
fn test_face_corners_check_their_indices() -> array<u32, 3> {
    let d = mesh_desc(&mesh, 0u);
    let missing = face_corners(&mesh, d, 2u).x;
    mesh[d.fe + 3u] = d.edge_count << 1u;
    return array(missing, face_corners(&mesh, d, 1u).y, select(0u, 1u, edge_is_boundary(&mesh, d, d.edge_count)));
}
