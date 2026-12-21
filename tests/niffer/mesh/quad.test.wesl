// On small meshes built by `support::mesh::build_mesh` during setup, check
// the four vertices around a shared edge, whether the replacement edge
// already exists, and the result of a single flip.
import pecania::mesh::layout::{
    INVALID, mesh_desc, vertex_edge, set_vertex_edge, pack_face_edge, packed_start, packed_end,
};
import pecania::mesh::quad::{
    FLIP_BOUNDARY, FLIP_DEGENERATE, FLIP_INVALID_TOPOLOGY, JOIN_NO, JOIN_YES, JOIN_LIMIT,
    quad_of, edge_joined, flip_quad,
};
import package::support::mesh::{build_mesh, find_edge};

@group(1) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(1) @binding(1) var<storage, read_write> tris: array<u32>;

// Two triangles sharing edge 0, which runs 0 -> 1: (0, 1, 2) and (1, 0, 3).
const TWO = array<u32, 6>(0u, 1u, 2u, 1u, 0u, 3u);
fn two_triangles() {
    for (var i = 0u; i < 6u; i++) { tris[i] = TWO[i]; }
    build_mesh(&mesh, &tris, 2u, 4u);
}

// Two triangles on the same three vertices, closed like a pillow: the
// corners opposite edge 0 are both vertex 2.
const PILLOW = array<u32, 6>(0u, 1u, 2u, 1u, 0u, 2u);
fn pillow() {
    for (var i = 0u; i < 6u; i++) { tris[i] = PILLOW[i]; }
    build_mesh(&mesh, &tris, 2u, 3u);
}

// A 4 x 4 vertex grid: vertex `x + 4y`, two triangles per square. Interior
// vertices 5, 6, 9 and 10 each have six edges.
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

// A 3 x 3 vertex grid; corner vertex 0 has two edges, center vertex 4 six.
fn grid3() {
    var f = 0u;
    for (var y = 0u; y < 2u; y++) {
        for (var x = 0u; x < 2u; x++) {
            let a = x + 3u * y;
            let t = array(a, a + 1u, a + 3u, a + 1u, a + 4u, a + 3u);
            for (var i = 0u; i < 6u; i++) { tris[6u * f + i] = t[i]; }
            f++;
        }
    }
    build_mesh(&mesh, &tris, 8u, 9u);
}

// A wheel: center 0 with twelve edges to the ring 1..12, plus the triangle
// (2, 1, 13) outside ring edge 1-2. Vertex 13 has two edges.
fn wheel() {
    for (var i = 0u; i < 12u; i++) {
        tris[3u * i] = 0u;
        tris[3u * i + 1u] = i + 1u;
        tris[3u * i + 2u] = (i + 1u) % 12u + 1u;
    }
    tris[36] = 2u;
    tris[37] = 1u;
    tris[38] = 13u;
    build_mesh(&mesh, &tris, 13u, 14u);
}

// A tetrahedron: every two vertices are joined.
const TETRA = array<u32, 12>(0u, 2u, 1u, 0u, 1u, 3u, 1u, 2u, 3u, 0u, 3u, 2u);
fn tetrahedron() {
    for (var i = 0u; i < 12u; i++) { tris[i] = TETRA[i]; }
    build_mesh(&mesh, &tris, 4u, 4u);
}

// A disk of three triangles around vertex 3, which has only three edges.
const TRIPLE = array<u32, 9>(0u, 1u, 3u, 1u, 2u, 3u, 2u, 0u, 3u);
fn triple() {
    for (var i = 0u; i < 9u; i++) { tris[i] = TRIPLE[i]; }
    build_mesh(&mesh, &tris, 3u, 4u);
}

// Edge 0 of two triangles: a, b, c, d, the faces and slots, all ok.
@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 64u, 0u)
@setup(two_triangles)
@expects(array<u32, 10>(1u, 0u, 0u, 1u, 2u, 3u, 0u, 1u, 0u, 0u))
fn test_quad_of_an_interior_edge() -> array<u32, 10> {
    let q = quad_of(&mesh, mesh_desc(&mesh, 0u), 0u);
    return array(
        select(0u, 1u, q.ok), q.status, q.a, q.b, q.c, q.d, q.first, q.second,
        q.first_slot, q.second_slot,
    );
}

// The other quads: a boundary edge, coinciding opposite corners, and an EF
// row naming the same face twice.
@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 64u, 0u)
@setup(two_triangles)
@expects(array<u32, 2>(0u, 2u))
fn test_quad_of_a_boundary_edge() -> array<u32, 2> {
    let q = quad_of(&mesh, mesh_desc(&mesh, 0u), 1u);
    return array(select(0u, 1u, q.ok), q.status);
}

@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 64u, 0u)
@setup(pillow)
@expects(array<u32, 2>(0u, 3u))
fn test_quad_of_a_degenerate_edge() -> array<u32, 2> {
    let q = quad_of(&mesh, mesh_desc(&mesh, 0u), 0u);
    return array(select(0u, 1u, q.ok), q.status);
}

@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 64u, 0u)
@setup(two_triangles)
@expects(array<u32, 4>(8u, 8u, 8u, 0u))
fn test_quad_of_broken_relations() -> array<u32, 4> {
    let d = mesh_desc(&mesh, 0u);
    // The same face on both sides.
    mesh[d.ef + 1u] = 0u;
    let same = quad_of(&mesh, d, 0u).status;
    // A face that does not hold the edge.
    mesh[d.ef + 1u] = 1u;
    mesh[d.fe] = 2u;
    let missing = quad_of(&mesh, d, 0u).status;
    // A face past the face count.
    mesh[d.fe] = 0u;
    mesh[d.ef + 1u] = 2u;
    let out_of_range = quad_of(&mesh, d, 0u).status;
    // Restored, it is ok again.
    mesh[d.ef + 1u] = 1u;
    return array(same, missing, out_of_range, quad_of(&mesh, d, 0u).status);
}

// Each of the four outer FE words naming an edge past the edge count makes
// the quad invalid; restored, it is ok again.
@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 64u, 0u)
@setup(two_triangles)
@expects(array<u32, 5>(8u, 8u, 8u, 8u, 0u))
fn test_quad_of_an_outer_edge_out_of_range() -> array<u32, 5> {
    let d = mesh_desc(&mesh, 0u);
    var statuses: array<u32, 5>;
    // Edge 0 is slot 0 of both faces, so their other words are 1, 2, 4, 5.
    let outer = array(1u, 2u, 4u, 5u);
    for (var i = 0u; i < 4u; i++) {
        let kept = mesh[d.fe + outer[i]];
        mesh[d.fe + outer[i]] = (d.edge_count << 1u) | (kept & 1u);
        statuses[i] = quad_of(&mesh, d, 0u).status;
        mesh[d.fe + outer[i]] = kept;
    }
    statuses[4] = quad_of(&mesh, d, 0u).status;
    return statuses;
}

// Flipping edge 0 rewrites exactly these words: EV, FE and EF of the mesh,
// including its unused edge row. Every vertex is on the boundary and names
// a boundary edge, so VE keeps its words.
@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 64u, 0u)
@setup(two_triangles)
@expects(array<u32, 34>(
    2u, 3u, 1u, 2u, 2u, 0u, 0u, 3u, 3u, 1u, 0xffffffffu, 0xffffffffu,
    6u, 1u, 4u, 8u, 2u, 0u,
    1u, 0u, 1u, 0xffffffffu, 0u, 0xffffffffu, 0u, 0xffffffffu, 1u, 0xffffffffu, 0xffffffffu, 0xffffffffu,
    6u, 2u, 4u, 8u,
))
fn test_flip_rewrites_the_relations() -> array<u32, 34> {
    let d = mesh_desc(&mesh, 0u);
    _ = flip_quad(&mesh, d, quad_of(&mesh, d, 0u));
    var words: array<u32, 34>;
    for (var i = 0u; i < 34u; i++) {
        words[i] = mesh[d.ev + i];
    }
    return words;
}

// Interior vertices a = 6 and b = 9 both name the diagonal 6 -> 9, whose
// quad has c = 5 and d = 10. After the flip, a names a -> d and b names
// b -> c, each starting at its own vertex; c and d keep their words.
@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 64u, 0u)
@setup(grid4)
@expects(array<u32, 10>(6u, 9u, 5u, 10u, 6u, 10u, 9u, 5u, 1u, 1u))
fn test_flip_repairs_entries_naming_the_edge() -> array<u32, 10> {
    let d = mesh_desc(&mesh, 0u);
    let edge = find_edge(&mesh, 6u, 9u);
    let q = quad_of(&mesh, d, edge);
    set_vertex_edge(&mesh, d, q.a, pack_face_edge(edge, false));
    set_vertex_edge(&mesh, d, q.b, pack_face_edge(edge, true));
    let kept = vec2(vertex_edge(&mesh, d, q.c), vertex_edge(&mesh, d, q.d));
    _ = flip_quad(&mesh, d, q);
    let at_a = vertex_edge(&mesh, d, q.a);
    let at_b = vertex_edge(&mesh, d, q.b);
    return array(
        q.a, q.b, q.c, q.d,
        packed_start(&mesh, d, at_a), packed_end(&mesh, d, at_a),
        packed_start(&mesh, d, at_b), packed_end(&mesh, d, at_b),
        select(0u, 1u, vertex_edge(&mesh, d, q.c) == kept.x),
        select(0u, 1u, vertex_edge(&mesh, d, q.d) == kept.y),
    );
}

// What the flip reports: edge, old and new ends, faces, corners by slot
// before and after, outer edges and their faces.
@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 64u, 0u)
@setup(two_triangles)
@expects(array<u32, 27>(
    0u, 0u, 1u, 2u, 3u, 0u, 1u,
    0u, 1u, 2u, 0u, 3u, 2u, 1u, 0u, 3u, 3u, 1u, 2u,
    1u, 2u, 3u, 4u, 1u, 0u, 0u, 1u,
))
fn test_flip_reports_what_changed() -> array<u32, 27> {
    let d = mesh_desc(&mesh, 0u);
    let x = flip_quad(&mesh, d, quad_of(&mesh, d, 0u));
    return array(
        x.edge, x.old_ends.x, x.old_ends.y, x.new_ends.x, x.new_ends.y, x.faces.x, x.faces.y,
        x.first_old.x, x.first_old.y, x.first_old.z, x.first_new.x, x.first_new.y, x.first_new.z,
        x.second_old.x, x.second_old.y, x.second_old.z, x.second_new.x, x.second_new.y, x.second_new.z,
        x.outer_edges.x, x.outer_edges.y, x.outer_edges.z, x.outer_edges.w,
        x.outer_faces.x, x.outer_faces.y, x.outer_faces.z, x.outer_faces.w,
    );
}

// The flipped mesh's quad of the same edge runs the other diagonal: c and
// d of the old quad are its a and b, stored c to d.
@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 64u, 0u)
@setup(two_triangles)
@expects(array<u32, 5>(1u, 2u, 3u, 1u, 0u))
fn test_flipped_edge_runs_c_to_d() -> array<u32, 5> {
    let d = mesh_desc(&mesh, 0u);
    _ = flip_quad(&mesh, d, quad_of(&mesh, d, 0u));
    let q = quad_of(&mesh, d, 0u);
    return array(select(0u, 1u, q.ok), q.a, q.b, q.c, q.d);
}

// Closed fans of six edges each around c = 5 and d = 10: not joined when
// the limit lets a fan finish exactly, a limit hit one step short.
@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 64u, 0u)
@setup(grid4)
@expects(array<u32, 5>(5u, 10u, 0u, 0u, 2u))
fn test_closed_fans_finish_at_the_limit() -> array<u32, 5> {
    let d = mesh_desc(&mesh, 0u);
    let q = quad_of(&mesh, d, find_edge(&mesh, 6u, 9u));
    return array(q.c, q.d, edge_joined(&mesh, d, q, 100u), edge_joined(&mesh, d, q, 6u), edge_joined(&mesh, d, q, 5u));
}

// Corner c = 0 has an open fan of two edges, walked both ways from the
// start face; d = 4 has six.
@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 64u, 0u)
@setup(grid3)
@expects(array<u32, 4>(0u, 4u, 0u, 2u))
fn test_open_fan_walks_both_ways() -> array<u32, 4> {
    let d = mesh_desc(&mesh, 0u);
    let q = quad_of(&mesh, d, find_edge(&mesh, 1u, 3u));
    return array(q.c, q.d, edge_joined(&mesh, d, q, 2u), edge_joined(&mesh, d, q, 1u));
}

// c = 0 has twelve edges and d = 13 two: the small fan decides in two steps.
@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 64u, 0u)
@setup(wheel)
@expects(array<u32, 5>(0u, 13u, 0u, 0u, 2u))
fn test_smaller_fan_decides() -> array<u32, 5> {
    let d = mesh_desc(&mesh, 0u);
    let q = quad_of(&mesh, d, find_edge(&mesh, 1u, 2u));
    return array(q.c, q.d, edge_joined(&mesh, d, q, 64u), edge_joined(&mesh, d, q, 2u), edge_joined(&mesh, d, q, 1u));
}

// Every pair of a tetrahedron's vertices is joined; with no steps allowed,
// even that is a limit hit.
@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 64u, 0u)
@setup(tetrahedron)
@expects(array<u32, 4>(1u, 3u, 1u, 2u))
fn test_existing_edge_in_closed_fans() -> array<u32, 4> {
    let d = mesh_desc(&mesh, 0u);
    let q = quad_of(&mesh, d, 0u);
    return array(q.c, q.d, edge_joined(&mesh, d, q, 64u), edge_joined(&mesh, d, q, 0u));
}

// An EF word that leads a fan straight back to the face it started in, which
// does not hold the edge the other way round, is invalid, not a finished
// fan: here the true answer is that c and d are joined.
@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 64u, 0u)
@setup(tetrahedron)
@expects(array<u32, 2>(1u, 3u))
fn test_fan_closing_on_a_broken_link_is_invalid() -> array<u32, 2> {
    let d = mesh_desc(&mesh, 0u);
    let q = quad_of(&mesh, d, 0u);
    let sound = edge_joined(&mesh, d, q, 64u);
    // The edge leaving c in the first face: point its far side at that face.
    let packed = mesh[d.fe + 3u * q.first + (q.first_slot + 2u) % 3u];
    mesh[d.ef + 2u * (packed >> 1u) + 1u - (packed & 1u)] = q.first;
    return array(sound, edge_joined(&mesh, d, q, 64u));
}

// Around a vertex with three edges, the flipped edge would duplicate a ring
// edge; both c and d have open fans.
@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 64u, 0u)
@setup(triple)
@expects(array<u32, 3>(0u, 2u, 1u))
fn test_existing_edge_in_open_fans() -> array<u32, 3> {
    let d = mesh_desc(&mesh, 0u);
    let q = quad_of(&mesh, d, find_edge(&mesh, 1u, 3u));
    return array(q.c, q.d, edge_joined(&mesh, d, q, 64u));
}

fn grid4_from_lane_zero(lane: u32) {
    if lane == 0u {
        grid4();
    }
}

// Every lane runs the check on the same quad at once.
@buffer(mesh, 512u, 0xffffffffu)
@buffer(tris, 64u, 0u)
@setup(grid4_from_lane_zero)
@expects(0u)
fn test_lanes_check_at_once(lane: u32) -> u32 {
    let d = mesh_desc(&mesh, 0u);
    let q = quad_of(&mesh, d, find_edge(&mesh, 6u, 9u));
    return edge_joined(&mesh, d, q, 64u);
}
