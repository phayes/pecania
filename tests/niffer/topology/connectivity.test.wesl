// Checks the binding-free connectivity helpers on literal records.
import pecania::topology::directed_edge::{directed_start, directed_end};
import pecania::topology::edge::{
    INVALID_FACE, empty_edge_faces, append_edge_face, edge_face_count, is_boundary_edge,
    other_edge_face, other_edge_vertex,
};
import pecania::topology::face::{
    face_contains_edge, face_edge_slot, opposite_vertex, face_vertex_slot, face_vertices,
};

// Start and end of the edge (5, 9), forward then reversed.
@expects(vec4u(5u, 9u, 9u, 5u))
fn test_directed_edge_ends() -> vec4u {
    let edge = vec2(5u, 9u);
    return vec4(
        directed_start(edge, false),
        directed_end(edge, false),
        directed_start(edge, true),
        directed_end(edge, true),
    );
}

// An edge gains its first face in x and its second in y.
@expects(vec4u(0xffffffffu, 0xffffffffu, 4u, 0xffffffffu))
fn test_first_face_fills_the_first_slot() -> vec4u {
    return vec4(empty_edge_faces(), append_edge_face(empty_edge_faces(), 4u));
}

@expects(vec2u(4u, 9u))
fn test_second_face_fills_the_second_slot() -> vec2u {
    return append_edge_face(vec2(4u, INVALID_FACE), 9u);
}

@expects(vec3u(0u, 1u, 2u))
fn test_edge_face_counts() -> vec3u {
    return vec3(
        edge_face_count(vec2(INVALID_FACE)),
        edge_face_count(vec2(3u, INVALID_FACE)),
        edge_face_count(vec2(3u, 5u)),
    );
}

// Only an edge with exactly one face is a boundary edge.
@expects(vec3<bool>(false, true, false))
fn test_boundary_edges_have_one_face() -> vec3<bool> {
    return vec3(
        is_boundary_edge(vec2(INVALID_FACE)),
        is_boundary_edge(vec2(3u, INVALID_FACE)),
        is_boundary_edge(vec2(3u, 5u)),
    );
}

// The face across the edge from either side; none across a boundary edge,
// from a face not on the edge, or from the missing face.
@expects(array<u32, 5>(5u, 3u, 0xffffffffu, 0xffffffffu, 0xffffffffu))
fn test_other_edge_face() -> array<u32, 5> {
    return array(
        other_edge_face(vec2(3u, 5u), 3u),
        other_edge_face(vec2(3u, 5u), 5u),
        other_edge_face(vec2(3u, INVALID_FACE), 3u),
        other_edge_face(vec2(3u, 5u), 4u),
        other_edge_face(vec2(3u, INVALID_FACE), INVALID_FACE),
    );
}

// The other endpoint from either end; none for a vertex off the edge.
@expects(vec3u(2u, 7u, 0xffffffffu))
fn test_other_edge_vertex() -> vec3u {
    return vec3(
        other_edge_vertex(vec2(2u, 7u), 7u),
        other_edge_vertex(vec2(2u, 7u), 2u),
        other_edge_vertex(vec2(2u, 7u), 4u),
    );
}

@expects(vec2<bool>(true, false))
fn test_face_contains_edge() -> vec2<bool> {
    return vec2(face_contains_edge(vec3(4u, 8u, 6u), 6u), face_contains_edge(vec3(4u, 8u, 6u), 5u));
}

// Slots of the triangle (2, 3, 7): edges in either endpoint order, then an
// edge it does not have.
@expects(vec4u(0u, 1u, 2u, 0xffffffffu))
fn test_face_edge_slot() -> vec4u {
    let face = vec3(2u, 3u, 7u);
    return vec4(
        face_edge_slot(face, vec2(2u, 3u)),
        face_edge_slot(face, vec2(7u, 3u)),
        face_edge_slot(face, vec2(7u, 2u)),
        face_edge_slot(face, vec2(2u, 9u)),
    );
}

@expects(vec4u(7u, 2u, 3u, 0xffffffffu))
fn test_opposite_vertex() -> vec4u {
    let face = vec3(2u, 3u, 7u);
    return vec4(
        opposite_vertex(face, vec2(2u, 3u)),
        opposite_vertex(face, vec2(7u, 3u)),
        opposite_vertex(face, vec2(7u, 2u)),
        opposite_vertex(face, vec2(2u, 9u)),
    );
}

@expects(vec4u(0u, 1u, 2u, 0xffffffffu))
fn test_face_vertex_slot() -> vec4u {
    let face = vec3(2u, 3u, 7u);
    return vec4(
        face_vertex_slot(face, 2u),
        face_vertex_slot(face, 3u),
        face_vertex_slot(face, 7u),
        face_vertex_slot(face, 4u),
    );
}

// Edges (4, 6), (6, 9) and (4, 9), the last walked backwards, give the
// triangle (4, 6, 9).
@expects(vec3u(4u, 6u, 9u))
fn test_face_vertices_follow_edge_directions() -> vec3u {
    return face_vertices(array(vec2(4u, 6u), vec2(6u, 9u), vec2(4u, 9u)), vec3(0u, 0u, 1u));
}
