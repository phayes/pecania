// Check corner and neighbor lookups against a hand-written edge ring.
import pecania::topology::edge_ring::{edge_across, face_in_use, next_in_face};

@group(1) @binding(0) var<storage, read> triangles: array<u32>;
@group(1) @binding(1) var<storage, read> ring: array<u32>;

@expects(array<u32, 6>(1u, 2u, 0u, 7u, 8u, 6u))
fn test_corners_turn_within_their_face() -> array<u32, 6> {
    return array(next_in_face(0u), next_in_face(1u), next_in_face(2u),
                 next_in_face(6u), next_in_face(7u), next_in_face(8u));
}

// Only the second row is unused. A partial set of INVALID indices still needs validation.
@buffer(triangles, array(0u, 1u, 2u,
                         0xffffffffu, 0xffffffffu, 0xffffffffu,
                         0xffffffffu, 0xffffffffu, 7u,
                         0u, 0u, 0u))
@expects(vec4<bool>(true, false, true, true))
fn test_unused_rows() -> vec4<bool> {
    return vec4(face_in_use(&triangles, 0u), face_in_use(&triangles, 1u),
                face_in_use(&triangles, 2u), face_in_use(&triangles, 3u));
}

// Faces 0 and 1 traverse edge 1–2 in opposite directions. Faces 1 and 2 both traverse 3–2. Three
// faces share 3–4, and only one uses 0–1.
@buffer(triangles, array(0u, 1u, 2u, 2u, 1u, 3u, 3u, 2u, 4u, 3u, 4u, 5u, 4u, 3u, 6u))
@buffer(ring, array(0u, 3u, 2u, 1u, 4u, 6u, 5u, 7u, 9u, 12u, 10u, 11u, 8u, 13u, 14u))
@expects(array<u32, 6>(3u, 1u, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu))
fn test_edge_across_needs_two_matching_faces() -> array<u32, 6> {
    return array(
        edge_across(&triangles, &ring, 1u),
        edge_across(&triangles, &ring, 3u),
        // Expect INVALID for the border, both directions of the lookup on 3–2 and the three-face
        // edge.
        edge_across(&triangles, &ring, 0u),
        edge_across(&triangles, &ring, 5u),
        edge_across(&triangles, &ring, 6u),
        edge_across(&triangles, &ring, 8u),
    );
}
