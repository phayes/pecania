// Check that a renderer can look up mesh vertices and recover triangle IDs.
import pecania::meshlets::draw::{
    MAX_TRIANGLE_SLOT, corner_vertex, pack_triangle_id, triangle_vertices, unpack_triangle_id,
};
import pecania::meshlets::layout::Meshlet;

@group(1) @binding(0) var<storage,read_write> vertices_out: array<u32>;
@group(1) @binding(1) var<storage,read> vertices: array<u32>;
@group(1) @binding(2) var<storage,read_write> triangles_out: array<u32>;
@group(1) @binding(3) var<storage,read> triangles: array<u32>;

// The meshlet has four vertices and two triangles. Both lists start with data for
// another meshlet so the lookup must account for each starting offset.
fn prepare(@builtin(local_invocation_index) lane: u32) {
    if lane != 0u { return; }
    let list = array<u32, 6>(90u, 91u, 40u, 7u, 1000u, 23u);
    for (var i = 0u; i < 6u; i++) { vertices_out[i] = list[i]; }
    triangles_out[0] = 0x00020100u;
    triangles_out[1] = 0x00020100u;
    triangles_out[2] = 0x00010203u;
}

fn prepare_full(@builtin(local_invocation_index) lane: u32) {
    if lane != 0u { return; }
    vertices_out[257] = 77u;
    triangles_out[256] = 0x00ff0000u;
}

// Exercise the last corner and vertex of a maximum-size meshlet.
@buffer(vertices_out, 258u, 5u)
@buffer_view(vertices, vertices_out)
@buffer(triangles_out, 257u, 0u)
@buffer_view(triangles, triangles_out)
@setup(prepare_full)
@expects(vec3u(77u, 5u, 0xffffffffu))
fn test_the_largest_meshlet_has_768_corners() -> vec3u {
    let full = Meshlet(2u, 256u, 1u, 256u, 0u, 0u);
    return vec3u(
        corner_vertex(&vertices, &triangles, full, 767u),
        corner_vertex(&vertices, &triangles, full, 766u),
        corner_vertex(&vertices, &triangles, full, 768u),
    );
}

const MESHLET = Meshlet(2u, 4u, 1u, 2u, 0u, 0u);

@buffer(vertices_out, 6u, 0u)
@buffer_view(vertices, vertices_out)
@buffer(triangles_out, 3u, 0u)
@buffer_view(triangles, triangles_out)
@setup(prepare)
@expects(array<u32, 8>(40u, 7u, 1000u, 23u, 1000u, 7u, 0xffffffffu, 0xffffffffu))
fn test_corners_run_through_the_triangles() -> array<u32, 8> {
    var found: array<u32, 8>;
    for (var i = 0u; i < 7u; i++) { found[i] = corner_vertex(&vertices, &triangles, MESHLET, i); }
    found[7] = corner_vertex(&vertices, &triangles, MESHLET, 767u);
    return found;
}

@buffer(vertices_out, 6u, 0u)
@buffer_view(vertices, vertices_out)
@buffer(triangles_out, 3u, 0u)
@buffer_view(triangles, triangles_out)
@setup(prepare)
@expects(vec3u(23u, 1000u, 7u))
fn test_a_triangle_has_its_vertices_in_order() -> vec3u {
    return triangle_vertices(&vertices, &triangles, MESHLET, 1u);
}

// Slot 0 and triangle 0 must still produce a nonzero ID so empty pixels remain
// distinct.
@expects(vec3u(0x100u, 0x6ffu, 0xffffffffu))
fn test_a_triangle_name_is_never_zero() -> vec3u {
    return vec3u(pack_triangle_id(0u, 0u), pack_triangle_id(5u, 255u), pack_triangle_id(MAX_TRIANGLE_SLOT, 255u));
}

@expects(vec4u(5u, 254u, 0xfffffeu, 1u))
fn test_a_triangle_name_gives_back_its_numbers() -> vec4u {
    let low = unpack_triangle_id(0x6feu);
    let high = unpack_triangle_id(0xffffff01u);
    return vec4u(low.slot, low.triangle, high.slot, high.triangle);
}
