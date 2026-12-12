// Check nonzero bases and all pairs of rotations of the two faces.
import mopmesh::workgroup::layout::{
    empty_mesh_desc, attribute_rows_fit, vertex_rows_fit, edge_rows_fit, face_rows_fit, corner_rows_fit,
};
import mopmesh::workgroup::quad::Quad;
import mopmesh::workgroup::policy::{flip_rows, flip_corners, FlipProtection, flip_allowed};

@expects(1u)
fn test_live_attribute_prefix_can_be_empty_or_end_before_capacity() -> u32 {
    return u32(attribute_rows_fit(0xffffffffu, 0u, 0u)
        && !attribute_rows_fit(0xffffffffu, 1u, 0xffffffffu)
        && attribute_rows_fit(0xfffffffdu, 2u, 0xffffffffu)
        && !attribute_rows_fit(0xfffffffdu, 3u, 0xffffffffu)
        && attribute_rows_fit(3u, 2u, 5u)
        && !attribute_rows_fit(3u, 3u, 5u));
}

@expects(1u)
fn test_attribute_ranges_include_spares_and_never_wrap() -> u32 {
    var d = empty_mesh_desc();
    d.vertex_base = 0xffffffffu;
    d.edge_base = 0xffffffffu;
    d.face_base = 0xffffffffu;
    if !vertex_rows_fit(d, 0u) || !edge_rows_fit(d, 0u) ||
        !face_rows_fit(d, 0u) || !corner_rows_fit(d, 0u) { return 0u; }
    d.vertex_capacity = 1u;
    d.edge_capacity = 2u;
    d.face_capacity = 3u;
    if vertex_rows_fit(d, 0xffffffffu) || edge_rows_fit(d, 0xffffffffu) ||
        face_rows_fit(d, 0xffffffffu) || corner_rows_fit(d, 0xffffffffu) { return 0u; }
    d.vertex_base = 10u;
    d.edge_base = 20u;
    d.face_base = 30u;
    if !vertex_rows_fit(d, 11u) || !edge_rows_fit(d, 22u) ||
        !face_rows_fit(d, 33u) || !corner_rows_fit(d, 99u) { return 0u; }
    if vertex_rows_fit(d, 10u) || edge_rows_fit(d, 21u) ||
        face_rows_fit(d, 32u) || corner_rows_fit(d, 98u) { return 0u; }
    d.face_base = 0xffffffffu / 3u - 3u;
    if !corner_rows_fit(d, 0xffffffffu) { return 0u; }
    d.face_base++;
    return u32(!corner_rows_fit(d, 0xffffffffu));
}

@expects(1u)
fn test_flip_mapping_all_rotations() -> u32 {
    var desc = empty_mesh_desc();
    desc.vertex_base = 100u;
    desc.edge_base = 200u;
    desc.face_base = 300u;
    let f = 3u * 305u;
    let g = 3u * 302u;
    for (var i = 0u; i < 3u; i++) {
        for (var j = 0u; j < 3u; j++) {
            let q = Quad(true, 0u, 9u, 4u, 1u, 6u, 3u, 5u, 2u, i, j);
            let rows = flip_rows(desc, q);
            if rows.diagonal != 209u || any(rows.vertices != vec4u(104, 101, 106, 103))
                || any(rows.faces != vec2u(305, 302)) { return 0u; }

            // Label the old slots by vertex in a circular buffer.
            var slots: array<u32, 18>;
            for (var k = 0u; k < 3u; k++) {
                slots[f - g + (i + k) % 3u] = vec3u(4, 1, 6)[k];
                slots[(j + k) % 3u] = vec3u(1, 4, 3)[k];
            }
            let src = flip_corners(desc, q);
            let from_f = vec4(src.a.x, src.b.x, src.first.x, src.first.z);
            let from_g = vec4(src.a.y, src.b.y, src.second.x, src.second.y);
            if any(from_f < vec4u(f)) || any(from_f >= vec4u(f + 3u)) ||
               any(from_g < vec4u(g)) || any(from_g >= vec4u(g + 3u)) ||
               src.first.y < g || src.first.y >= g + 3u ||
               src.second.z < f || src.second.z >= f + 3u { return 0u; }
            for (var k = 0u; k < 2u; k++) {
                if slots[src.a[k] - g] != q.a || slots[src.b[k] - g] != q.b { return 0u; }
            }
            for (var k = 0u; k < 3u; k++) {
                if slots[src.first[k] - g] != vec3u(4, 3, 6)[k] ||
                    slots[src.second[k] - g] != vec3u(3, 1, 6)[k] { return 0u; }
            }
        }
    }
    return 1u;
}

@expects(1u)
fn test_flip_protects_each_changed_element() -> u32 {
    var locks: FlipProtection;
    if !flip_allowed(locks) { return 0u; }
    locks.diagonal = true;
    if flip_allowed(locks) { return 0u; }
    locks.diagonal = false;
    for (var k = 0u; k < 4u; k++) {
        locks.vertices[k] = true;
        if flip_allowed(locks) { return 0u; }
        locks.vertices[k] = false;
    }
    for (var k = 0u; k < 2u; k++) {
        locks.faces[k] = true;
        if flip_allowed(locks) { return 0u; }
        locks.faces[k] = false;
    }
    locks.discontinuity = true;
    return select(1u, 0u, flip_allowed(locks));
}
