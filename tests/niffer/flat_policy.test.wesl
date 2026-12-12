// Check nonzero bases and all pairs of rotations of the two faces.
import mopmesh::workgroup::layout::empty_mesh_desc;
import mopmesh::workgroup::quad::Quad;
import mopmesh::workgroup::policy::{flip_rows, flip_corners, FlipProtection, flip_allowed};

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
