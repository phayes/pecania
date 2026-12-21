// Exercise the pre-selection checks independently of the validation pass.
import pecania::workgroup::layout::{
    INVALID, mesh_desc, set_edge_vertices, set_edge_face, set_mesh_growth,
    face_vertices, edge_faces, vertex_edge,
};
import pecania::workgroup::split::{
    split_offer, split_initialize, split_commit, strictly_between_grid, split_corners, SplitOffer, SPLIT_SAMPLE,
};
import package::flat_support::build_mesh;

@group(1) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(1) @binding(1) var<storage, read_write> tris: array<u32>;

@expects(1u)
fn test_split_corner_mapping_stays_on_its_side() -> u32 {
    var q: SplitOffer;
    if split_corners(q, 0u).ok { return 0u; }
    q.ok = true;
    q.faces = vec2(5u, 11u);
    if split_corners(q, 2u).ok || split_corners(q, INVALID).ok { return 0u; }
    for (var i = 0u; i < 3u; i++) {
        q.slots = vec2(i, (i + 1u) % 3u);
        for (var side = 0u; side < 2u; side++) {
            let slots = split_corners(q, side);
            let s = q.slots[side];
            if !slots.ok || slots.parent.z != (s + 2u) % 3u || slots.child.z != slots.parent.z ||
                slots.parent[1u - side] != SPLIT_SAMPLE || slots.child[side] != SPLIT_SAMPLE ||
                slots.parent[side] != (s + side) % 3u ||
                slots.child[1u - side] != (s + 1u - side) % 3u { return 0u; }
        }
    }
    q.faces.x = INVALID;
    return u32(!split_corners(q, 0u).ok && split_corners(q, 1u).ok);
}

fn square() {
    let t = array(0u, 1u, 2u, 0u, 2u, 3u);
    for (var i = 0u; i < 6u; i++) { tris[i] = t[i]; }
    build_mesh(&mesh, &tris, 2u, 4u);
    for (var i = 0u; i < 64u; i++) { mesh[i + 64u] = mesh[i]; }
}

@buffer(mesh, 128u, 0xffffffffu)
@buffer(tris, 6u, 0u)
@setup(square)
@expects(1u)
fn test_unallocated_split_cannot_write_any_old_row() -> u32 {
    let d = mesh_desc(&mesh, 0u);
    for (var e = 0u; e < d.edge_count; e++) {
        let q = split_offer(&mesh, d, e);
        if !q.ok || q.boundary != (e != 2u) { return 0u; }
        split_initialize(&mesh, d, q, 0u);
        split_commit(&mesh, d, q, 0u);
        split_initialize(&mesh, d, q, INVALID);
        split_commit(&mesh, d, q, INVALID);
    }
    for (var i = 0u; i < 64u; i++) {
        if mesh[i] != mesh[i + 64u] { return 0u; }
    }
    return 1u;
}

@buffer(mesh, 128u, 0xffffffffu)
@buffer(tris, 6u, 0u)
@setup(square)
@expects(1u)
fn test_split_rejects_wrong_owners_and_out_of_range_corners() -> u32 {
    let d = mesh_desc(&mesh, 0u);
    if split_offer(&mesh, d, d.edge_count).ok || split_offer(&mesh, d, INVALID).ok { return 0u; }
    set_edge_face(&mesh, d, 1u, false, 1u);
    if split_offer(&mesh, d, 2u).ok { return 0u; }
    set_edge_face(&mesh, d, 1u, false, 0u);
    set_edge_vertices(&mesh, d, 0u, vec2(0u, INVALID));
    return select(1u, 0u, split_offer(&mesh, d, 2u).ok);
}

@expects(1u)
fn test_strict_segment_requires_a_representable_interior_point() -> u32 {
    let lo = -2147483647i - 1i;
    let a = vec2i(lo, -4);
    let b = vec2i(-1, -4);
    let p = vec2i(-100, -4);
    if !strictly_between_grid(a, b, p) || !strictly_between_grid(b, a, p) { return 0u; }
    if strictly_between_grid(a, vec2i(0, -4), p) { return 0u; }
    if strictly_between_grid(a, b, a) || strictly_between_grid(a, a, a) { return 0u; }
    // No grid point strictly inside this segment.
    if strictly_between_grid(vec2i(0), vec2i(2, 3), vec2i(1, 1)) { return 0u; }
    return 1u;
}

// One triangle with room for a boundary split. All four vertices must
// retain or acquire outgoing boundary seeds.
fn triangle() {
    let words = array(
        0x4d4f504du, 2u, 54u, 1u, 8u, 16u, 0u, 0u,
        24u, 34u, 40u, 3u, 3u, 1u, 4u, 5u, 2u, 0u, 0u, 0u, 0u, 0u, 0u, 50u,
        0u, 1u, 1u, 2u, 2u, 0u,
    );
    for (var i = 0u; i < 30u; i++) { mesh[i] = words[i]; }
    for (var i = 0u; i < 3u; i++) {
        mesh[34u + i] = 2u * i;
        mesh[40u + 2u * i] = 0u;
        mesh[50u + i] = 2u * i;
    }
}

@buffer(mesh, 54u, 0xffffffffu)
@setup(triangle)
@expects(1u)
fn test_forward_boundary_children_and_seeds() -> u32 {
    let d = mesh_desc(&mesh, 0u);
    let q = split_offer(&mesh, d, 0u);
    split_initialize(&mesh, d, q, 0u);
    split_commit(&mesh, d, q, 0u);
    set_mesh_growth(&mesh, 0u, vec3u(4, 5, 2), 1u);
    let after = mesh_desc(&mesh, 0u);
    if after.revision != 1u || any(face_vertices(&mesh, after, 0u) != vec3u(0, 3, 2))
        || any(face_vertices(&mesh, after, 1u) != vec3u(3, 1, 2))
        || any(edge_faces(&mesh, after, 4u) != vec2u(0, 1)) { return 0u; }
    for (var i = 0u; i < 4u; i++) {
        if vertex_edge(&mesh, after, i) != 2u * i { return 0u; }
    }
    return 1u;
}
