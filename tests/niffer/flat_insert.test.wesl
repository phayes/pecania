import pecania::workgroup::layout::{
    INVALID, mesh_desc, mesh_desc_checked_rows, set_mesh_growth, set_edge_face, set_edge_vertices,
};
import pecania::workgroup::insert::{
    insert_offer, insert_initialize, insert_commit, strictly_inside_grid, insert_allowed,
};

@group(1) @binding(0) var<storage, read_write> mesh: array<u32>;

// A triangle with exactly one insertion's spare rows. Keep a copy of
// the 64-word region to check for partial updates and stray writes.
fn triangle() {
    let words = array(
        0x4d4f504du, 2u, 61u, 1u, 8u, 16u, 0u, 0u,
        24u, 36u, 45u, 3u, 3u, 1u, 4u, 6u, 3u, 0u, 0u, 0u, 7u, 0u, 0u, 57u,
        0u, 1u, 1u, 2u, 2u, 0u,
    );
    for (var i = 0u; i < 30u; i++) { mesh[i] = words[i]; }
    for (var i = 0u; i < 3u; i++) {
        mesh[36u + i] = 2u * i;
        mesh[45u + 2u * i] = 0u;
        mesh[57u + i] = 2u * i;
    }
    for (var i = 0u; i < 64u; i++) { mesh[64u + i] = mesh[i]; }
}

@buffer(mesh, 128u, 0xffffffffu)
@setup(triangle)
@expects(1u)
fn test_offer_checks_cycles_ownership_and_live_bounds() -> u32 {
    let checked = mesh_desc_checked_rows(&mesh, 0u);
    let d = checked.desc;
    if !checked.ok || !insert_offer(&mesh, d, 0u).ok || insert_offer(&mesh, d, 1u).ok { return 0u; }
    mesh[d.fe + 1u] = INVALID;
    if insert_offer(&mesh, d, 0u).ok { return 0u; }
    mesh[d.fe + 1u] = 2u;
    set_edge_face(&mesh, d, 1u, false, INVALID);
    if insert_offer(&mesh, d, 0u).ok { return 0u; }
    set_edge_face(&mesh, d, 1u, false, 0u);
    set_edge_vertices(&mesh, d, 2u, vec2u(2, 1));
    if insert_offer(&mesh, d, 0u).ok { return 0u; }
    set_edge_vertices(&mesh, d, 2u, vec2u(3, 0));
    return select(1u, 0u, insert_offer(&mesh, d, 0u).ok);
}

@buffer(mesh, 128u, 0xffffffffu)
@setup(triangle)
@expects(1u)
fn test_over_capacity_or_invalid_rank_and_bad_publication_change_nothing() -> u32 {
    let d = mesh_desc(&mesh, 0u);
    let site = insert_offer(&mesh, d, 0u);
    insert_initialize(&mesh, d, site, 1u);
    insert_commit(&mesh, d, 0u, 1u);
    insert_initialize(&mesh, d, site, INVALID);
    insert_commit(&mesh, d, 0u, INVALID);
    insert_commit(&mesh, d, 1u, 0u);
    set_mesh_growth(&mesh, 1u, vec3u(4, 6, 3), 8u);
    set_mesh_growth(&mesh, 0u, vec3u(2, 6, 3), 8u);
    set_mesh_growth(&mesh, 0u, vec3u(4, 7, 3), 8u);
    for (var i = 0u; i < 64u; i++) {
        if mesh[i] != mesh[64u + i] { return 0u; }
    }
    return 1u;
}

@expects(1u)
fn test_strict_grid_predicate_rejects_boundaries_degeneracy_and_excess_span() -> u32 {
    let lo = -2147483647i - 1i;
    let a = vec2i(lo, 0);
    let b = vec2i(-1, 0);
    let c = vec2i(lo, 4);
    let p = vec2i(lo + 1i, 1);
    if !strictly_inside_grid(a, b, c, p) || !strictly_inside_grid(c, b, a, p) { return 0u; }
    if strictly_inside_grid(a, vec2i(0), c, p) || strictly_inside_grid(a, b, c, vec2i(lo, 1)) { return 0u; }
    if strictly_inside_grid(a, b, c, a) || strictly_inside_grid(a, b, b, p) { return 0u; }
    return 1u;
}

@expects(1u)
fn test_insert_protects_all_three_incident_vertices_and_parent() -> u32 {
    if !insert_allowed(false, vec3<bool>()) || insert_allowed(true, vec3<bool>()) { return 0u; }
    for (var i = 0u; i < 3u; i++) {
        var locks: vec3<bool>;
        locks[i] = true;
        if insert_allowed(false, locks) { return 0u; }
    }
    return 1u;
}
