//! Check whether an edge can contract without breaking mesh connectivity. Use
//! a validated simplicial triangle surface. Each lane works independently
//! without topology writes or barriers.
//! The application must separately check geometry, constraints and
//! attribute transfer. Recompute after any change to either endpoint star.
import package::mesh::layout::{
    INVALID, MeshWords, MeshDesc, ClaimWords, packed_edge, edge_faces,
};
import package::edit::split::{split_offer, SplitOffer};
import package::mesh::query::{
    vertex_is_boundary, edge_is_boundary, vertex_fan_begin, vertex_fan_next,
    VERTEX_FAN_WALKING, VERTEX_FAN_DONE, face_corners,
};

public const COLLAPSE_INVALID: u32 = 0u;
public const COLLAPSE_ALLOWED: u32 = 1u;
public const COLLAPSE_BOUNDARY_CHORD: u32 = 2u;
public const COLLAPSE_LAST_FACE: u32 = 3u;
public const COLLAPSE_SHARED_NEIGHBOUR: u32 = 4u;
public const COLLAPSE_DUPLICATE_FACE: u32 = 5u;

/// The site describes the original edge and triangles in stored order.
/// kept and removed give the directed edit. Only use a site with status
/// COLLAPSE_ALLOWED. No row is reserved or retired by this query.
public struct CollapseOffer {
    status: u32,
    kept: u32,
    removed: u32,
    site: SplitOffer,
}

// Does the triangle on the other side of this oriented edge contain v?
fn across_contains(mesh: MeshWords, d: MeshDesc, word: u32, v: u32) -> bool {
    let f = edge_faces(mesh, d, packed_edge(word))[1u - (word & 1u)];
    return f < d.face_count && any(face_corners(mesh, d, f) == vec3u(v));
}

fn check_links(mesh: MeshWords, d: MeshDesc, q: SplitOffer) -> u32 {
    if !q.ok { return COLLAPSE_INVALID; }
    if q.boundary {
        // A lone triangle would leave a bare edge.
        let side = u32(q.faces.x == INVALID);
        if edge_is_boundary(mesh, d, packed_edge(q.next[side]))
            && edge_is_boundary(mesh, d, packed_edge(q.prev[side])) {
            return COLLAPSE_LAST_FACE;
        }
    } else if vertex_is_boundary(mesh, d, q.ends.x) && vertex_is_boundary(mesh, d, q.ends.y) {
        // The boundary would pinch at the surviving endpoint.
        return COLLAPSE_BOUNDARY_CHORD;
    }

    // The common link vertices must be precisely the third corners
    // of the edge's incident faces. Both walks include the final
    // neighbour of an open fan. They are bounded by the edge count.
    var a = vertex_fan_begin(mesh, d, q.ends.x, d.edge_count);
    loop {
        a = vertex_fan_next(mesh, d, a);
        if a.state != VERTEX_FAN_WALKING { break; }
        if a.far == q.ends.y || any(q.opposite == vec2u(a.far)) { continue; }
        var b = vertex_fan_begin(mesh, d, q.ends.y, d.edge_count);
        loop {
            b = vertex_fan_next(mesh, d, b);
            if b.state != VERTEX_FAN_WALKING { break; }
            if b.far == a.far { return COLLAPSE_SHARED_NEIGHBOUR; }
        }
        if b.state != VERTEX_FAN_DONE { return COLLAPSE_INVALID; }
    }
    if a.state != VERTEX_FAN_DONE { return COLLAPSE_INVALID; }

    // Only the edge between the two opposite corners could still be
    // in both links. This is the tetrahedron case. Contracting the edge
    // would put two oppositely wound triangles on the same vertices.
    if !q.boundary && across_contains(mesh, d, q.next.x, q.opposite.y)
        && across_contains(mesh, d, q.prev.x, q.opposite.y) {
        return COLLAPSE_DUPLICATE_FACE;
    }
    return COLLAPSE_ALLOWED;
}

/// keep_second selects the second stored endpoint. Topological eligibility
/// itself is symmetric. Worst-case cost is the product of the two degrees.
public fn collapse_offer(mesh: MeshWords, d: MeshDesc, edge: u32, keep_second: bool) -> CollapseOffer {
    let site = split_offer(mesh, d, edge);
    let k = u32(keep_second);
    return CollapseOffer(check_links(mesh, d, site), site.ends[k], site.ends[1u - k], site);
}

/// One conflict round for contractions with a fixed retained endpoint.
/// Use one unique slot per eligible directed offer, e.g. the original
/// edge or edit_slot if each edge supplies at most one direction.
/// Clear the live vertex claims to INVALID first. Synchronize storage
/// after clearing, after claiming, and after checking all winners.
/// Keep the topology and all policy inputs unchanged throughout.
public fn collapse_claim(mesh: MeshWords, claims: ClaimWords, d: MeshDesc, q: CollapseOffer, slot: u32) {
    if q.status != COLLAPSE_ALLOWED || slot == INVALID { return; }
    atomicMin(&(*claims)[d.claim_base + q.removed], slot);
    var fan = vertex_fan_begin(mesh, d, q.removed, d.edge_count);
    loop {
        fan = vertex_fan_next(mesh, d, fan);
        if fan.state != VERTEX_FAN_WALKING { break; }
        atomicMin(&(*claims)[d.claim_base + fan.far], slot);
    }
}

/// The removed vertex and every neighbour must agree. This includes
/// the kept endpoint and the last neighbour of an open boundary fan.
/// Only test an offer that bid in this round with the same slot.
public fn collapse_won(mesh: MeshWords, claims: ClaimWords, d: MeshDesc, q: CollapseOffer, slot: u32) -> bool {
    if q.status != COLLAPSE_ALLOWED || slot == INVALID { return false; }
    if atomicLoad(&(*claims)[d.claim_base + q.removed]) != slot { return false; }
    var fan = vertex_fan_begin(mesh, d, q.removed, d.edge_count);
    loop {
        fan = vertex_fan_next(mesh, d, fan);
        if fan.state != VERTEX_FAN_WALKING { break; }
        if atomicLoad(&(*claims)[d.claim_base + fan.far]) != slot { return false; }
    }
    return fan.state == VERTEX_FAN_DONE;
}
