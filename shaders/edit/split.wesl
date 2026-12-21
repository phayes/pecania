//! Subdivide an edge at a point strictly between its ends. Run separate
//! interior and boundary rounds. The caller must check the layout,
//! validate topology and supply one request per original edge ID.
//! A checked offer and the same admitted rank are used throughout.
//!
//! e = a->b becomes a->n. Its new half r runs n->b. The faces a,b,c
//! and b,a,d become a,n,c and n,a,d. Their new children are n,b,c
//! and b,n,d. A missing side contributes no child or spoke.
import package::mesh::layout::{
    INVALID, MeshWords, MeshDesc, ClaimWords, EditWords, edge_vertices, edge_faces,
    pack_face_edge, packed_edge, packed_reversed, vertex_edge,
};
@if(!mesh_read_only)
import package::mesh::layout::{
    set_edge_vertices, set_edge_faces, set_edge_face, set_face_edges, set_vertex_edge,
};
import package::edit::face::checked_face;
import package::edit::order::{EditOrder, edit_slot};
import package::mesh::growth::GrowthRows;
public import package::geom::grid::strictly_between_grid;

public const SPLIT_INTERIOR = GrowthRows(1u, 3u, 2u);
public const SPLIT_BOUNDARY = GrowthRows(1u, 2u, 1u);

public fn split_cost(boundary: bool) -> GrowthRows {
    if boundary { return SPLIT_BOUNDARY; }
    return SPLIT_INTERIOR;
}

/// The two rows of each pair follow the original edge's forward and
/// reversed sides. A missing face and its opposite vertex are INVALID.
/// next and prev name the two oriented outer edges of the triangle.
public struct SplitOffer {
    ok: bool,
    boundary: bool,
    edge: u32,
    ends: vec2u,
    faces: vec2u,
    opposite: vec2u,
    slots: vec2u,
    next: vec2u,
    prev: vec2u,
}

/// Source indices for one side of the split. Slots 0..2 select a
/// corner of the original face. Slot 3 is the application's sample for
/// this side, which can differ across a seam. Both triples follow the
/// winding of the corresponding destination face.
public const SPLIT_SAMPLE = 3u;

public struct SplitCorners {
    ok: bool,
    /// Original face ID, after commit.
    parent: vec3u,
    /// New face ID, during initialization.
    child: vec3u,
}

/// Local. Side 0 runs along the stored edge, side 1 against it.
/// A boundary has exactly one present side, which can be either one.
public fn split_corners(q: SplitOffer, side: u32) -> SplitCorners {
    if !q.ok || side >= 2u || q.faces[side] == INVALID { return SplitCorners(); }
    let start = q.slots[side];
    let third = (start + 2u) % 3u;
    let first = vec3(start, SPLIT_SAMPLE, third);
    let second = vec3(SPLIT_SAMPLE, (start + 1u) % 3u, third);
    if side == 0u { return SplitCorners(true, first, second); }
    return SplitCorners(true, second, first);
}

public fn split_offer(mesh: MeshWords, d: MeshDesc, e: u32) -> SplitOffer {
    var q: SplitOffer;
    if e >= d.edge_count { return q; }
    q.edge = e;
    q.ends = edge_vertices(mesh, d, e);
    q.faces = edge_faces(mesh, d, e);
    q.opposite = vec2u(INVALID);
    if q.faces.x == q.faces.y { return q; }
    q.boundary = any(q.faces == vec2u(INVALID));
    for (var k = 0u; k < 2u; k++) {
        let f = q.faces[k];
        if f == INVALID { continue; }
        let site = checked_face(mesh, d, f);
        if !site.ok { return q; }
        let w = pack_face_edge(e, k == 1u);
        for (var i = 0u; i < 3u; i++) {
            if site.outer[i] == w {
                q.slots[k] = i;
                q.next[k] = site.outer[(i + 1u) % 3u];
                q.prev[k] = site.outer[(i + 2u) % 3u];
                q.opposite[k] = site.vertices[(i + 2u) % 3u];
            }
        }
        if q.opposite[k] == INVALID { return q; }
    }
    // A pillow would create two edges between n and the same vertex.
    q.ok = q.opposite.x != q.opposite.y;
    return q;
}

/// One conservative selection round. Clear live vertex claims to INVALID
/// before bidding. Synchronize storage after clearing, after the bids,
/// and after testing the winners. Ineligible edges must not bid.
public fn split_claim(claims: ClaimWords, d: MeshDesc, q: SplitOffer) {
    claim_slot(claims, d, q, q.edge);
}

public fn split_won(claims: ClaimWords, d: MeshDesc, q: SplitOffer) -> bool {
    return won_slot(claims, d, q, q.edge);
}

/// Use a single completed order over the original edges throughout:
/// claims, winner checks and the flags passed to reserve_growth. The
/// dense slots are unique even when application keys are duplicated.
public fn split_claim_ordered(
    claims: ClaimWords, d: MeshDesc, q: SplitOffer, edits: EditWords, order: EditOrder,
) {
    claim_slot(claims, d, q, edit_slot(edits, order, q.edge));
}

public fn split_won_ordered(
    claims: ClaimWords, d: MeshDesc, q: SplitOffer, edits: EditWords, order: EditOrder,
) -> bool {
    return won_slot(claims, d, q, edit_slot(edits, order, q.edge));
}

fn claim_slot(claims: ClaimWords, d: MeshDesc, q: SplitOffer, slot: u32) {
    if !q.ok || slot == INVALID { return; }
    let ids = vec4(q.ends, q.opposite);
    for (var i = 0u; i < 4u; i++) {
        if ids[i] != INVALID { atomicMin(&(*claims)[d.claim_base + ids[i]], slot); }
    }
}

fn won_slot(claims: ClaimWords, d: MeshDesc, q: SplitOffer, slot: u32) -> bool {
    if !q.ok || slot == INVALID { return false; }
    let ids = vec4(q.ends, q.opposite);
    for (var i = 0u; i < 4u; i++) {
        if ids[i] != INVALID && atomicLoad(&(*claims)[d.claim_base + ids[i]]) != slot { return false; }
    }
    return true;
}

/// New IDs local to the mesh. One additional half plus one spoke and
/// one additional face per live side. The original edge keeps its ID.
public struct SplitDelta {
    vertex: u32,
    other: u32,
    spokes: vec2u,
    children: vec2u,
}

public fn split_delta(d: MeshDesc, q: SplitOffer, rank: u32) -> SplitDelta {
    let cost = split_cost(q.boundary);
    let first = d.edge_count + cost.edges * rank;
    let child = d.face_count + cost.faces * rank;
    var delta = SplitDelta(d.vertex_count + rank, first, vec2u(INVALID), vec2u(INVALID));
    var offset = 0u;
    for (var k = 0u; k < 2u; k++) {
        if q.faces[k] != INVALID {
            delta.spokes[k] = first + 1u + offset;
            delta.children[k] = child + offset;
            offset++;
        }
    }
    return delta;
}

fn rank_fits(d: MeshDesc, q: SplitOffer, rank: u32) -> bool {
    let cost = split_cost(q.boundary);
    return q.ok && rank < d.vertex_capacity - d.vertex_count
        && rank < (d.edge_capacity - d.edge_count) / cost.edges
        && rank < (d.face_capacity - d.face_count) / cost.faces;
}

/// Each winner initializes only fresh rows. The entry of n names the
/// outgoing boundary half when there is only one incident face.
@if(!mesh_read_only)
public fn split_initialize(mesh: MeshWords, d: MeshDesc, q: SplitOffer, rank: u32) {
    if !rank_fits(d, q, rank) { return; }
    let delta = split_delta(d, q, rank);
    let r = delta.other;
    set_edge_vertices(mesh, d, r, vec2(delta.vertex, q.ends.y));
    set_edge_faces(mesh, d, r, delta.children);
    set_vertex_edge(mesh, d, delta.vertex,
        select(pack_face_edge(r, false), pack_face_edge(q.edge, true), q.faces.x == INVALID));
    if q.faces.x != INVALID {
        let s = delta.spokes.x;
        set_edge_vertices(mesh, d, s, vec2(delta.vertex, q.opposite.x));
        set_edge_faces(mesh, d, s, vec2(q.faces.x, delta.children.x));
        set_face_edges(mesh, d, delta.children.x,
            vec3(pack_face_edge(r, false), q.next.x, pack_face_edge(s, true)));
    }
    if q.faces.y != INVALID {
        let s = delta.spokes.y;
        set_edge_vertices(mesh, d, s, vec2(delta.vertex, q.opposite.y));
        set_edge_faces(mesh, d, s, vec2(delta.children.y, q.faces.y));
        set_face_edges(mesh, d, delta.children.y,
            vec3(pack_face_edge(r, true), pack_face_edge(s, false), q.prev.y));
    }
}

/// After initialization and a storage barrier. Winners have disjoint
/// vertices, hence no shared faces, edges or vertex entries.
@if(!mesh_read_only)
public fn split_commit(mesh: MeshWords, d: MeshDesc, q: SplitOffer, rank: u32) {
    if !rank_fits(d, q, rank) { return; }
    let delta = split_delta(d, q, rank);
    set_edge_vertices(mesh, d, q.edge, vec2(q.ends.x, delta.vertex));
    if vertex_edge(mesh, d, q.ends.y) == pack_face_edge(q.edge, true) {
        set_vertex_edge(mesh, d, q.ends.y, pack_face_edge(delta.other, true));
    }
    if q.faces.x != INVALID {
        set_face_edges(mesh, d, q.faces.x,
            vec3(pack_face_edge(q.edge, false), pack_face_edge(delta.spokes.x, false), q.prev.x));
        let moved = q.next.x;
        set_edge_face(mesh, d, packed_edge(moved), packed_reversed(moved), delta.children.x);
    }
    if q.faces.y != INVALID {
        set_face_edges(mesh, d, q.faces.y,
            vec3(pack_face_edge(q.edge, true), q.next.y, pack_face_edge(delta.spokes.y, true)));
        let moved = q.prev.y;
        set_edge_face(mesh, d, packed_edge(moved), packed_reversed(moved), delta.children.y);
    }
}
