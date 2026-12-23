//! Collapse one or more edges and update mesh connectivity. Require a checked
//! descriptor, simplicial topology, and exclusive ownership through
//! publication. The caller chooses geometry, checks features and transfers
//! attributes. Plan and check all resources before making any changes.
import package::mesh::layout::{
    INVALID, MeshDesc, MeshWords, ClaimWords, edge_vertices, edge_faces, face_edges,
    packed_edge, packed_reversed, pack_face_edge,
};
@if(!mesh_read_only)
import package::mesh::layout::{
    set_edge_vertices, set_edge_faces, set_edge_face, set_face_edges, set_vertex_edge,
    set_mesh_shrink,
};
import package::edit::retire::{RowRetirement, retire_rows, remaining_row, source_row};
import package::edit::compact::{
    Deletions, RowMoves, begin_deletions, mark_deleted, finish_deletions, move_source, move_destination,
};
import package::mesh::layout::EditWords;
import package::edit::collapse::{CollapseOffer, COLLAPSE_ALLOWED};
import nibe_gpu::collectives::broadcast::broadcast_u32;
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};

/// All IDs and packed words in the plan refer to the old snapshot.
/// Opposite each side, discard the leg at the removed endpoint and
/// keep the leg at the surviving endpoint. Both packed words run in
/// the direction of that side's deleted triangle.
public struct CollapsePlan {
    ok: bool,
    kept: u32,
    removed: u32,
    dropped: vec2u,
    preserve: vec2u,
    vertices: RowRetirement,
    edges: RowRetirement,
    faces: RowRetirement,
}

// Return the dropped and preserved legs in deleted-face orientation.
fn legs(q: CollapseOffer, k: u32) -> vec2u {
    let pair = vec2u(q.site.prev[k], q.site.next[k]);
    return select(pair, pair.yx, q.site.ends[k] == q.kept);
}

/// Use a fresh collapse_offer on this descriptor. One claim word per
/// surviving vertex is required for deterministic VE repair.
public fn plan_collapse(d: MeshDesc, q: CollapseOffer, claim_words: u32) -> CollapsePlan {
    var p: CollapsePlan;
    if q.status != COLLAPSE_ALLOWED { return p; }
    p.kept = q.kept;
    p.removed = q.removed;
    p.vertices = retire_rows(d.vertex_count, vec3u(q.removed, INVALID, INVALID));
    if !p.vertices.ok || d.claim_base > claim_words || p.vertices.after > claim_words - d.claim_base {
        return p;
    }
    p.dropped = vec2u(INVALID);
    p.preserve = vec2u(INVALID);
    var dead = vec3u(q.site.edge, INVALID, INVALID);
    for (var k = 0u; k < 2u; k++) {
        if q.site.faces[k] == INVALID { continue; }
        let pair = legs(q, k);
        p.dropped[k] = pair.x;
        p.preserve[k] = pair.y;
        dead[k + 1u] = packed_edge(p.dropped[k]);
    }
    p.edges = retire_rows(d.edge_count, dead);
    p.faces = retire_rows(d.face_count, vec3u(q.site.faces, INVALID));
    p.ok = p.edges.ok && p.faces.ok;
    return p;
}

/// Where an original vertex now lands. Unlike remaining_row, map the
/// removed endpoint to its replacement as well.
public fn contracted_vertex(p: CollapsePlan, old: u32) -> u32 {
    return remaining_row(p.vertices, select(old, p.kept, old == p.removed));
}

// Each surviving incidence of a discarded leg is its reverse. After
// substitution this runs in exactly the direction vacated by the other
// leg. The surviving triangle's corner order stays unchanged.
fn new_word(p: CollapsePlan, old: u32) -> u32 {
    var word = old;
    for (var k = 0u; k < 2u; k++) {
        if p.dropped[k] != INVALID && (old ^ 1u) == p.dropped[k] {
            word = p.preserve[k];
        }
    }
    let e = remaining_row(p.edges, packed_edge(word));
    return pack_face_edge(e, packed_reversed(word));
}

/// Collective. Call uniformly with the same successful plan. Finish all
/// original-row reads before mutation. This changes only the topology
/// rows and claims. Use publish_collapse after transferring attributes.
@if(!mesh_read_only)
public fn apply_collapse(mesh: MeshWords, claims: ClaimWords, d: MeshDesc, p: CollapsePlan, ctx: WorkgroupContext) {
    if broadcast_u32(u32(p.ok), 0u, ctx) == 0u { return; }
    storageBarrier();
    // Each destination reads either itself or an unmodified tail row.
    // No other destination will read or write its source or its target.
    for (var e = ctx.index; e < p.edges.after; e += WORKGROUP_SIZE) {
        let old = edge_vertices(mesh, d, source_row(p.edges, e));
        let ends = vec2u(contracted_vertex(p, old.x), contracted_vertex(p, old.y));
        set_edge_vertices(mesh, d, e, ends);
        set_edge_faces(mesh, d, e, vec2u(INVALID));
    }
    for (var f = ctx.index; f < p.faces.after; f += WORKGROUP_SIZE) {
        let row = face_edges(mesh, d, source_row(p.faces, f));
        let out = vec3u(new_word(p, row.x), new_word(p, row.y), new_word(p, row.z));
        set_face_edges(mesh, d, f, out);
    }
    let live = vec3u(p.vertices.after, p.edges.after, p.faces.after);
    repair(mesh, claims, d, live, ctx);
}

// Collective. EV and FE hold gathered rows, EF is cleared. No more old
// topology reads. Both the single and batch paths use the same seeds.
@if(!mesh_read_only)
fn repair(mesh: MeshWords, claims: ClaimWords, d: MeshDesc, live: vec3u, ctx: WorkgroupContext) {
    for (var v = ctx.index; v < live.x; v += WORKGROUP_SIZE) {
        atomicStore(&(*claims)[d.claim_base + v], INVALID);
    }
    storageBarrier();

    // Each oriented edge belongs to at most one surviving face.
    for (var f = ctx.index; f < live.z; f += WORKGROUP_SIZE) {
        let row = face_edges(mesh, d, f);
        for (var k = 0u; k < 3u; k++) {
            let w = row[k];
            set_edge_face(mesh, d, packed_edge(w), packed_reversed(w), f);
        }
    }
    for (var e = ctx.index; e < live.y; e += WORKGROUP_SIZE) {
        let ends = edge_vertices(mesh, d, e);
        for (var k = 0u; k < 2u; k++) {
            atomicMin(&(*claims)[d.claim_base + ends[k]], 2u * e + k);
        }
    }

    // The tail has no more readers. Restore the same spare rows a
    // builder would supply, ready for a later growing edit.
    for (var v = live.x + ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
        set_vertex_edge(mesh, d, v, INVALID);
    }
    for (var e = live.y + ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        set_edge_vertices(mesh, d, e, vec2u(INVALID));
        set_edge_faces(mesh, d, e, vec2u(INVALID));
    }
    for (var f = live.z + ctx.index; f < d.face_count; f += WORKGROUP_SIZE) {
        set_face_edges(mesh, d, f, vec3u(INVALID));
    }
    storageBarrier();

    for (var v = ctx.index; v < live.x; v += WORKGROUP_SIZE) {
        set_vertex_edge(mesh, d, v, atomicLoad(&(*claims)[d.claim_base + v]));
    }
    storageBarrier();
    // A boundary vertex has exactly one outgoing boundary half-edge.
    // Override its minimum seed after all general VE writes finish.
    for (var e = ctx.index; e < live.y; e += WORKGROUP_SIZE) {
        let faces = edge_faces(mesh, d, e);
        if any(faces == vec2u(INVALID)) {
            let side = u32(faces.x == INVALID);
            let v = edge_vertices(mesh, d, e)[side];
            set_vertex_edge(mesh, d, v, 2u * e + side);
        }
    }
    storageBarrier();
}

/// Collective. Publish only after the topology, tables and attributes
/// are ready. Re-read the descriptor before making another offer.
@if(!mesh_read_only)
public fn publish_collapse(mesh: MeshWords, m: u32, p: CollapsePlan, revision: u32, ctx: WorkgroupContext) {
    storageBarrier();
    if ctx.index == 0u && p.ok {
        let counts = vec3u(p.vertices.after, p.edges.after, p.faces.after);
        set_mesh_shrink(mesh, m, counts, revision);
    }
    storageBarrier();
}

/// Batch path. Keep the temporary storage disjoint from offers and
/// priority keys. The two substitution tables use original row IDs.
public struct CollapseMarks {
    ok: bool,
    vmap: u32,
    emap: u32,
    vertices: Deletions,
    edges: Deletions,
    faces: Deletions,
}

public struct CollapseBatch {
    ok: bool,
    vmap: u32,
    emap: u32,
    vertices: RowMoves,
    edges: RowMoves,
    faces: RowMoves,
}

/// Collective. Reserve `3*V + 3*E + 2*F` temporary storage words. Pass
/// the claim binding length in words. Check this before bidding.
public fn begin_collapses(
    words: EditWords, base: u32, d: MeshDesc, claim_words: u32, ctx: WorkgroupContext,
) -> CollapseMarks {
    let v = d.vertex_count;
    let e = d.edge_count;
    let f = d.face_count;
    let length = arrayLength(words);
    let fits = base <= length && v <= (length - base) / 3u
        && e <= (length - base - 3u * v) / 3u
        && f <= (length - base - 3u * v - 3u * e) / 2u
        && d.claim_base <= claim_words && v <= claim_words - d.claim_base;
    if broadcast_u32(u32(fits), 0u, ctx) == 0u { return CollapseMarks(); }
    let emap = base + v;
    for (var i = ctx.index; i < v; i += WORKGROUP_SIZE) { (*words)[base + i] = i; }
    for (var i = ctx.index; i < e; i += WORKGROUP_SIZE) { (*words)[emap + i] = INVALID; }
    let begin = emap + e;
    let vertices = begin_deletions(words, begin, v, ctx);
    let edges = begin_deletions(words, begin + 2u * v, e, ctx);
    let faces = begin_deletions(words, begin + 2u * v + 2u * e, f, ctx);
    return CollapseMarks(true, base, emap, vertices, edges, faces);
}

/// Per winning offer, exactly once. Require collapse_won with a unique
/// slot on the same snapshot. No other winner writes any of these rows.
public fn mark_collapse(words: EditWords, p: CollapseMarks, q: CollapseOffer) {
    if !p.ok || q.status != COLLAPSE_ALLOWED { return; }
    mark_deleted(words, p.vertices, q.removed);
    mark_deleted(words, p.edges, q.site.edge);
    (*words)[p.vmap + q.removed] = q.kept;
    for (var k = 0u; k < 2u; k++) {
        let face = q.site.faces[k];
        if face == INVALID { continue; }
        let pair = legs(q, k);
        let erased = packed_edge(pair.x);
        mark_deleted(words, p.faces, face);
        mark_deleted(words, p.edges, erased);
        // Only the reverse incidence of the dropped leg can survive.
        (*words)[p.emap + erased] = pair.y;
    }
}

/// Collective. All marks must be complete. Needs WORKGROUP_SIZE ordinary
/// scratch words. No change to live topology, attributes or handles.
public fn finish_collapses(words: EditWords, p: CollapseMarks, ctx: WorkgroupContext) -> CollapseBatch {
    let v = finish_deletions(words, p.vertices, ctx);
    let e = finish_deletions(words, p.edges, ctx);
    let f = finish_deletions(words, p.faces, ctx);
    return CollapseBatch(p.ok && v.ok && e.ok && f.ok, p.vmap, p.emap, v, e, f);
}

/// Resolve an original vertex to its final live row, including every
/// removed vertex. Its replacement may itself have moved from the tail.
public fn batch_vertex(words: EditWords, p: CollapseBatch, old: u32) -> u32 {
    if !p.ok || old >= p.vertices.before { return INVALID; }
    return move_destination(words, p.vertices, (*words)[p.vmap + old]);
}

fn batch_word(words: EditWords, p: CollapseBatch, old: u32) -> u32 {
    let other = (*words)[p.emap + packed_edge(old)];
    let word = select(old, other, other != INVALID);
    return pack_face_edge(move_destination(words, p.edges, packed_edge(word)), packed_reversed(word));
}

/// Collective. Require a successful plan and completed preflights. Gather
/// topology in place. Transfer attributes and handles separately before
/// publishing. Empty rounds leave even the chosen incident seeds intact.
@if(!mesh_read_only)
public fn apply_collapses(
    mesh: MeshWords, claims: ClaimWords, d: MeshDesc, words: EditWords, p: CollapseBatch, ctx: WorkgroupContext,
) {
    let changed = p.ok && p.vertices.after < p.vertices.before;
    if broadcast_u32(u32(changed), 0u, ctx) == 0u { return; }
    storageBarrier();
    for (var e = ctx.index; e < p.edges.after; e += WORKGROUP_SIZE) {
        let old = edge_vertices(mesh, d, move_source(words, p.edges, e));
        let ends = vec2u(batch_vertex(words, p, old.x), batch_vertex(words, p, old.y));
        set_edge_vertices(mesh, d, e, ends);
        set_edge_faces(mesh, d, e, vec2u(INVALID));
    }
    for (var f = ctx.index; f < p.faces.after; f += WORKGROUP_SIZE) {
        let row = face_edges(mesh, d, move_source(words, p.faces, f));
        let out = vec3u(batch_word(words, p, row.x), batch_word(words, p, row.y), batch_word(words, p, row.z));
        set_face_edges(mesh, d, f, out);
    }
    let live = vec3u(p.vertices.after, p.edges.after, p.faces.after);
    repair(mesh, claims, d, live, ctx);
}

/// Collective. Empty rounds must not advance the revision.
@if(!mesh_read_only)
public fn publish_collapses(mesh: MeshWords, m: u32, p: CollapseBatch, revision: u32, ctx: WorkgroupContext) {
    storageBarrier();
    if ctx.index == 0u && p.ok && p.vertices.after < p.vertices.before {
        let counts = vec3u(p.vertices.after, p.edges.after, p.faces.after);
        set_mesh_shrink(mesh, m, counts, revision);
    }
    storageBarrier();
}
