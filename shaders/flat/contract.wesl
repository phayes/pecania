// One contraction per mesh per round. Require a checked descriptor,
// simplicial topology, and exclusive ownership through publication.
// The caller chooses geometry, checks features and transfers attributes.
// Plan and check all resources before making any changes.
import super::layout::{
    INVALID, MeshDesc, MeshWords, ClaimWords, edge_vertices, edge_faces, face_edges,
    packed_edge, packed_reversed, pack_face_edge,
};
@if(!mesh_read_only)
import super::layout::{
    set_edge_vertices, set_edge_faces, set_edge_face, set_face_edges, set_vertex_edge,
    set_mesh_shrink,
};
import super::retire::{RowRetirement, retire_rows, remaining_row, source_row};
import super::collapse::{CollapseOffer, COLLAPSE_ALLOWED};
import nibe_gpu::collectives::broadcast::broadcast_u32;
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};

// All IDs and packed words in the plan refer to the old snapshot.
// Opposite each side, discard the leg at the removed endpoint and
// keep the leg at the surviving endpoint. Both packed words run in
// the direction of that side's deleted triangle.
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

// Use a fresh collapse_offer on this descriptor. One claim word per
// surviving vertex is required for deterministic VE repair.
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
        let forward = q.site.ends[k] == q.kept;
        p.dropped[k] = select(q.site.prev[k], q.site.next[k], forward);
        p.preserve[k] = select(q.site.next[k], q.site.prev[k], forward);
        dead[k + 1u] = packed_edge(p.dropped[k]);
    }
    p.edges = retire_rows(d.edge_count, dead);
    p.faces = retire_rows(d.face_count, vec3u(q.site.faces, INVALID));
    p.ok = p.edges.ok && p.faces.ok;
    return p;
}

// Where an original vertex now lands. Unlike remaining_row, map the
// removed endpoint to its replacement as well.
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

// Collective. Call uniformly with the same successful plan. Finish all
// original-row reads before mutation. This changes only the topology
// rows and claims. Use publish_collapse after transferring attributes.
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
    for (var v = ctx.index; v < p.vertices.after; v += WORKGROUP_SIZE) {
        atomicStore(&(*claims)[d.claim_base + v], INVALID);
    }
    storageBarrier();

    // Each oriented edge belongs to at most one surviving face.
    for (var f = ctx.index; f < p.faces.after; f += WORKGROUP_SIZE) {
        let row = face_edges(mesh, d, f);
        for (var k = 0u; k < 3u; k++) {
            let w = row[k];
            set_edge_face(mesh, d, packed_edge(w), packed_reversed(w), f);
        }
    }
    for (var e = ctx.index; e < p.edges.after; e += WORKGROUP_SIZE) {
        let ends = edge_vertices(mesh, d, e);
        for (var k = 0u; k < 2u; k++) {
            atomicMin(&(*claims)[d.claim_base + ends[k]], 2u * e + k);
        }
    }

    // The tail has no more readers. Restore the same spare rows a
    // builder would supply, ready for a later growing edit.
    if ctx.index == 0u {
        set_vertex_edge(mesh, d, p.vertices.after, INVALID);
        for (var e = p.edges.after; e < p.edges.before; e++) {
            set_edge_vertices(mesh, d, e, vec2u(INVALID));
            set_edge_faces(mesh, d, e, vec2u(INVALID));
        }
        for (var f = p.faces.after; f < p.faces.before; f++) {
            set_face_edges(mesh, d, f, vec3u(INVALID));
        }
    }
    storageBarrier();

    for (var v = ctx.index; v < p.vertices.after; v += WORKGROUP_SIZE) {
        set_vertex_edge(mesh, d, v, atomicLoad(&(*claims)[d.claim_base + v]));
    }
    storageBarrier();
    // A boundary vertex has exactly one outgoing boundary half-edge.
    // Override its minimum seed after all general VE writes finish.
    for (var e = ctx.index; e < p.edges.after; e += WORKGROUP_SIZE) {
        let faces = edge_faces(mesh, d, e);
        if any(faces == vec2u(INVALID)) {
            let side = u32(faces.x == INVALID);
            let v = edge_vertices(mesh, d, e)[side];
            set_vertex_edge(mesh, d, v, 2u * e + side);
        }
    }
    storageBarrier();
}

// Collective. Publish only after the topology, tables and attributes
// are ready. Re-read the descriptor before making another offer.
@if(!mesh_read_only)
public fn publish_collapse(mesh: MeshWords, m: u32, p: CollapsePlan, revision: u32, ctx: WorkgroupContext) {
    storageBarrier();
    if ctx.index == 0u && p.ok {
        let counts = vec3u(p.vertices.after, p.edges.after, p.faces.after);
        set_mesh_shrink(mesh, m, counts, revision);
    }
    storageBarrier();
}
