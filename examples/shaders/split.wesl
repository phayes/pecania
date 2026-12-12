// One subdivision round. Reuse claims and edits after validation.
// Each mesh requests either interior or boundary splits in this round.
// Edge rows carry optional feature labels, two independent chart samples,
// the request and the provenance of a successful edit.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import mopmesh::workgroup::layout::{INVALID, MeshDesc, mesh_desc_checked, packed_edge};
import mopmesh::workgroup::order::{edit_keys, set_edit_key, sort_edits, edit_slot};
import mopmesh::workgroup::validate::{ValidationReport, VALIDATION_OK};
import mopmesh::workgroup::growth::{GrowthRows, growth_bindings, reserve_growth, publish_growth};
import mopmesh::workgroup::split::{
    SplitOffer, split_cost, strictly_between_grid, split_offer, split_corners,
    split_claim_ordered, split_won_ordered, split_delta, split_initialize, split_commit,
};

struct Vertex {
    point: vec2i,
    locked: u32,
    dirty: u32,
}

struct Edge {
    feature: u32,
    dirty: u32,
    priority: u32,
    tie: u32,
    request: u32, // 1 free edge, 2 also permit subdividing a feature
    x: i32,
    y: i32,
    samples: array<u32, 2>,
    vertex: u32,
    other: u32,
    spokes: array<u32, 2>,
    children: array<u32, 2>,
}

struct Face {
    corners: array<u32, 3>,
    material: u32,
    locked: u32,
    dirty: u32,
}

struct Result {
    ok: u32,
    eligible: u32, // winners before the capacity cut
    admitted: u32,
    missing: u32,
    original_edges: u32,
    limited_by: u32, // GrowthPlan.limited_by for a successful plan
    short_live: u32, // missing live values on REFUSED_LIVE_ROWS
    refusal: u32,
    revision: u32, // published revision when ok
}

struct Round {
    ranked: u32,
    boundary: u32,
    result: Result,
}

@group(0) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> claims: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> edits: array<u32>;
@group(0) @binding(3) var<storage, read> checks: array<ValidationReport>;
@group(0) @binding(4) var<storage, read_write> vertices: array<Vertex>;
@group(0) @binding(5) var<storage, read_write> edges: array<Edge>;
@group(0) @binding(6) var<storage, read_write> faces: array<Face>;
@group(0) @binding(7) var<storage, read_write> rounds: array<Round>;

const NONE = 0u;
const OTHER_ROUND = 1u;
const BAD_SITE = 2u;
const LOCKED = 3u;
const BAD_POINT = 4u;
const CONFLICT = 5u;
const NO_ROOM = 6u;
const DONE = 7u;

const REFUSED_LAYOUT = 1u;
const REFUSED_TOPOLOGY = 2u;
const REFUSED_LIVE_ROWS = 3u;
const REFUSED_SCAN = 4u;
const REFUSED_PREVIOUS = 5u;

fn classify(d: MeshDesc, q: SplitOffer, request: Edge, boundary: bool) -> u32 {
    if !q.ok || request.request > 2u { return BAD_SITE; }
    if q.boundary != boundary { return OTHER_ROUND; }
    if request.feature != 0u && request.request != 2u { return LOCKED; }
    for (var k = 0u; k < 2u; k++) {
        if vertices[d.vertex_base + q.ends[k]].locked != 0u { return LOCKED; }
        if q.faces[k] != INVALID && (faces[d.face_base + q.faces[k]].locked != 0u ||
            vertices[d.vertex_base + q.opposite[k]].locked != 0u) { return LOCKED; }
    }
    let a = vertices[d.vertex_base + q.ends.x].point;
    let b = vertices[d.vertex_base + q.ends.y].point;
    if !strictly_between_grid(a, b, vec2(request.x, request.y)) { return BAD_POINT; }
    return NO_ROOM; // provisionally eligible
}

fn transfer(old: Face, value: u32, slots: vec3u) -> array<u32, 3> {
    let src = array(old.corners[0], old.corners[1], old.corners[2], value);
    return array(src[slots.x], src[slots.y], src[slots.z]);
}

fn initialize(d: MeshDesc, q: SplitOffer, rank: u32) {
    let delta = split_delta(d, q, rank);
    let parent = edges[d.edge_base + q.edge];
    split_initialize(&mesh, d, q, rank);
    vertices[d.vertex_base + delta.vertex] = Vertex(vec2(parent.x, parent.y), 0u, 1u);
    var half_edge: Edge;
    half_edge.dirty = 1u;
    half_edge.feature = parent.feature;
    edges[d.edge_base + delta.other] = half_edge;
    for (var k = 0u; k < 2u; k++) {
        let map = split_corners(q, k);
        if !map.ok { continue; }
        var spoke: Edge;
        spoke.dirty = 1u;
        edges[d.edge_base + delta.spokes[k]] = spoke;
        let old = faces[d.face_base + q.faces[k]];
        var child: Face;
        child.material = old.material;
        child.dirty = 1u;
        child.corners = transfer(old, parent.samples[k], map.child);
        faces[d.face_base + delta.children[k]] = child;
    }
}

// Only preselected, vertex-disjoint winners may read or write their
// original rows here. Preserve the feature identity on both halves.
fn commit(d: MeshDesc, q: SplitOffer, rank: u32) {
    let delta = split_delta(d, q, rank);
    let e = d.edge_base + q.edge;
    split_commit(&mesh, d, q, rank);
    edges[e].dirty = 1u;
    edges[e].request = 0u;
    edges[e].vertex = delta.vertex;
    edges[e].other = delta.other;
    for (var k = 0u; k < 2u; k++) {
        vertices[d.vertex_base + q.ends[k]].dirty = 1u;
        edges[e].children[k] = delta.children[k];
        edges[e].spokes[k] = delta.spokes[k];
        let map = split_corners(q, k);
        if !map.ok { continue; }
        vertices[d.vertex_base + q.opposite[k]].dirty = 1u;
        edges[d.edge_base + packed_edge(q.next[k])].dirty = 1u;
        edges[d.edge_base + packed_edge(q.prev[k])].dirty = 1u;
        let at = d.face_base + q.faces[k];
        let old = faces[at];
        faces[at].corners = transfer(old, edges[e].samples[k], map.parent);
        faces[at].dirty = 1u;
    }
}

// A retry consumes the immediately preceding report and decision rows.
// The host keeps them paired. Reject refused or stale reports before
// looking at any decisions, even after a successful revalidation.
fn matches_previous(last: Result, d: MeshDesc, boundary: bool) -> bool {
    if last.ok != 1u || last.revision != d.revision || last.original_edges > d.edge_count ||
        last.eligible > last.original_edges || last.admitted > last.eligible ||
        (last.limited_by != 0u) != (last.eligible > last.admitted) { return false; }
    let added = d.edge_count - last.original_edges;
    let cost = split_cost(boundary).edges;
    return added % cost == 0u && added / cost == last.admitted;
}

fn run_round(ctx: WorkgroupContext, m: u32, retrying: bool) {
    if m >= arrayLength(&rounds) { return; }
    let checked = mesh_desc_checked(&mesh, m, arrayLength(&claims), arrayLength(&edits));
    let d = checked.desc;
    // Check the order before using any edit_slot result as a subscript.
    let total = d.edge_count;
    // Decisions start at a fixed offset across rounds. A lane can read
    // its own prior decision before replacing it. Ranked slots come later.
    let status = d.edit_base;
    let ranks = status + total;
    let raw = edit_keys(&edits, ranks + total, total, rounds[m].ranked != 0u);
    let boundary = rounds[m].boundary != 0u;
    // One provenance record per original edge. Check all live rows
    // before reading requests, then admit only complete new rows.
    let lengths = GrowthRows(arrayLength(&vertices), arrayLength(&edges), arrayLength(&faces));
    let bindings = growth_bindings(d, lengths, INVALID);
    var refusal = 0u;
    var retry_count = 0u;
    if !checked.ok || !raw.ok {
        refusal = REFUSED_LAYOUT;
    } else if m >= arrayLength(&checks) || checks[m].status != VALIDATION_OK {
        refusal = REFUSED_TOPOLOGY;
    } else if bindings.short_live != 0u {
        refusal = REFUSED_LIVE_ROWS;
    } else if retrying && ctx.index == 0u {
        let last = rounds[m].result;
        if !matches_previous(last, d, boundary) {
            refusal = REFUSED_PREVIOUS;
        } else if last.limited_by != 0u {
            retry_count = last.original_edges;
        }
    }
    let reason = broadcast_u32(refusal, 0u, ctx);
    if reason != 0u {
        if ctx.index == 0u {
            let short = select(0u, bindings.short_live, reason == REFUSED_LIVE_ROWS);
            rounds[m].result = Result(0u, 0u, 0u, 0u, 0u, 0u, short, reason, 0u);
        }
        return;
    }

    if retrying {
        let pending = broadcast_u32(retry_count, 0u, ctx);
        if pending == 0u {
            // Unaffected neighbors need fresh decisions but no sort or scan.
            for (var e = ctx.index; e < total; e += WORKGROUP_SIZE) {
                edits[status + e] = NONE;
            }
            if ctx.index == 0u {
                rounds[m].result = Result(1u, 0u, 0u, 0u, total, 0u, 0u, 0u, d.revision);
            }
            return;
        }
        retry_count = pending;
    }
    if raw.ranked {
        for (var e = ctx.index; e < total; e += WORKGROUP_SIZE) {
            let row = edges[d.edge_base + e];
            set_edit_key(&edits, raw, e, vec2(row.priority, row.tie));
        }
    }
    let order = sort_edits(&edits, raw, ctx);
    for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
        atomicStore(&claims[d.claim_base + v], INVALID);
    }
    storageBarrier();
    for (var e = ctx.index; e < total; e += WORKGROUP_SIZE) {
        let request = edges[d.edge_base + e];
        var decision = NONE;
        let consider = !retrying || (e < retry_count && edits[status + e] == NO_ROOM);
        if consider && request.request != 0u {
            let q = split_offer(&mesh, d, e);
            decision = classify(d, q, request, boundary);
            if decision == NO_ROOM { split_claim_ordered(&claims, d, q, &edits, order); }
        }
        edits[status + e] = decision;
    }
    storageBarrier();
    for (var e = ctx.index; e < total; e += WORKGROUP_SIZE) {
        var winner = edits[status + e] == NO_ROOM;
        if winner && !split_won_ordered(&claims, d, split_offer(&mesh, d, e), &edits, order) {
            winner = false;
            edits[status + e] = CONFLICT;
        }
        edits[ranks + edit_slot(&edits, order, e)] = select(0u, 1u, winner);
    }
    let plan = reserve_growth(&edits, ranks, total, d, split_cost(boundary), bindings.room, ctx);
    for (var e = ctx.index; e < total; e += WORKGROUP_SIZE) {
        let rank = edits[ranks + edit_slot(&edits, order, e)];
        if rank < plan.admitted { initialize(d, split_offer(&mesh, d, e), rank); }
    }
    storageBarrier();
    for (var e = ctx.index; e < total; e += WORKGROUP_SIZE) {
        let rank = edits[ranks + edit_slot(&edits, order, e)];
        if rank < plan.admitted {
            commit(d, split_offer(&mesh, d, e), rank);
            edits[status + e] = DONE;
        }
    }
    publish_growth(&mesh, m, plan, d.revision + 1u, ctx);
    if ctx.index == 0u {
        rounds[m].result = Result(
            u32(plan.ok), plan.eligible, plan.admitted, plan.missing, total,
            plan.limited_by, 0u, select(REFUSED_SCAN, 0u, plan.ok),
            d.revision + u32(plan.admitted > 0u),
        );
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn split(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    run_round(ctx, group.x, false);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn retry(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    run_round(ctx, group.x, true);
}
