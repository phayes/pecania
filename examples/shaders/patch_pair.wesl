// Bounded device-tier experiment. One global mesh consists of exactly
// two overlapping, locally valid flat patches. No external readers or
// additional replicas. Require a checked, dense layout and matching
// full-capacity identity storage, as produced by the host fixture.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import nibe_gpu::collectives::reduce::{reduce_sum_u32, reduce_or_u32};
import workgroup::scratch::scratch_max_missing;
import mopmesh::workgroup::layout::{
    INVALID, MeshDesc, mesh_desc_checked_rows, edge_vertices, face_edges,
    MeshWords, set_mesh_growth, set_edge_vertices, set_edge_faces, set_face_edges,
    set_vertex_edge, vertex_edge, edge_faces,
};
import mopmesh::workgroup::split::{SplitOffer, split_offer, split_delta, split_initialize, split_commit};
import mopmesh::workgroup::query::{face_corners, edge_is_boundary};
import mopmesh::workgroup::validate::{ValidationReport, VALIDATION_OK, FAULT_KINDS};

@group(0) @binding(0) var<storage, read_write> patches: array<u32>;
// Global ID, owner (0 or 1), snapshot revision, payload. Edge tag bit
// zero denotes a true surface boundary, not a local ribbon cut.
@group(0) @binding(1) var<storage, read_write> rows: array<vec4u>;
@group(0) @binding(2) var<storage, read> checks: array<ValidationReport>;
// Expected global counts and revision. IDs of each kind form [0,count).
@group(0) @binding(3) var<storage, read> expected: array<vec4u>;
@group(0) @binding(4) var<storage, read_write> status: array<u32>;

const LOCAL = 1u;
const STALE = 2u;
const IDENTITY = 4u;
const REPLICA = 8u;
const INCOMPLETE = 16u;
const CUT = 32u;
const RESOURCE = 64u;

struct View {
    d: MeshDesc,
    side: u32,
    start: vec3u,
    size: vec3u,
}

fn view(d: MeshDesc, side: u32) -> View {
    // Dense Batch::build ranges only. No padded imports in this spike.
    let v = d.vertex_base + d.edge_base + d.face_base;
    let e = v + d.vertex_capacity;
    return View(d, side, vec3u(v, e, e + d.edge_capacity), vec3u(d.vertex_count, d.edge_count, d.face_count));
}

// Exhaustive lookup deliberately avoids a second unverified index.
fn lookup(p: View, kind: u32, id: u32) -> u32 {
    for (var i = 0u; i < p.size[kind]; i++) {
        if rows[p.start[kind] + i].x == id { return i; }
    }
    return INVALID;
}

fn endpoints(p: View, e: u32) -> vec2u {
    let v = edge_vertices(&patches, p.d, e);
    return vec2u(rows[p.start.x + v.x].x, rows[p.start.x + v.y].x);
}

fn same_face(p: View, f: u32, other: View, g: u32) -> bool {
    let a = face_corners(&patches, p.d, f);
    let b = face_corners(&patches, other.d, g);
    let x = face_edges(&patches, p.d, f);
    let y = face_edges(&patches, other.d, g);
    for (var shift = 0u; shift < 3u; shift++) {
        var same = true;
        for (var i = 0u; i < 3u; i++) {
            let j = (i + shift) % 3u;
            if rows[p.start.x + a[i]].x != rows[other.start.x + b[j]].x
                || rows[p.start.y + (x[i] >> 1u)].x != rows[other.start.y + (y[j] >> 1u)].x {
                same = false;
            }
        }
        if same { return true; }
    }
    return false;
}

fn inspect_row(p: View, other: View, kind: u32, i: u32, spec: vec4u) -> u32 {
    let r = rows[p.start[kind] + i];
    var errors = 0u;
    if r.z != spec.w { errors |= STALE; }
    if r.x >= spec[kind] || r.y > 1u || lookup(p, kind, r.x) != i { errors |= IDENTITY; }
    let j = lookup(other, kind, r.x);
    let copied = j != INVALID;
    if copied {
        if any(rows[other.start[kind] + j] != r) { errors |= REPLICA; }
    } else if r.y != p.side {
        errors |= IDENTITY;
    }

    if kind == 1u {
        let v = edge_vertices(&patches, p.d, i);
        let owners = vec2u(rows[p.start.x + v.x].y, rows[p.start.x + v.y].y);
        if !copied && any(owners != vec2u(p.side)) { errors |= INCOMPLETE; }
        if copied {
            let a = endpoints(p, i);
            let b = endpoints(other, j);
            if any(a != b) && any(a != b.yx) { errors |= REPLICA; }
        }
        let real = (r.w & 1u) != 0u;
        let border = edge_is_boundary(&patches, p.d, i);
        // The edge owner and each endpoint owner require both sides
        // of an interior edge. Only the outer halo may end early.
        if real != border && (real || r.y == p.side || any(owners == vec2u(p.side))) {
            errors |= CUT;
        }
    }
    if kind == 2u {
        if copied {
            if !same_face(p, i, other, j) { errors |= REPLICA; }
        } else {
            // Every face must be present at all of its vertex and edge
            // owners. This is the completeness condition for owner fans.
            let vertices = face_corners(&patches, p.d, i);
            let edges = face_edges(&patches, p.d, i);
            for (var k = 0u; k < 3u; k++) {
                if rows[p.start.x + vertices[k]].y != p.side
                    || rows[p.start.y + (edges[k] >> 1u)].y != p.side { errors |= INCOMPLETE; }
            }
        }
    }
    return errors;
}

fn locally_valid(m: u32) -> bool {
    return checks[m].status == VALIDATION_OK && checks[m].checked == FAULT_KINDS;
}

fn inspect_pair(pair: u32, spec: vec4u, ctx: WorkgroupContext) -> u32 {
    let m = 2u * pair;
    let left = mesh_desc_checked_rows(&patches, m);
    let right = mesh_desc_checked_rows(&patches, m + 1u);
    var errors = 0u;
    var owned = 0u;
    if spec.w == INVALID {
        errors |= STALE;
    } else if !left.ok || !right.ok || !locally_valid(m) || !locally_valid(m + 1u) {
        errors |= LOCAL;
    } else {
        let views = array(view(left.desc, 0u), view(right.desc, 1u));
        for (var side = 0u; side < 2u; side++) {
            let p = views[side];
            if p.d.revision != spec.w { errors |= STALE; }
            for (var k = 0u; k < 3u; k++) {
                for (var i = ctx.index; i < p.size[k]; i += WORKGROUP_SIZE) {
                    errors |= inspect_row(p, views[1u - side], k, i, spec);
                    owned += u32(rows[p.start[k] + i].y == side);
                }
            }
        }
    }
    // With unique, in-range IDs and agreeing owners, there can be at
    // most one owner per ID. Equality of totals proves full coverage.
    let total = reduce_sum_u32(owned, ctx);
    let result = reduce_or_u32(errors, ctx);
    if scratch_max_missing(ctx) != 0u { return RESOURCE; }
    return result | select(0u, IDENTITY, total != spec.x + spec.y + spec.z);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn inspect(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let result = inspect_pair(group.x, expected[group.x], ctx);
    if ctx.index == 0u { status[group.x] = result; }
}

// Two requests per pair. Fields are seam edge ID, input revision,
// priority and optional test fault. Every eligible request bids on
// BOTH patches. Two claim words and one shortage mask per pair.
@group(0) @binding(5) var<storage, read> requests: array<vec4u>;
@group(0) @binding(6) var<storage, read_write> bids: array<atomic<u32>>;
// Bank (0 original, 1 trial, INVALID if input failed), outcome, edge,
// diagnostic bits and visible revision. One record governs both copies.
// The host clears every record before staging. All zeroes cannot
// represent a published trial or a valid fallback.
struct Decision {
    bank: u32,
    outcome: u32,
    edge: u32,
    errors: u32,
    revision: u32,
}
@group(0) @binding(7) var<storage, read_write> decisions: array<Decision>;

const PUBLISHED = 0u;
const BAD_INPUT = 1u;
const NO_BID = 2u;
const NO_ROOM = 3u;
const FAILED_CHECK = 4u;
const NO_SNAPSHOT = 5u;
const GROWTH = vec3u(1u, 3u, 2u);

fn missing_rows(d: MeshDesc) -> u32 {
    let capacity = vec3u(d.vertex_capacity, d.edge_capacity, d.face_capacity);
    let live = vec3u(d.vertex_count, d.edge_count, d.face_count);
    let missing = capacity - live < GROWTH;
    return u32(missing.x) | (u32(missing.y) << 1u) | (u32(missing.z) << 2u);
}

fn can_split(p: View, id: u32) -> bool {
    let e = lookup(p, 1u, id);
    let q = split_offer(&patches, p.d, e);
    if !q.ok || q.boundary || rows[p.start.y + e].w != 84u { return false; }
    let a = rows[p.start.x + q.ends.x].w;
    let b = rows[p.start.x + q.ends.y].w;
    // Midpoint must be representable with both coordinates integral.
    return a != b && ((a ^ b) & 0x00010001u) == 0u;
}

@compute @workgroup_size(1)
fn bid(@builtin(workgroup_id) group: vec3u) {
    let slot = group.x;
    let pair = slot / 2u;
    let m = 2u * pair;
    let r = requests[slot];
    if status[pair] != 0u || r.y != expected[pair].w
        || r.y >= INVALID - 1u || r.z >= 0x7fffffffu { return; }
    var missing = 0u;
    for (var side = 0u; side < 2u; side++) {
        let p = view(mesh_desc_checked_rows(&patches, m + side).desc, side);
        if !can_split(p, r.x) { return; }
        missing |= missing_rows(p.d) << (3u * side);
    }
    // Never report a shortage for a job that would fail even with
    // unlimited capacity. Only the affected slots may retry.
    let base = 3u * pair;
    if missing != 0u {
        atomicOr(&bids[base + 2u], missing | (64u << (slot % 2u)));
        return;
    }
    // Higher priority first, then lower request slot. Zero is empty.
    let ticket = 2u * (r.z + 1u) - slot % 2u;
    atomicMax(&bids[base], ticket);
    atomicMax(&bids[base + 1u], ticket);
}

fn winner(pair: u32) -> u32 {
    let base = 3u * pair;
    let ticket = atomicLoad(&bids[base]);
    if ticket == 0u || ticket != atomicLoad(&bids[base + 1u]) { return INVALID; }
    return 2u * pair + (ticket & 1u);
}

fn transfer(p: View, q: SplitOffer, spec: vec4u) {
    let delta = split_delta(p.d, q, 0u);
    let a = rows[p.start.x + q.ends.x];
    let b = rows[p.start.x + q.ends.y];
    let old = rows[p.start.y + q.edge];
    let midpoint = (a.w & b.w) + ((a.w ^ b.w) >> 1u);
    rows[p.start.x + delta.vertex] = vec4u(spec.x, old.y, spec.w, midpoint);

    // The old edge and each parent triangle retain their global ID
    // next to the smaller global endpoint, independent of local EV.
    let reverse = a.x > b.x;
    let half_edge = vec4u(spec.y, old.yzw);
    rows[p.start.y + q.edge] = select(old, half_edge, reverse);
    rows[p.start.y + delta.other] = select(half_edge, old, reverse);
    for (var k = 0u; k < 2u; k++) {
        let side = k ^ u32(reverse);
        let parent = rows[p.start.z + q.faces[k]];
        let child = vec4u(spec.z + side, parent.yzw);
        rows[p.start.z + q.faces[k]] = select(parent, child, reverse);
        rows[p.start.z + delta.children[k]] = select(child, parent, reverse);
        rows[p.start.y + delta.spokes[k]] = vec4u(spec.y + 1u + side, parent.y, spec.w, 0u);
    }
}

// Exactly one workgroup touches each disjoint trial patch. No workgroup
// observes its neighbor during the edit.
@compute @workgroup_size(WORKGROUP_SIZE)
fn stage(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let pair = m / 2u;
    let side = m % 2u;
    let slot = winner(pair);
    let request = requests[select(slot, 2u * pair, slot == INVALID)];
    let spec = expected[pair];
    let p = view(mesh_desc_checked_rows(&patches, m).desc, side);
    // Faults 1 and 4 simulate losing the right or left update.
    let lost = (side == 1u && request.w == 1u) || (side == 0u && request.w == 4u);
    let active_patch = slot != INVALID && !lost;
    var q: SplitOffer;
    if active_patch && ctx.index == 0u {
        q = split_offer(&patches, p.d, lookup(p, 1u, request.x));
        split_initialize(&patches, p.d, q, 0u);
        transfer(p, q, spec);
        if side == 1u && request.w == 2u { rows[p.start.y + q.edge].w ^= 2u; }
    }
    storageBarrier();
    if active_patch {
        if ctx.index == 0u {
            split_commit(&patches, p.d, q, 0u);
            if side == 1u && request.w == 3u {
                set_edge_vertices(&patches, p.d, q.edge, vec2u(q.ends.x));
            }
        }
        for (var k = 0u; k < 3u; k++) {
            for (var i = ctx.index; i < p.size[k] + GROWTH[k]; i += WORKGROUP_SIZE) {
                rows[p.start[k] + i].z = spec.w + 1u;
            }
        }
    }
    storageBarrier();
    if active_patch && ctx.index == 0u {
        set_mesh_growth(&patches, m, p.size + GROWTH, spec.w + 1u);
    }
}

// The strict local validator has run again on the complete trial.
@compute @workgroup_size(WORKGROUP_SIZE)
fn publish(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let pair = group.x;
    let slot = winner(pair);
    let after = expected[pair] + select(vec4u(), vec4u(GROWTH, 1u), slot != INVALID);
    let post = inspect_pair(pair, after, ctx);
    if ctx.index != 0u { return; }
    if expected[pair].w == INVALID {
        decisions[pair] = Decision(INVALID, NO_SNAPSHOT, INVALID, STALE, INVALID);
    } else if status[pair] != 0u {
        decisions[pair] = Decision(INVALID, BAD_INPUT, INVALID, status[pair], INVALID);
    } else if slot == INVALID {
        let missing = atomicLoad(&bids[3u * pair + 2u]);
        let code = select(NO_BID, NO_ROOM, missing != 0u);
        decisions[pair] = Decision(0u, code, INVALID, missing, expected[pair].w);
    } else if post != 0u || requests[slot].y != expected[pair].w {
        let stale = select(0u, STALE, requests[slot].y != expected[pair].w);
        decisions[pair] = Decision(0u, FAILED_CHECK, requests[slot].x, post | stale, expected[pair].w);
    } else {
        decisions[pair] = Decision(1u, PUBLISHED, requests[slot].x, 0u, after.w);
    }
}

// A separate GPU consumer resolves both topology and labels through
// the same decision. Only the trial was bound to the writing passes.
@group(0) @binding(8) var<storage, read_write> original: array<u32>;
@group(0) @binding(9) var<storage, read> original_rows: array<vec4u>;
@group(0) @binding(10) var<storage, read_write> receipts: array<vec4u>;

fn visible(pair: u32, result: Decision) -> bool {
    let valid_choice = (result.bank == 1u && result.outcome == PUBLISHED)
        || (result.bank == 0u && result.outcome >= NO_BID && result.outcome <= FAILED_CHECK);
    // INVALID means no snapshot. Keep both that value and a wrapped
    // successor from ever looking like a fresh decision at revision zero.
    let revision = expected[pair].w;
    return valid_choice && revision < INVALID - result.bank
        && result.revision == revision + result.bank;
}

fn selected_view(m: u32, bank: u32) -> View {
    if bank == 1u {
        return view(mesh_desc_checked_rows(&patches, m).desc, m % 2u);
    }
    return view(mesh_desc_checked_rows(&original, m).desc, m % 2u);
}

@compute @workgroup_size(1)
fn observe(@builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let result = decisions[m / 2u];
    let bank = result.bank;
    if !visible(m / 2u, result) {
        receipts[2u * m] = vec4u(INVALID);
        receipts[2u * m + 1u] = vec4u(INVALID);
        return;
    }
    let p = selected_view(m, bank);
    if p.d.revision != result.revision || p.size.x == 0u {
        receipts[2u * m] = vec4u(INVALID);
        receipts[2u * m + 1u] = vec4u(INVALID);
        return;
    }
    let last = p.start.x + p.size.x - 1u;
    if bank == 1u {
        receipts[2u * m + 1u] = rows[last];
    } else {
        receipts[2u * m + 1u] = original_rows[last];
    }
    receipts[2u * m] = vec4u(p.size, p.d.revision);
}

// Optional second round. Rebuild a dense input from a mixture of
// successful trials and original pairs. Before scheduling either side,
// the host checks both destinations with grow_to. Each must cover the
// corresponding source capacity, regardless of the selected bank.
@group(0) @binding(11) var<storage, read_write> next_mesh: array<u32>;
@group(0) @binding(12) var<storage, read_write> next_rows: array<vec4u>;
@group(0) @binding(13) var<storage, read_write> next_specs: array<vec4u>;
@group(0) @binding(14) var<storage, read_write> next_requests: array<vec4u>;
@group(0) @binding(15) var<storage, read> followups: array<vec4u>;

@compute @workgroup_size(1)
fn schedule(@builtin(workgroup_id) group: vec3u) {
    let pair = group.x;
    let m = 2u * pair;
    let result = decisions[pair];
    next_specs[pair] = vec4u(0u, 0u, 0u, INVALID);
    next_requests[m] = vec4u(INVALID);
    next_requests[m + 1u] = vec4u(INVALID);
    if !visible(pair, result) { return; }
    for (var side = 0u; side < 2u; side++) {
        let p = selected_view(m + side, result.bank);
        if p.size.x == 0u || p.d.revision != result.revision { return; }
    }
    next_specs[pair] = expected[pair] + select(vec4u(), vec4u(GROWTH, 1u), result.bank == 1u);
    // Retry unchanged only after an allocation refusal. Following a
    // commit, allow only explicitly supplied new requests. Never lift
    // stale requests to a newer revision or replay a discarded trial.
    for (var side = 0u; side < 2u; side++) {
        let at = m + side;
        if result.outcome == NO_ROOM && (result.errors & (64u << side)) != 0u
            && requests[at].y == result.revision {
            next_requests[at] = requests[at];
        }
        if result.outcome == PUBLISHED && followups[at].y == result.revision {
            next_requests[at] = followups[at];
        }
    }
}

fn copy_live(src: MeshWords, p: View, dst: View, ctx: WorkgroupContext) {
    for (var i = ctx.index; i < p.size.x; i += WORKGROUP_SIZE) {
        set_vertex_edge(&next_mesh, dst.d, i, vertex_edge(src, p.d, i));
    }
    for (var i = ctx.index; i < p.size.y; i += WORKGROUP_SIZE) {
        set_edge_vertices(&next_mesh, dst.d, i, edge_vertices(src, p.d, i));
        set_edge_faces(&next_mesh, dst.d, i, edge_faces(src, p.d, i));
    }
    for (var i = ctx.index; i < p.size.z; i += WORKGROUP_SIZE) {
        set_face_edges(&next_mesh, dst.d, i, face_edges(src, p.d, i));
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn repack(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let spec = next_specs[m / 2u];
    let bank = decisions[m / 2u].bank;
    let dst = view(mesh_desc_checked_rows(&next_mesh, m).desc, m % 2u);
    var p: View;
    var accepted = false;
    if spec.w != INVALID {
        p = selected_view(m, bank);
        accepted = p.d.revision == spec.w
            && all(p.size <= vec3u(dst.d.vertex_capacity, dst.d.edge_capacity, dst.d.face_capacity));
    }
    if accepted {
        if bank == 1u { copy_live(&patches, p, dst, ctx); }
        else { copy_live(&original, p, dst, ctx); }
        for (var k = 0u; k < 3u; k++) {
            for (var i = ctx.index; i < p.size[k]; i += WORKGROUP_SIZE) {
                let at = p.start[k] + i;
                let out = dst.start[k] + i;
                if bank == 1u { next_rows[out] = rows[at]; }
                else { next_rows[out] = original_rows[at]; }
            }
        }
    }
    storageBarrier();
    if accepted && ctx.index == 0u { set_mesh_growth(&next_mesh, m, p.size, spec.w); }
}
