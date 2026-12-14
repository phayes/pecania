// A topology-only consumer. The host supplies one non-overlapping
// region of identity and attribute rows per mesh and per kind.
// Region layout is vertices, edges, faces, at full capacity.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import pecania::workgroup::layout::{INVALID, mesh_desc_checked_rows, set_mesh_growth};
import pecania::workgroup::split::{split_offer, split_cost, split_delta, split_initialize, split_commit};
import pecania::workgroup::validate::{ValidationReport, VALIDATION_OK, FAULT_KINDS};
import pecania::workgroup::collapse::{collapse_offer, COLLAPSE_ALLOWED, COLLAPSE_INVALID};
import pecania::workgroup::contract::{plan_collapse, apply_collapse, publish_collapse};
import pecania::workgroup::retire::{
    RowRetirement, HandleTable, handle_table, row_handle, handle_row, ElementHandle,
    can_retire_handles, can_append_handles, retire_handles, remaining_row,
};

struct Request {
    edge_id: u32,
    generation: u32,
    revision: u32,
    keep_second: u32,
    base: u32,
}

@group(0) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> claims: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> handles: array<u32>;
@group(0) @binding(3) var<storage, read_write> attributes: array<vec4u>;
@group(0) @binding(4) var<storage, read> requests: array<Request>;
@group(0) @binding(5) var<storage, read> checks: array<ValidationReport>;
@group(0) @binding(6) var<storage, read_write> results: array<vec4u>;
@group(0) @binding(7) var<storage, read_write> inverse_requests: array<Request>;

// Preserve surviving per-row labels and corner payloads in winding
// order. An application can replace this policy. Clear just the old tail.
fn move_labels(base: u32, p: RowRetirement) {
    for (var i = 0u; i < 3u; i++) {
        if p.moved[i] != INVALID {
            attributes[base + p.retired[i]] = attributes[base + p.moved[i]];
        }
    }
    for (var i = p.after; i < p.before; i++) {
        attributes[base + i] = vec4u(INVALID);
    }
}

// Result word zero is never a success. Every attempted job overwrites
// its own slot, including on a refusal before the edit plan exists.
const DONE = 1u;
const BAD_INPUT = 2u;
const OLD_REVISION = 3u;
const BAD_ENDPOINT = 4u;
const UNKNOWN_ID = 5u;
const OLD_GENERATION = 6u;
const LINK_FAILURE = 7u;
const BAD_STORAGE = 8u;
const NO_ROOM = 9u;
const EXHAUSTED_ID = 10u;

fn refused(m: u32, status: u32, ctx: WorkgroupContext) -> bool {
    let code = broadcast_u32(status, 0u, ctx);
    if ctx.index == 0u && code != DONE { results[m] = vec4u(code, 0u, 0u, 0u); }
    return code != DONE;
}

fn request_status(m: u32, ok: bool, revision: u32, r: Request) -> u32 {
    if !ok || checks[m].status != VALIDATION_OK || checks[m].checked != FAULT_KINDS {
        return BAD_INPUT;
    }
    if revision != r.revision { return OLD_REVISION; }
    if r.keep_second > 1u { return BAD_ENDPOINT; }
    return DONE;
}

fn edge_status(t: HandleTable, r: Request, edge: u32) -> u32 {
    if !t.ok { return BAD_STORAGE; }
    if r.edge_id >= t.capacity { return UNKNOWN_ID; }
    if handles[t.base + 3u * r.edge_id + 2u] != r.generation { return OLD_GENERATION; }
    return select(DONE, UNKNOWN_ID, edge == INVALID);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn contract(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let r = requests[m];
    let d0 = mesh_desc_checked_rows(&mesh, m);
    let d = d0.desc;
    if refused(m, request_status(m, d0.ok, d.revision, r), ctx) { return; }
    let vb = r.base;
    let eb = vb + d.vertex_capacity;
    let fb = eb + d.edge_capacity;
    let vt = handle_table(&handles, 3u * vb, d.vertex_capacity);
    let et = handle_table(&handles, 3u * eb, d.edge_capacity);
    let ft = handle_table(&handles, 3u * fb, d.face_capacity);
    let edge = handle_row(&handles, et, d.edge_count, ElementHandle(r.edge_id, r.generation));
    if refused(m, edge_status(et, r, edge), ctx) { return; }
    let offer = collapse_offer(&mesh, d, edge, r.keep_second == 1u);
    let plan = plan_collapse(d, offer, arrayLength(&claims));
    let ready = plan.ok && fb + d.face_capacity <= arrayLength(&attributes)
        && can_retire_handles(&handles, vt, plan.vertices)
        && can_retire_handles(&handles, et, plan.edges)
        && can_retire_handles(&handles, ft, plan.faces);
    // With fresh strict validation both offer queries should be valid.
    // Reserve BAD_INPUT for an unexpected failure of that invariant.
    let denied = select(LINK_FAILURE, BAD_INPUT, offer.status == COLLAPSE_INVALID);
    let failure = select(denied, BAD_STORAGE, offer.status == COLLAPSE_ALLOWED);
    if refused(m, select(failure, DONE, ready), ctx) { return; }
    apply_collapse(&mesh, &claims, d, plan, ctx);
    if ctx.index == 0u {
        move_labels(vb, plan.vertices);
        move_labels(eb, plan.edges);
        move_labels(fb, plan.faces);
        _ = retire_handles(&handles, vt, plan.vertices);
        _ = retire_handles(&handles, et, plan.edges);
        _ = retire_handles(&handles, ft, plan.faces);
        let kept = remaining_row(plan.vertices, plan.kept);
        let key = row_handle(&handles, vt, plan.vertices.after, kept);
        results[m] = vec4u(DONE, d.revision + 1u, kept, key.id);
    }
    publish_collapse(&mesh, m, plan, d.revision + 1u, ctx);
}

// Companion pass for the handle-reuse test. Split one edge and write
// a contraction request for the newly appended half n->b. Keeping b
// restores the earlier topology and IDs. Use separate input and output
// request buffers. A refused split must invalidate the inverse request.
@compute @workgroup_size(WORKGROUP_SIZE)
fn subdivide(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let r = requests[m];
    if ctx.index == 0u {
        inverse_requests[m] = Request(INVALID, INVALID, INVALID, INVALID, r.base);
    }
    let d0 = mesh_desc_checked_rows(&mesh, m);
    let d = d0.desc;
    if refused(m, request_status(m, d0.ok, d.revision, r), ctx) { return; }
    let vb = r.base;
    let eb = vb + d.vertex_capacity;
    let fb = eb + d.edge_capacity;
    let vt = handle_table(&handles, 3u * vb, d.vertex_capacity);
    let et = handle_table(&handles, 3u * eb, d.edge_capacity);
    let ft = handle_table(&handles, 3u * fb, d.face_capacity);
    let e = handle_row(&handles, et, d.edge_count, ElementHandle(r.edge_id, r.generation));
    if refused(m, edge_status(et, r, e), ctx) { return; }
    let room = vt.ok && ft.ok && fb + d.face_capacity <= arrayLength(&attributes);
    if refused(m, select(BAD_STORAGE, DONE, room), ctx) { return; }
    let q = split_offer(&mesh, d, e);
    let cost = split_cost(q.boundary);
    let end = vec3u(d.vertex_count + cost.vertices, d.edge_count + cost.edges, d.face_count + cost.faces);
    let ready = q.ok && can_append_handles(&handles, vt, d.vertex_count, end.x)
        && can_append_handles(&handles, et, d.edge_count, end.y)
        && can_append_handles(&handles, ft, d.face_count, end.z);
    let fits = all(end <= vec3u(d.vertex_capacity, d.edge_capacity, d.face_capacity));
    let failure = select(BAD_INPUT, select(NO_ROOM, EXHAUSTED_ID, fits), q.ok);
    if refused(m, select(failure, DONE, ready), ctx) { return; }
    storageBarrier();
    if ctx.index == 0u {
        let delta = split_delta(d, q, 0u);
        split_initialize(&mesh, d, q, 0u);
        // Piecewise constant labels. Sample endpoint b independently
        // on the two incident faces. Rotate their existing corner tags
        // into the same order as split_commit's oriented triangles.
        attributes[vb + delta.vertex] = attributes[vb + q.ends.y];
        attributes[eb + delta.other] = attributes[eb + q.edge];
        for (var k = 0u; k < 2u; k++) {
            if q.faces[k] == INVALID { continue; }
            attributes[eb + delta.spokes[k]] = vec4u();
            let i = q.slots[k];
            let old = attributes[fb + q.faces[k]];
            let tags = old.yzw;
            let t = vec3u(tags[i], tags[(i+1u)%3u], tags[(i+2u)%3u]);
            attributes[fb + q.faces[k]] = vec4u(old.x, t);
            let b = t[1u-k];
            attributes[fb + delta.children[k]] = vec4u(old.x, b, b, t.z);
        }
    }
    storageBarrier();
    if ctx.index == 0u { split_commit(&mesh, d, q, 0u); }
    storageBarrier();
    if ctx.index == 0u {
        let key = row_handle(&handles, et, end.y, d.edge_count);
        inverse_requests[m] = Request(key.id, key.generation, d.revision + 1u, 1u, r.base);
        results[m] = vec4u(DONE, d.revision + 1u, key.id, key.generation);
        set_mesh_growth(&mesh, m, end, d.revision + 1u);
    }
}
