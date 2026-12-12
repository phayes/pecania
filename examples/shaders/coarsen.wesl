// Several simultaneous contractions on one mesh. The host reserves
// disjoint ranges for each job and one proposal per original edge.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import mopmesh::workgroup::layout::{INVALID, MeshDesc, mesh_header, mesh_desc_checked_rows};
import mopmesh::workgroup::validate::{ValidationReport, VALIDATION_OK, FAULT_KINDS};
import mopmesh::workgroup::collapse::{collapse_offer, collapse_claim, collapse_won};
import mopmesh::workgroup::contract::{
    begin_collapses, mark_collapse, finish_collapses, apply_collapses, publish_collapses, batch_vertex,
};
import mopmesh::workgroup::order::{edit_keys, set_edit_key, sort_edits, edit_slot};
import mopmesh::workgroup::compact::{RowMoves, move_source};
import mopmesh::workgroup::retire::{handle_table, row_handle, can_move_handles, move_handles};

@group(0) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> claims: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> handles: array<u32>;
@group(0) @binding(3) var<storage, read_write> attributes: array<vec4u>;
// Job header (label base, revision, proposal base, sort base) per mesh,
// followed by proposals (priority, tie key, keep second, enabled).
@group(0) @binding(4) var<storage, read> jobs: array<vec4u>;
@group(0) @binding(5) var<storage, read> checks: array<ValidationReport>;
@group(0) @binding(6) var<storage, read_write> results: array<vec4u>;
@group(0) @binding(7) var<storage, read_write> scratch: array<u32>;

const OK = 1u;
const BAD_INPUT = 2u;
const STALE = 3u;
const NO_STORAGE = 4u;
const BAD_HANDLES = 5u;

// The host assigns disjoint ranges. Prove that each complete range fits
// before forming a subscript, multiplying a base by three, or clearing
// any temporary maps. The proposal array follows the mesh headers.
public fn job_fits(d: MeshDesc, job: vec4u, rows: u32, headers: u32, length: u32) -> bool {
    return job.x <= rows && d.vertex_capacity <= rows - job.x
        && d.edge_capacity <= rows - job.x - d.vertex_capacity
        && d.face_capacity <= rows - job.x - d.vertex_capacity - d.edge_capacity
        && headers <= job.z && job.z <= length && d.edge_count <= length - job.z;
}

fn fail(m: u32, condition: bool, status: u32, ctx: WorkgroupContext) -> bool {
    let refused = broadcast_u32(u32(condition), 0u, ctx) == 1u;
    if refused && ctx.index == 0u { results[m] = vec4u(status, 0u, 0u, 0u); }
    return refused;
}

// Move labels for surviving vertex, edge and face rows. The remaining
// triangles keep their corner order. Read all movers before clearing.
fn move_labels(base: u32, p: RowMoves, ctx: WorkgroupContext) {
    for (var i = ctx.index; i < p.after; i += WORKGROUP_SIZE) {
        let source = move_source(&scratch, p, i);
        if i != source { attributes[base + i] = attributes[base + source]; }
    }
    storageBarrier();
    for (var i = p.after + ctx.index; i < p.before; i += WORKGROUP_SIZE) {
        attributes[base + i] = vec4u(INVALID);
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn coarsen(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if m >= arrayLength(&results) { return; }
    if fail(m, m >= arrayLength(&jobs) || m >= arrayLength(&checks), NO_STORAGE, ctx) { return; }
    let job = jobs[m];
    let checked = mesh_desc_checked_rows(&mesh, m);
    let d = checked.desc;
    let valid = checked.ok && checks[m].status == VALIDATION_OK && checks[m].checked == FAULT_KINDS;
    if fail(m, !valid, BAD_INPUT, ctx) { return; }
    if fail(m, job.y != d.revision, STALE, ctx) { return; }
    let n = mesh_header(&mesh).mesh_count;
    let rows = min(arrayLength(&attributes), arrayLength(&handles) / 3u);
    let size = arrayLength(&results);
    let lineage_fits = n <= size && d.vertex_base <= size - n
        && d.vertex_capacity <= size - n - d.vertex_base;
    let fits = lineage_fits && job_fits(d, job, rows, n, arrayLength(&jobs));
    if fail(m, !fits, NO_STORAGE, ctx) { return; }
    let vb = job.x;
    let eb = vb + d.vertex_capacity;
    let fb = eb + d.edge_capacity;
    let vt = handle_table(&handles, 3u * vb, d.vertex_capacity);
    let et = handle_table(&handles, 3u * eb, d.edge_capacity);
    let ft = handle_table(&handles, 3u * fb, d.face_capacity);
    let keys = edit_keys(&scratch, job.w, d.edge_count, true);
    let marks = begin_collapses(&scratch, 3u * vb, d, arrayLength(&claims), ctx);
    if fail(m, !marks.ok || !keys.ok, NO_STORAGE, ctx) { return; }

    for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
        atomicStore(&claims[d.claim_base + v], INVALID);
    }
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        set_edit_key(&scratch, keys, e, jobs[job.z + e].xy);
    }
    let order = sort_edits(&scratch, keys, ctx);
    storageBarrier();
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        let request = jobs[job.z + e];
        if request.w != 1u || request.z > 1u { continue; }
        let q = collapse_offer(&mesh, d, e, request.z == 1u);
        collapse_claim(&mesh, &claims, d, q, edit_slot(&scratch, order, e));
    }
    storageBarrier();
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        let request = jobs[job.z + e];
        if request.w != 1u || request.z > 1u { continue; }
        let q = collapse_offer(&mesh, d, e, request.z == 1u);
        if collapse_won(&mesh, &claims, d, q, edit_slot(&scratch, order, e)) {
            mark_collapse(&scratch, marks, q);
        }
    }
    let p = finish_collapses(&scratch, marks, ctx);
    if fail(m, !p.ok, NO_STORAGE, ctx) { return; }
    let vertices = can_move_handles(&handles, vt, p.vertices, ctx);
    let edges = can_move_handles(&handles, et, p.edges, ctx);
    let faces = can_move_handles(&handles, ft, p.faces, ctx);
    if fail(m, !vertices || !edges || !faces, BAD_HANDLES, ctx) { return; }

    let edits = p.vertices.before - p.vertices.after;
    let revision = d.revision + u32(edits != 0u);
    // One record per old vertex slot, only valid for an OK result. Freeze
    // both handles before either row moves or a generation advances.
    for (var v = ctx.index; v < d.vertex_capacity; v += WORKGROUP_SIZE) {
        var pair = vec4u(INVALID);
        if v < d.vertex_count {
            let dest = batch_vertex(&scratch, p, v);
            let source = move_source(&scratch, p.vertices, dest);
            if source != v {
                let removed = row_handle(&handles, vt, d.vertex_count, v);
                let kept = row_handle(&handles, vt, d.vertex_count, source);
                pair = vec4u(removed.id, removed.generation, kept.id, kept.generation);
            }
        }
        results[n + d.vertex_base + v] = pair;
    }
    apply_collapses(&mesh, &claims, d, &scratch, p, ctx);
    move_labels(vb, p.vertices, ctx);
    move_labels(eb, p.edges, ctx);
    move_labels(fb, p.faces, ctx);
    move_handles(&handles, vt, &scratch, p.vertices, ctx);
    move_handles(&handles, et, &scratch, p.edges, ctx);
    move_handles(&handles, ft, &scratch, p.faces, ctx);
    publish_collapses(&mesh, m, p, revision, ctx);
    if ctx.index == 0u {
        results[m] = vec4u(OK, revision, edits, p.faces.before - p.faces.after);
    }
}
