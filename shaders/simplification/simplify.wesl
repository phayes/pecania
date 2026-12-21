//! Fixed-endpoint simplification of a strictly validated triangle surface.
//! One workgroup per mesh. Each collective is a separate ordered dispatch.
//! The caller owns all storage and must check that mesh ranges, workspace
//! ranges and attribute ranges are disjoint across meshes. Never interleave
//! other writes with a run. See [surface simplification](../../docs/surface_simplification.md).
import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::{reduce_min_u32, reduce_sum_u32};
import nibe_gpu::collectives::broadcast::broadcast_u32;
import nibe_gpu::collectives::allocate::allocate_ranges_ordered;
import package::edit::order::{edit_keys, set_edit_key, sort_edits, edit_item, edit_slot};
import package::edit::compact::move_source;
import package::mesh::layout::{
    INVALID, MeshDesc, mesh_desc_checked_rows, vertex_rows_fit, face_rows_fit, MeshWords, ClaimWords, EditWords,
    attribute_rows_fit,
};
import package::mesh::query::{
    vertex_fan_begin, vertex_fan_next, vertex_is_boundary, face_corners,
    VERTEX_FAN_WALKING, VERTEX_FAN_DONE,
};
import package::edit::split::split_offer;
import package::edit::policy::collapse_wedge;
import package::edit::collapse::{
    CollapseOffer, collapse_offer, collapse_claim, collapse_won, COLLAPSE_INVALID, COLLAPSE_ALLOWED,
};
@if(!mesh_read_only)
import package::edit::contract::{
    plan_collapse, apply_collapse, publish_collapse, begin_collapses, mark_collapse,
    finish_collapses, apply_collapses, publish_collapses,
};
import package::edit::retire::source_row;
import package::mesh::positions::{VertexReport, positions_ready};
import package::simplification::endpoint::{
    Cluster, endpoint, add_incident_face, valid_cluster, preserves_orientation,
    merge_endpoints, endpoint_cost, MAX_SAMPLES, MAX_WEIGHT,
};
import package::topology::validate::{ValidationReport, VALIDATION_OK, VALIDATION_SCRATCH, FAULT_KINDS};

/// Store one per face slot. UVs are in triangle corner order. The
/// application chooses the original face tag. Each survivor keeps its tag.
public struct Face {
    uv: array<vec2f,3>,
    material: u32,
    original: u32,
}

/// One row per vertex slot. original is the source mesh-local vertex ID.
public struct Vertex {
    q: Cluster,
    original: u32,
    flags: u32,
    uv: vec2f,
}

/// Construct a fresh request per run. status, revision, steps, faces,
/// offered and won are updated in place. Steps count accepted edits.
public struct Job {
    goal: u32,
    limit: u32,
    weight: f32,
    revision: u32,
    status: u32,
    steps: u32,
    faces: u32,
    cap: u32,
    base: u32,
    offered: u32,
    won: u32,
    words: u32,
}

alias Points = ptr<storage, array<vec4f>, read>;
alias Pins = ptr<storage, array<u32>, read>;
alias Faces = ptr<storage, array<Face>, read_write>;
alias Vertices = ptr<storage, array<Vertex>, read_write>;
alias Jobs = ptr<storage, array<Job>, read_write>;
alias History = ptr<storage, array<vec4u>, read_write>;

public const ACTIVE = 1u;
public const REACHED = 2u;
public const CONSTRAINED = 3u;
public const BUDGET = 4u;
public const BAD_INPUT = 5u;
public const RESOURCE = 6u;
public const STALE = 7u;
public const EXHAUSTED = 8u;
public const PINNED = 1u;
public const SEAM = 2u;

/// The face target is an upper bound. The edit limit also bounds the
/// number of dispatches needed after initialization, including a final
/// unsuccessful search. Give a fresh request the current topology revision.
/// An active job at revision INVALID stops with STALE before any new edit.
public fn simplification(goal: u32, limit: u32, weight: f32, revision: u32) -> Job {
    var job: Job;
    job.goal = goal;
    job.limit = limit;
    job.weight = weight;
    job.revision = revision;
    job.cap = INVALID;
    return job;
}

/// Temporary words needed for concurrent rounds on an eligible initial
/// mesh. Use disjoint ranges per mesh. INVALID means unsupported counts.
public fn simplification_words(d: MeshDesc) -> u32 {
    if d.vertex_count > MAX_SAMPLES || d.face_count > MAX_SAMPLES / 3u
        || d.edge_count > MAX_SAMPLES { return INVALID; }
    return 3u*d.vertex_count + 8u*d.edge_count + 2u*d.face_count;
}

/// Configure concurrent rounds. A positive cap limits edits per round.
/// INVALID admits all compatible winners within the job's two budgets.
public fn concurrent(job: Job, base: u32, words: u32, cap: u32) -> Job {
    var out = job;
    out.base = base;
    out.words = words;
    out.cap = cap;
    return out;
}

fn usable(status: u32) -> bool {
    return status == REACHED || status == CONSTRAINED || status == BUDGET;
}

public fn simplified(job: Job) -> bool {
    return usable(job.status);
}

/// Terminal slot published by the Rust pass. Use jobs directly for
/// custom schedules that manage their own position publication.
public struct SimplificationReport {
    stop: u32,
    faces: u32,
    edits: u32,
    positions: VertexReport,
}

/// Check the live output descriptor and position stamp for this mesh.
public fn simplification_matches(d: MeshDesc, p: VertexReport, r: SimplificationReport) -> bool {
    return usable(r.stop) && r.faces == d.face_count
        && d.vertex_count <= MAX_SAMPLES && r.edits <= MAX_SAMPLES - d.vertex_count
        && r.faces <= MAX_SAMPLES / 3u && r.edits <= (MAX_SAMPLES / 3u - r.faces) / 2u
        && positions_ready(d, p) && positions_ready(d, r.positions)
        && r.positions.id == p.id && r.positions.generation == p.generation;
}

// Preserve even a one-ended discontinuity. Compare the corresponding
// corners in opposite edge directions. Signed zeros are equivalent.
fn uv_key(uv: vec2f) -> vec2u {
    let words = bitcast<vec2u>(uv);
    return select(words, vec2u(), (words & vec2u(0x7fffffffu)) == vec2u());
}

fn initial_vertex(mesh: MeshWords, points: Points, pins: Pins, faces: Faces, d: MeshDesc, v: u32) -> Vertex {
    let p = (*points)[d.vertex_base + v];
    var q = endpoint(p.xyz, p.w);
    var flags = select(0u, PINNED, (*pins)[d.vertex_base + v] != 0u);
    var uv = vec2f();
    var fan = vertex_fan_begin(mesh, d, v, d.edge_count);
    loop {
        fan = vertex_fan_next(mesh, d, fan);
        if fan.state != VERTEX_FAN_WALKING { break; }
        if fan.face == INVALID { continue; }
        let edge = split_offer(mesh, d, fan.edge);
        if !edge.ok { return Vertex(); }
        let side = u32(edge.ends.y == v);
        let i = edge.slots[side];
        let f = (*faces)[d.face_base + fan.face];
        uv = f.uv[i];
        if any((bitcast<vec2u>(uv) & vec2u(0x7f800000u)) == vec2u(0x7f800000u)) {
            return Vertex();
        }
        if !edge.boundary {
            let other = (*faces)[d.face_base + edge.faces[1u - side]];
            let j = edge.slots[1u - side];
            if f.material != other.material || any(uv_key(uv) != uv_key(other.uv[(j+1u)%3u]))
                || any(uv_key(f.uv[(i+1u)%3u]) != uv_key(other.uv[j])) {
                flags |= SEAM;
            }
        }
        let b = (*points)[d.vertex_base + fan.far].xyz;
        let c = (*points)[d.vertex_base + edge.opposite[side]].xyz;
        q = add_incident_face(q, b, c);
    }
    if fan.state != VERTEX_FAN_DONE { return Vertex(); }
    return Vertex(q, v, flags, uv);
}

fn progress(job: Job) -> u32 {
    if job.faces <= job.goal { return REACHED; }
    return select(ACTIVE, BUDGET, job.steps >= job.limit);
}

/// Consume a fresh request from jobs[m] and the current strict validation
/// result for the same mesh. Supply positions with a scalar in w, one u32
/// pin per vertex, and one material and three UVs per face. Nonzero pins
/// prevent removal. Faces and vertices must be the same buffers in all
/// rounds. history_rows is the bound length in vec4u, one per vertex slot.
public fn start_simplification(
    mesh: MeshWords, points: Points, pins: Pins, faces: Faces,
    vertices: Vertices, jobs: Jobs, validation: ValidationReport, history_rows: u32,
    m: u32, ctx: WorkgroupContext,
) {
    if m >= arrayLength(jobs) { return; }
    let checked = mesh_desc_checked_rows(mesh, m);
    let d = checked.desc;
    var job = (*jobs)[m];
    // Every lane has read the old request. A replay must not destroy
    // the completed history length or other progress counters.
    storageBarrier();
    if halt(jobs, m, job.status != 0u, STALE, ctx) { return; }
    job.steps = 0u;
    job.offered = 0u;
    job.won = 0u;
    job.faces = d.face_count;
    job.status = progress(job);
    let bits = bitcast<u32>(job.weight);
    if validation.status == VALIDATION_SCRATCH {
        job.status = RESOURCE;
    } else if !checked.ok || validation.status != VALIDATION_OK || validation.checked != FAULT_KINDS
        || (bits > bitcast<u32>(MAX_WEIGHT) && bits != 0x80000000u) {
        job.status = BAD_INPUT;
    } else if d.revision != job.revision || (d.revision == INVALID && job.status == ACTIVE) {
        job.status = STALE;
    } else if d.vertex_count > MAX_SAMPLES || d.face_count > MAX_SAMPLES / 3u
        || !vertex_rows_fit(d, arrayLength(points)) || !vertex_rows_fit(d, arrayLength(vertices))
        || !vertex_rows_fit(d, history_rows) || !face_rows_fit(d, arrayLength(faces))
        || !vertex_rows_fit(d, arrayLength(pins)) {
        job.status = RESOURCE;
    }
    var bad = 0u;
    if job.status < BAD_INPUT {
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            let row = initial_vertex(mesh, points, pins, faces, d, v);
            if !valid_cluster(row.q) { bad++; }
            (*vertices)[d.vertex_base + v] = row;
        }
    }
    let failures = reduce_sum_u32(bad, ctx);
    let missing = scratch_max_missing(ctx);
    storageBarrier();
    if ctx.index == 0u {
        if failures != 0u { job.status = BAD_INPUT; }
        if missing != 0u { job.status = RESOURCE; }
        (*jobs)[m] = job;
    }
}

// The high 16 bits of the second key identify the original removed
// sample. Distinct live IDs make the all-ones sentinel unreachable.
const_assert MAX_SAMPLES <= 65536u;

/// Per lane on an initialized live snapshot. Check a topologically allowed
/// direction against pins, seams and all surviving triangles of the fan.
public fn simplification_allowed(mesh: MeshWords, vertices: Vertices, d: MeshDesc, q: CollapseOffer) -> bool {
    if q.status != COLLAPSE_ALLOWED || q.removed >= d.vertex_count || q.kept >= d.vertex_count
        || !vertex_rows_fit(d, arrayLength(vertices)) { return false; }
    let a = (*vertices)[d.vertex_base + q.removed];
    let b = (*vertices)[d.vertex_base + q.kept];
    if a.flags != 0u || (b.flags & SEAM) != 0u || vertex_is_boundary(mesh,d,q.removed) {
        return false;
    }
    var fan = vertex_fan_begin(mesh, d, q.removed, d.edge_count);
    loop {
        fan = vertex_fan_next(mesh, d, fan);
        if fan.state != VERTEX_FAN_WALKING { break; }
        let w = collapse_wedge(mesh, d, q, fan);
        if !w.ok { return false; }
        if w.erased { continue; }
        let x = (*vertices)[d.vertex_base + w.before[(w.corner + 1u) % 3u]].q.sample;
        let y = (*vertices)[d.vertex_base + w.before[(w.corner + 2u) % 3u]].q.sample;
        if !preserves_orientation(a.q.sample.xyz, b.q.sample.xyz, x.xyz, y.xyz) { return false; }
    }
    return fan.state == VERTEX_FAN_DONE;
}

// x is the nonnegative f32 bit key, y the stable ID pair and z the
// dense edge and direction. No bid has z == INVALID. A failed query
// sets w. The cheaper admissible direction is the only bid per edge.
fn better(a: vec3u, b: vec3u) -> bool {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}

fn bid(mesh: MeshWords, vertices: Vertices, d: MeshDesc, weight: f32, e: u32) -> vec4u {
    var q = collapse_offer(mesh, d, e, false);
    var best = vec3u(INVALID);
    if q.status != COLLAPSE_ALLOWED { return vec4u(best, u32(q.status == COLLAPSE_INVALID)); }
    for (var side = 0u; side < 2u; side++) {
        q.kept = q.site.ends[side];
        q.removed = q.site.ends[1u-side];
        if !simplification_allowed(mesh, vertices, d, q) { continue; }
        let a = (*vertices)[d.vertex_base + q.removed];
        let b = (*vertices)[d.vertex_base + q.kept];
        let score = endpoint_cost(b.q, a.q, weight);
        let price = bitcast<u32>(score.value) & 0x7fffffffu;
        if !score.valid || price >= 0x7f800000u { return vec4u(best, 1u); }
        let ids = (a.original << 16u) | b.original;
        let candidate = vec3u(price, ids, e * 2u + side);
        if better(candidate, best) { best = candidate; }
    }
    return vec4u(best, 0u);
}

// Score every legal direction. Use three scalar minima to preserve
// full precision as well as both tie IDs across arbitrary lane counts.
fn winner(mesh: MeshWords, vertices: Vertices, d: MeshDesc, weight: f32, ctx: WorkgroupContext) -> vec3u {
    var best = vec3u(INVALID);
    var failed = 0u;
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        let b = bid(mesh, vertices, d, weight, e);
        failed |= b.w;
        if better(b.xyz, best) { best = b.xyz; }
    }
    let cost = reduce_min_u32(best.x, ctx);
    let ids = reduce_min_u32(select(INVALID, best.y, best.x == cost), ctx);
    let code = reduce_min_u32(select(INVALID, best.z, best.y == ids && best.x == cost), ctx);
    let bad = reduce_sum_u32(failed, ctx);
    let missing = scratch_max_missing(ctx);
    // With no winning edge, y holds a failure code or INVALID for a stall.
    if missing != 0u { return vec3u(INVALID, RESOURCE, INVALID); }
    if bad != 0u { return vec3u(INVALID, BAD_INPUT, INVALID); }
    return vec3u(cost, ids, code);
}

/// Select the cheapest admissible directed collapse and commit at most one.
/// Call after start_simplification, with no intervening writes.
/// history[vertex_base + i] records original removed ID, retained ID,
/// cost bits and published revision. Inactive jobs do nothing.
@if(!mesh_read_only)
public fn simplify_one(
    mesh: MeshWords, claims: ClaimWords, faces: Faces, vertices: Vertices,
    jobs: Jobs, history: History, m: u32, ctx: WorkgroupContext,
) {
    if m >= arrayLength(jobs) { return; }
    var job = (*jobs)[m];
    if broadcast_u32(job.status, 0u, ctx) != ACTIVE { return; }
    let checked = mesh_desc_checked_rows(mesh, m);
    let d = checked.desc;
    let stale = !checked.ok || d.revision != job.revision || d.revision == INVALID;
    storageBarrier();
    if broadcast_u32(u32(stale), 0u, ctx) != 0u {
        if ctx.index == 0u { (*jobs)[m].status = STALE; }
        return;
    }
    if halt(jobs, m, !rows_fit(d, vertices, faces, history, claims), RESOURCE, ctx) { return; }
    let best = winner(mesh, vertices, d, job.weight, ctx);
    if broadcast_u32(best.z, 0u, ctx) == INVALID {
        if ctx.index == 0u { (*jobs)[m].status = select(best.y, CONSTRAINED, best.y == INVALID); }
        return;
    }
    let q = collapse_offer(mesh, d, best.z >> 1u, (best.z & 1u) != 0u);
    let p = plan_collapse(d, q, arrayLength(claims));
    if broadcast_u32(u32(p.ok), 0u, ctx) == 0u {
        if ctx.index == 0u { (*jobs)[m].status = RESOURCE; }
        return;
    }

    // Gather original corners before topology changes. Tail sources
    // are read only, and a surviving row has exactly one destination.
    let vb = d.vertex_base;
    let survivor = (*vertices)[vb + p.kept];
    for (var f = ctx.index; f < p.faces.after; f += WORKGROUP_SIZE) {
        let source = source_row(p.faces, f);
        let tri = face_corners(mesh, d, source);
        var row = (*faces)[d.face_base + source];
        for (var k = 0u; k < 3u; k++) {
            if tri[k] == p.removed { row.uv[k] = survivor.uv; }
        }
        (*faces)[d.face_base + f] = row;
    }
    apply_collapse(mesh, claims, d, p, ctx);
    if ctx.index == 0u {
        let old = (*vertices)[vb + p.removed];
        (*history)[vb + job.steps] = vec4u(old.original, survivor.original, best.x, d.revision + 1u);
        (*vertices)[vb + p.kept].q = merge_endpoints(survivor.q, old.q);
        let moved = p.vertices.moved.x;
        if moved != INVALID { (*vertices)[vb + p.removed] = (*vertices)[vb + moved]; }
    }
    publish_collapse(mesh, m, p, d.revision + 1u, ctx);
    if ctx.index == 0u {
        job.steps++;
        job.revision++;
        job.faces = p.faces.after;
        job.status = progress(job);
        (*jobs)[m] = job;
    }
}

fn rows_fit(d: MeshDesc, vertices: Vertices, faces: Faces, history: History, claims: ClaimWords) -> bool {
    return vertex_rows_fit(d, arrayLength(vertices)) && face_rows_fit(d, arrayLength(faces))
        && vertex_rows_fit(d, arrayLength(history))
        && attribute_rows_fit(d.claim_base, d.vertex_count, arrayLength(claims));
}

fn halt(jobs: Jobs, m: u32, condition: bool, status: u32, ctx: WorkgroupContext) -> bool {
    let stop = broadcast_u32(u32(condition), 0u, ctx) != 0u;
    if stop && ctx.index == 0u { (*jobs)[m].status = status; }
    return stop;
}

/// Select concurrent edits using the range and cap given to concurrent().
/// In each 3V + 8E + 2F range, the first 4E words hold sort keys and
/// permutations, the next E directions then ranks, and the remaining
/// 3V + 3E + 2F the existing batch compaction maps.
/// Call after start_simplification, with no intervening writes.
/// history[vertex_base + i] records original removed ID, retained ID,
/// cost bits and published revision. Inactive jobs do nothing.
@if(!mesh_read_only)
public fn simplify_batch(
    mesh: MeshWords, claims: ClaimWords, faces: Faces, vertices: Vertices,
    jobs: Jobs, history: History, scratch: EditWords, m: u32, ctx: WorkgroupContext,
) {
    if m >= arrayLength(jobs) { return; }
    var job = (*jobs)[m];
    if broadcast_u32(job.status, 0u, ctx) != ACTIVE { return; }
    let checked = mesh_desc_checked_rows(mesh, m);
    let d = checked.desc;
    storageBarrier();
    if halt(jobs, m, !checked.ok || d.revision != job.revision || d.revision == INVALID, STALE, ctx) {
        return;
    }
    if halt(jobs, m, !rows_fit(d, vertices, faces, history, claims), RESOURCE, ctx) { return; }
    if halt(jobs, m, job.cap == 0u, BAD_INPUT, ctx) { return; }
    let ne = broadcast_u32(d.edge_count, 0u, ctx);
    let length = arrayLength(scratch);
    // Initialization bounds vertices by 2^16 and 3*faces by 2^16.
    // An edge of a strictly validated surface has at least one face.
    let required = simplification_words(d);
    let fits = job.base <= length && job.words <= length - job.base && required <= job.words;
    if halt(jobs, m, !fits, RESOURCE, ctx) { return; }
    let keys = edit_keys(scratch, job.base, ne, true);
    let codes = job.base + 4u * ne;
    let marks = begin_collapses(scratch, codes + ne, d, arrayLength(claims), ctx);
    if halt(jobs, m, !keys.ok || !marks.ok, RESOURCE, ctx) { return; }

    var offered = 0u;
    var bad = 0u;
    for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
        atomicStore(&(*claims)[d.claim_base + v], INVALID);
    }
    for (var e = ctx.index; e < ne; e += WORKGROUP_SIZE) {
        let b = bid(mesh, vertices, d, job.weight, e);
        bad |= b.w;
        offered += u32(b.z != INVALID);
        (*scratch)[codes + e] = b.z;
        // sort_edits orders larger keys first. Disabled edges sort last.
        set_edit_key(scratch, keys, e, ~b.xy);
    }
    let count = reduce_sum_u32(offered, ctx);
    let faults = reduce_sum_u32(bad, ctx);
    let missing = scratch_max_missing(ctx);
    if halt(jobs, m, missing != 0u, RESOURCE, ctx) { return; }
    if halt(jobs, m, faults != 0u, BAD_INPUT, ctx) { return; }
    if halt(jobs, m, count == 0u, CONSTRAINED, ctx) { return; }

    let order = sort_edits(scratch, keys, ctx);
    storageBarrier();
    for (var e = ctx.index; e < ne; e += WORKGROUP_SIZE) {
        let code = (*scratch)[codes + e];
        if code == INVALID { continue; }
        let q = collapse_offer(mesh, d, e, (code & 1u) != 0u);
        collapse_claim(mesh, claims, d, q, edit_slot(scratch, order, e));
    }
    storageBarrier();

    // Every permitted edit removes exactly two faces. Admit the prefix
    // of winners in cost order. A loser can never consume budget.
    let cap = min(min(job.cap, job.limit-job.steps), (job.faces-job.goal+1u)/2u);
    var won = 0u;
    for (var base = 0u; base < ne; base += WORKGROUP_SIZE) {
        let slot = base + ctx.index;
        var e = INVALID;
        var code = INVALID;
        var take = false;
        if slot < ne {
            e = edit_item(scratch, order, slot);
            code = (*scratch)[codes + e];
            if code != INVALID {
                let q = collapse_offer(mesh, d, e, (code & 1u) != 0u);
                take = collapse_won(mesh, claims, d, q, slot);
            }
        }
        let prefix = allocate_ranges_ordered(u32(take), ctx);
        let rank = won + prefix.offset;
        if slot < ne {
            (*scratch)[codes + e] = select(INVALID, 2u*rank + (code & 1u), take && rank < cap);
        }
        won += prefix.total;
    }
    storageBarrier();
    let accepted = min(won, cap);
    let short = scratch_max_missing(ctx);
    if halt(jobs, m, short != 0u || accepted == 0u, RESOURCE, ctx) { return; }
    for (var e = ctx.index; e < ne; e += WORKGROUP_SIZE) {
        let tag = (*scratch)[codes + e];
        if tag == INVALID { continue; }
        let q = collapse_offer(mesh, d, e, (tag & 1u) != 0u);
        mark_collapse(scratch, marks, q);
    }
    let plan = finish_collapses(scratch, marks, ctx);
    let valid = plan.ok && plan.vertices.after + accepted == d.vertex_count
        && plan.edges.after + 3u*accepted == ne && plan.faces.after + 2u*accepted == job.faces;
    if halt(jobs, m, !valid, RESOURCE, ctx) { return; }

    // First finish every old vertex/face read for corner replacements.
    let vb = d.vertex_base;
    for (var f = ctx.index; f < plan.faces.after; f += WORKGROUP_SIZE) {
        let source = move_source(scratch, plan.faces, f);
        let tri = face_corners(mesh, d, source);
        var row = (*faces)[d.face_base + source];
        for (var k = 0u; k < 3u; k++) {
            let to = (*scratch)[plan.vmap + tri[k]];
            if to != tri[k] { row.uv[k] = (*vertices)[vb + to].uv; }
        }
        (*faces)[d.face_base + f] = row;
    }
    storageBarrier();

    // Winners own distinct endpoint pairs. Finish all merges before
    // moving any tail vertex, including a retained one, into a hole.
    for (var e = ctx.index; e < ne; e += WORKGROUP_SIZE) {
        let tag = (*scratch)[codes + e];
        if tag == INVALID { continue; }
        let q = collapse_offer(mesh, d, e, (tag & 1u) != 0u);
        let a = (*vertices)[vb + q.removed];
        let b = (*vertices)[vb + q.kept];
        // Sort preserves its input key pairs in the first 2E words.
        let price = ~(*scratch)[job.base + 2u*e];
        (*history)[vb + job.steps + (tag >> 1u)] = vec4u(a.original, b.original, price, d.revision+1u);
        (*vertices)[vb + q.kept].q = merge_endpoints(b.q, a.q);
    }
    storageBarrier();
    for (var v = ctx.index; v < plan.vertices.after; v += WORKGROUP_SIZE) {
        let source = move_source(scratch, plan.vertices, v);
        if source != v { (*vertices)[vb + v] = (*vertices)[vb + source]; }
    }
    apply_collapses(mesh, claims, d, scratch, plan, ctx);
    publish_collapses(mesh, m, plan, d.revision + 1u, ctx);
    if ctx.index == 0u {
        job.steps += accepted;
        job.offered += count;
        job.won += won;
        job.revision++;
        job.faces = plan.faces.after;
        job.status = progress(job);
        (*jobs)[m] = job;
    }
}
