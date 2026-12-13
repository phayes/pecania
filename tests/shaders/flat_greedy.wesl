// 3D endpoint control. One group per strictly validated mesh. The host
// owns the dispatch count and checked disjoint allocations throughout.
// An initialize dispatch followed by at most max(limit) step dispatches.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::{reduce_min_u32, reduce_sum_u32};
import nibe_gpu::collectives::broadcast::broadcast_u32;
import mopmesh::workgroup::layout::{
    INVALID, MeshDesc, mesh_desc_checked_rows, vertex_rows_fit, face_rows_fit, edge_rows_fit,
    attribute_rows_fit,
};
import mopmesh::workgroup::query::{
    vertex_fan_begin, vertex_fan_next, vertex_is_boundary, face_corners,
    VERTEX_FAN_WALKING, VERTEX_FAN_DONE,
};
import mopmesh::workgroup::split::split_offer;
import mopmesh::workgroup::policy::collapse_wedge;
import mopmesh::workgroup::collapse::{
    CollapseOffer, collapse_offer, COLLAPSE_INVALID, COLLAPSE_ALLOWED,
};
import mopmesh::workgroup::contract::{plan_collapse, apply_collapse, publish_collapse};
import mopmesh::workgroup::retire::source_row;
import mopmesh::workgroup::endpoint::{
    Cluster, endpoint, add_incident_face, valid_cluster, preserves_orientation,
    merge_endpoints, endpoint_cost, MAX_SAMPLES, MAX_WEIGHT,
};
import mopmesh::workgroup::validate::{ValidationReport, VALIDATION_OK, VALIDATION_SCRATCH, FAULT_KINDS};

struct Input {
    sample: vec4f,
    pinned: u32,
}

struct Face {
    uv: array<vec2f,3>,
    material: u32,
    original: u32,
}

struct Vertex {
    q: Cluster,
    original: u32,
    flags: u32,
    uv: vec2f,
}

struct Job {
    goal: u32,
    limit: u32,
    weight: f32,
    revision: u32,
    status: u32,
    steps: u32,
    faces: u32,
    reserved: u32,
}

@group(0) @binding(0) var<storage,read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage,read_write> claims: array<atomic<u32>>;
@group(0) @binding(2) var<storage,read> points: array<Input>;
@group(0) @binding(3) var<storage,read_write> faces: array<Face>;
@group(0) @binding(4) var<storage,read_write> vertices: array<Vertex>;
@group(0) @binding(5) var<storage,read_write> jobs: array<Job>;
@group(0) @binding(6) var<storage,read> checks: array<ValidationReport>;
@group(0) @binding(7) var<storage,read_write> history: array<vec4u>;

const ACTIVE = 1u;
const REACHED = 2u;
const CONSTRAINED = 3u;
const BUDGET = 4u;
const BAD_INPUT = 5u;
const RESOURCE = 6u;
const STALE = 7u;
const PINNED = 1u;
const SEAM = 2u;

// Preserve even a one-ended discontinuity. Compare the corresponding
// corners in opposite edge directions. Signed zeros are equivalent.
fn uv_key(uv: vec2f) -> vec2u {
    let words = bitcast<vec2u>(uv);
    return select(words, vec2u(), (words & vec2u(0x7fffffffu)) == vec2u());
}

fn initial_vertex(d: MeshDesc, v: u32) -> Vertex {
    let p = points[d.vertex_base + v];
    var q = endpoint(p.sample.xyz, p.sample.w);
    var flags = select(0u, PINNED, p.pinned != 0u);
    var uv = vec2f();
    var fan = vertex_fan_begin(&mesh, d, v, d.edge_count);
    loop {
        fan = vertex_fan_next(&mesh, d, fan);
        if fan.state != VERTEX_FAN_WALKING { break; }
        if fan.face == INVALID { continue; }
        let edge = split_offer(&mesh, d, fan.edge);
        if !edge.ok { return Vertex(); }
        let side = u32(edge.ends.y == v);
        let i = edge.slots[side];
        let f = faces[d.face_base + fan.face];
        uv = f.uv[i];
        if any((bitcast<vec2u>(uv) & vec2u(0x7f800000u)) == vec2u(0x7f800000u)) {
            return Vertex();
        }
        if !edge.boundary {
            let other = faces[d.face_base + edge.faces[1u - side]];
            let j = edge.slots[1u - side];
            if f.material != other.material || any(uv_key(uv) != uv_key(other.uv[(j+1u)%3u]))
                || any(uv_key(f.uv[(i+1u)%3u]) != uv_key(other.uv[j])) {
                flags |= SEAM;
            }
        }
        let b = points[d.vertex_base + fan.far].sample.xyz;
        let c = points[d.vertex_base + edge.opposite[side]].sample.xyz;
        q = add_incident_face(q, b, c);
    }
    if fan.state != VERTEX_FAN_DONE { return Vertex(); }
    return Vertex(q, v, flags, uv);
}

fn progress(job: Job) -> u32 {
    if job.faces <= job.goal { return REACHED; }
    return select(ACTIVE, BUDGET, job.steps >= job.limit);
}

// Each dispatch is for exactly one job per descriptor, with matching
// validation reports. The other bindings can fail capacity checks.
@compute @workgroup_size(WORKGROUP_SIZE)
fn initialize(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let checked = mesh_desc_checked_rows(&mesh, m);
    let d = checked.desc;
    var job = jobs[m];
    job.steps = 0u;
    job.faces = d.face_count;
    job.status = progress(job);
    let bits = bitcast<u32>(job.weight);
    if checks[m].status == VALIDATION_SCRATCH {
        job.status = RESOURCE;
    } else if !checked.ok || checks[m].status != VALIDATION_OK || checks[m].checked != FAULT_KINDS
        || (bits > bitcast<u32>(MAX_WEIGHT) && bits != 0x80000000u) {
        job.status = BAD_INPUT;
    } else if d.revision != job.revision {
        job.status = STALE;
    } else if d.vertex_count > MAX_SAMPLES || d.face_count > MAX_SAMPLES / 3u
        || !vertex_rows_fit(d, arrayLength(&points)) || !vertex_rows_fit(d, arrayLength(&vertices))
        || !vertex_rows_fit(d, arrayLength(&history)) || !face_rows_fit(d, arrayLength(&faces))
        || !attribute_rows_fit(d.claim_base, d.vertex_count, arrayLength(&claims)) {
        job.status = RESOURCE;
    }
    var bad = 0u;
    if job.status < BAD_INPUT {
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            let row = initial_vertex(d, v);
            if !valid_cluster(row.q) { bad++; }
            vertices[d.vertex_base + v] = row;
        }
    }
    let failures = reduce_sum_u32(bad, ctx);
    let missing = scratch_max_missing(ctx);
    storageBarrier();
    if ctx.index == 0u {
        if failures != 0u { job.status = BAD_INPUT; }
        if missing != 0u { job.status = RESOURCE; }
        jobs[m] = job;
    }
}

// The high 16 bits of the second key identify the original removed
// sample. Distinct live IDs make the all-ones sentinel unreachable.
const_assert MAX_SAMPLES <= 65536u;

fn eligible(d: MeshDesc, q: CollapseOffer) -> bool {
    let a = vertices[d.vertex_base + q.removed];
    let b = vertices[d.vertex_base + q.kept];
    if a.flags != 0u || (b.flags & SEAM) != 0u || vertex_is_boundary(&mesh,d,q.removed) {
        return false;
    }
    var fan = vertex_fan_begin(&mesh, d, q.removed, d.edge_count);
    loop {
        fan = vertex_fan_next(&mesh, d, fan);
        if fan.state != VERTEX_FAN_WALKING { break; }
        let w = collapse_wedge(&mesh, d, q, fan);
        if !w.ok { return false; }
        if w.erased { continue; }
        let x = vertices[d.vertex_base + w.before[(w.corner + 1u) % 3u]].q.sample;
        let y = vertices[d.vertex_base + w.before[(w.corner + 2u) % 3u]].q.sample;
        if !preserves_orientation(a.q.sample.xyz, b.q.sample.xyz, x.xyz, y.xyz) { return false; }
    }
    return fan.state == VERTEX_FAN_DONE;
}

// Score every legal direction. Use three scalar minima to preserve
// full precision as well as both tie IDs across arbitrary lane counts.
fn winner(d: MeshDesc, weight: f32, ctx: WorkgroupContext) -> vec3u {
    var best = vec3u(INVALID);
    var failed = 0u;
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        var q = collapse_offer(&mesh, d, e, false);
        if q.status == COLLAPSE_INVALID { failed = 1u; }
        if q.status != COLLAPSE_ALLOWED { continue; }
        for (var side = 0u; side < 2u; side++) {
            q.kept = q.site.ends[side];
            q.removed = q.site.ends[1u-side];
            if !eligible(d, q) { continue; }
            let a = vertices[d.vertex_base + q.removed];
            let b = vertices[d.vertex_base + q.kept];
            let score = endpoint_cost(b.q, a.q, weight);
            let price = bitcast<u32>(score.value) & 0x7fffffffu;
            if !score.valid || price >= 0x7f800000u { failed = 1u; continue; }
            let ids = (a.original << 16u) | b.original;
            if price < best.x || (price == best.x && ids < best.y) {
                best = vec3u(price, ids, e * 2u + side);
            }
        }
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

@compute @workgroup_size(WORKGROUP_SIZE)
fn step(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    var job = jobs[m];
    if broadcast_u32(job.status, 0u, ctx) != ACTIVE { return; }
    let checked = mesh_desc_checked_rows(&mesh, m);
    let d = checked.desc;
    let stale = !checked.ok || d.revision != job.revision || d.revision == INVALID;
    storageBarrier();
    if broadcast_u32(u32(stale), 0u, ctx) != 0u {
        if ctx.index == 0u { jobs[m].status = STALE; }
        return;
    }
    let best = winner(d, job.weight, ctx);
    if broadcast_u32(best.z, 0u, ctx) == INVALID {
        if ctx.index == 0u { jobs[m].status = select(best.y, CONSTRAINED, best.y == INVALID); }
        return;
    }
    let q = collapse_offer(&mesh, d, best.z >> 1u, (best.z & 1u) != 0u);
    let p = plan_collapse(d, q, arrayLength(&claims));
    if broadcast_u32(u32(p.ok), 0u, ctx) == 0u {
        if ctx.index == 0u { jobs[m].status = RESOURCE; }
        return;
    }

    // Gather original corners before topology changes. Tail sources
    // are read only, and a surviving row has exactly one destination.
    let vb = d.vertex_base;
    let survivor = vertices[vb + p.kept];
    for (var f = ctx.index; f < p.faces.after; f += WORKGROUP_SIZE) {
        let source = source_row(p.faces, f);
        let tri = face_corners(&mesh, d, source);
        var row = faces[d.face_base + source];
        for (var k = 0u; k < 3u; k++) {
            if tri[k] == p.removed { row.uv[k] = survivor.uv; }
        }
        faces[d.face_base + f] = row;
    }
    apply_collapse(&mesh, &claims, d, p, ctx);
    if ctx.index == 0u {
        let old = vertices[vb + p.removed];
        history[vb + job.steps] = vec4u(old.original, survivor.original, best.x, d.revision + 1u);
        vertices[vb + p.kept].q = merge_endpoints(survivor.q, old.q);
        let moved = p.vertices.moved.x;
        if moved != INVALID { vertices[vb + p.removed] = vertices[vb + moved]; }
    }
    publish_collapse(&mesh, m, p, d.revision + 1u, ctx);
    if ctx.index == 0u {
        job.steps++;
        job.revision++;
        job.faces = p.faces.after;
        job.status = progress(job);
        jobs[m] = job;
    }
}

// Bind a separate array of edge capacity at binding 7 for this
// diagnostic dispatch on the initial snapshot. No edits.
@compute @workgroup_size(WORKGROUP_SIZE)
fn inspect(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let job = jobs[group.x];
    if job.status >= BAD_INPUT { return; }
    let checked = mesh_desc_checked_rows(&mesh, group.x);
    let d = checked.desc;
    if !checked.ok || !edge_rows_fit(d, arrayLength(&history)) { return; }
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        var q = collapse_offer(&mesh, d, e, false);
        var row = vec4u(q.site.ends, INVALID, INVALID);
        if q.status == COLLAPSE_ALLOWED {
            for (var side = 0u; side < 2u; side++) {
                q.kept = q.site.ends[side];
                q.removed = q.site.ends[1u-side];
                if eligible(d, q) {
                    let cost = endpoint_cost(vertices[d.vertex_base+q.kept].q,
                                             vertices[d.vertex_base+q.removed].q, job.weight);
                    if cost.valid { row[2u + side] = bitcast<u32>(cost.value); }
                }
            }
        }
        history[d.edge_base + e] = row;
    }
}
