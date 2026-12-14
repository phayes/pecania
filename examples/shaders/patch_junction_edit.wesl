// Bounded Phase 4 experiment. Three stable request slots per surface.
// Each accepted split must be interior on every copy. A parent triangle
// and both its children keep the same replica set until repartitioning.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import package::patch_junction::{Surface, Element, Report, bases};
import package::junction_result::{
    SplitRequest, SplitReport, NO_REPORT, APPLIED, CONTENDED, NEEDS_CAPACITY, STALE_REQUEST,
    NOT_SUPPORTED, SURFACE_ROLLED_BACK, INVALID_SURFACE, REVISION_EXHAUSTED, split_outcome, VertexSample,
};
import pecania::workgroup::layout::{
    INVALID, MeshDesc, MeshWords, CheckedMeshDesc, mesh_desc_checked_rows, set_mesh_growth, set_mesh_shrink,
    vertex_edge, edge_vertices, edge_faces, face_edges,
    set_vertex_edge, set_edge_vertices, set_edge_faces, set_face_edges,
};
import pecania::workgroup::split::{
    SPLIT_INTERIOR, SplitOffer, split_offer, split_delta, split_initialize, split_commit,
};

const JOBS = 3u;
const GROW = vec3u(SPLIT_INTERIOR.vertices, SPLIT_INTERIOR.edges, SPLIT_INTERIOR.faces);
const FEATURE = 42u << 1u;
const DISABLED = 0u;
const BAD_INPUT = 1u;
const STALE = 2u;
const UNSUPPORTED = 3u;
const SHORTAGE = 4u;
const LOST = 5u;
const WON = 6u;

struct Plan {
    status: u32,
    participants: u32,
    ticket: u32,
    edge: u32,
    ids: vec4u,       // First new ID of each kind and output revision.
    missing: vec4u,   // One bit per patch, one mask per resource.
}

// Bind the immutable original to bid, and only the trial to stage.
// No entry point accesses more than eight storage buffers.
@group(0) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> rows: array<vec4u>;
@group(0) @binding(2) var<storage, read> before: array<Surface>;
@group(0) @binding(3) var<storage, read> source: array<Element>;
@group(0) @binding(4) var<storage, read> precheck: array<Report>;
// Global edge, input revision, priority (30 bits), application request tag.
@group(0) @binding(5) var<storage, read> jobs: array<vec4u>;
@group(0) @binding(6) var<storage, read_write> claims: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> plans: array<Plan>;
@group(0) @binding(8) var<storage, read_write> after: array<Surface>;
@group(0) @binding(9) var<storage, read_write> predicted: array<Element>;
@group(0) @binding(10) var<storage, read> postcheck: array<Report>;

fn passed(check: Report) -> bool {
    return check.bits == 0u && check.first == INVALID;
}

fn local_edge(d: MeshDesc, id: u32) -> u32 {
    let first = bases(d).y;
    for (var i = 0u; i < d.edge_count; i++) {
        if rows[first + i].x == id { return i; }
    }
    return INVALID;
}

fn counts(d: MeshDesc) -> vec3u {
    return vec3u(d.vertex_count, d.edge_count, d.face_count);
}

fn prepare(i: u32) -> Plan {
    let s = before[i / JOBS];
    let r = jobs[i];
    var p = Plan(DISABLED, 0u, 0u, r.x, vec4u(INVALID), vec4u());
    if !passed(precheck[i / JOBS]) {
        p.status = BAD_INPUT;
        return p;
    }
    if r.x == INVALID { return p; }
    p.status = STALE;
    if s.revision >= INVALID - 1u || r.y != s.revision { return p; }
    p.status = UNSUPPORTED;
    if r.x >= s.counts.y || r.z >= (1u << 30u) { return p; }
    let e = source[s.first_element + s.counts.x + r.x];
    if e.payload != FEATURE || e.copies == 0u { return p; }
    let a = source[s.first_element + e.vertices.x].payload;
    let b = source[s.first_element + e.vertices.y].payload;
    if a == b || ((a ^ b) & 0x00010001u) != 0u { return p; }
    var missing = vec3u();
    for (var side = 0u; side < s.patch_count; side++) {
        let bit = 1u << side;
        if (e.copies & bit) == 0u { continue; }
        let d = mesh_desc_checked_rows(&mesh, s.first_patch + side).desc;
        let offer = split_offer(&mesh, d, local_edge(d, r.x));
        if !offer.ok || offer.boundary { return p; }
        let left = vec3u(d.vertex_capacity, d.edge_capacity, d.face_capacity) - counts(d);
        if left.x < GROW.x { missing.x |= bit; }
        if left.y < GROW.y { missing.y |= bit; }
        if left.z < GROW.z { missing.z |= bit; }
    }
    // Only a supported offer may request growth.
    p.participants = e.copies;
    if any(missing != vec3u()) {
        p.missing = vec4u(missing, 0u);
        p.status = SHORTAGE;
        return p;
    }
    // Zero means unclaimed. Higher priority wins, then lower stable slot.
    p.ticket = (r.z << 2u) | (JOBS - i % JOBS);
    p.status = LOST;
    return p;
}

@compute @workgroup_size(1)
fn bid(@builtin(workgroup_id) group: vec3u) {
    place_bid(group.x);
}

// The benchmark appends a compact list of stable slot indices after
// the three jobs per surface. Arrival order never determines priority.
@compute @workgroup_size(1)
fn bid_queued(@builtin(workgroup_id) group: vec3u) {
    let slots = JOBS * arrayLength(&before);
    if group.x >= slots || slots + group.x >= arrayLength(&jobs) { return; }
    let i = jobs[slots + group.x].x;
    if i < slots { place_bid(i); }
}

fn place_bid(i: u32) {
    let p = prepare(i);
    plans[i] = p;
    if p.ticket == 0u { return; }
    let s = before[i / JOBS];
    for (var side = 0u; side < s.patch_count; side++) {
        if (p.participants & (1u << side)) != 0u {
            atomicMax(&claims[s.first_patch + side], p.ticket);
        }
    }
}

// The ordered pass boundary makes every bid visible. Reserve disjoint
// global ID ranges by stable slot order, never by arrival order.
@compute @workgroup_size(1)
fn resolve(@builtin(workgroup_id) group: vec3u) {
    let i = group.x;
    let s = before[i];
    var next = s;
    for (var j = 0u; j < JOBS; j++) {
        let slot = JOBS * i + j;
        let p = plans[slot];
        if p.ticket == 0u { continue; }
        var won = true;
        for (var side = 0u; side < s.patch_count; side++) {
            if (p.participants & (1u << side)) != 0u &&
                atomicLoad(&claims[s.first_patch + side]) != p.ticket {
                won = false;
            }
        }
        if won {
            next.revision = s.revision + 1u;
            plans[slot].status = WON;
            plans[slot].ids = vec4u(next.counts.xyz, next.revision);
            next.counts = vec4u(next.counts.xyz + GROW, 0u);
        }
    }
    after[i] = next;
}

// Predict the new reference from global triangles. This pass cannot see
// the patches or their tags. Every input element owns one output slot
// plus its children, even when the parent keeps a different local row.
fn face(parent: Element, v: vec3u, e: vec3u) -> Element {
    return Element(parent.owner, parent.copies, parent.payload, 0u,
        vec4u(v, 0u), vec4u(e, 0u));
}

fn endpoints(a: u32, b: u32) -> vec4u {
    return vec4u(min(a,b), max(a,b), INVALID, 0u);
}

fn midpoint(a: u32, b: u32) -> u32 {
    // Bid checked parity independently for both 16-bit coordinates.
    return (a & b) + ((a ^ b) >> 1u);
}

fn predict_face(i: u32, out_base: vec3u, id: u32, t: Element) {
    for (var j = 0u; j < JOBS; j++) {
        let p = plans[JOBS * i + j];
        if p.status != WON { continue; }
        for (var k = 0u; k < 3u; k++) {
            if t.edges[k] != p.edge { continue; }
            let a = t.vertices[k];
            let b = t.vertices[(k + 1u) % 3u];
            let c = t.vertices[(k + 2u) % 3u];
            let m = p.ids.x;
            let side = u32(a > b);
            let spoke = p.ids.y + 1u + side;
            predicted[out_base.y + spoke] = Element(t.owner, t.copies, 0u, 0u,
                endpoints(c, m), vec4u(vec3u(INVALID), 0u));
            let left = vec3u(select(p.edge, p.ids.y, a > b), spoke, t.edges[(k + 2u) % 3u]);
            let right = vec3u(select(p.ids.y, p.edge, a > b), t.edges[(k + 1u) % 3u], spoke);
            let child = p.ids.z + side;
            predicted[out_base.z + select(id, child, a > b)] = face(t, vec3u(a,m,c), left);
            predicted[out_base.z + select(child, id, a > b)] = face(t, vec3u(m,b,c), right);
            return;
        }
    }
    predicted[out_base.z + id] = t;
}

fn element_bases(s: Surface) -> vec3u {
    let e = s.first_element + s.counts.x;
    return vec3u(s.first_element, e, e + s.counts.y);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn predict(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let i = group.x;
    let s = before[i];
    let old = element_bases(s);
    let dest = element_bases(after[i]);
    for (var v = ctx.index; v < s.counts.x; v += WORKGROUP_SIZE) {
        predicted[dest.x + v] = source[old.x + v];
    }
    for (var id = ctx.index; id < s.counts.y; id += WORKGROUP_SIZE) {
        var e = source[old.y + id];
        for (var j = 0u; j < JOBS; j++) {
            let p = plans[JOBS * i + j];
            if p.status != WON || p.edge != id { continue; }
            let m = p.ids.x;
            let a = e.vertices.x;
            let b = e.vertices.y;
            let xy = midpoint(source[old.x + a].payload, source[old.x + b].payload);
            predicted[dest.x + m] = Element(e.owner, e.copies, xy, 0u,
                vec4u(vec3u(INVALID), 0u), vec4u(vec3u(INVALID), 0u));
            e.vertices = endpoints(b,m);
            predicted[dest.y + p.ids.y] = e;
            e.vertices = endpoints(a,m);
        }
        predicted[dest.y + id] = e;
    }
    for (var id = ctx.index; id < s.counts.z; id += WORKGROUP_SIZE) {
        predict_face(i, dest, id, source[old.z + id]);
    }
}

// Each workgroup writes one disjoint patch. Flip the identity transfer
// if the local directed edge runs from higher global ID to lower.
fn transfer(d: MeshDesc, base: vec3u, q: SplitOffer, ids: vec4u) {
    let delta = split_delta(d, q, 0u);
    let a = rows[base.x + q.ends.x];
    let b = rows[base.x + q.ends.y];
    let reverse = a.x > b.x;
    let old = rows[base.y + q.edge];
    rows[base.x + delta.vertex] = vec4u(ids.x, old.y, ids.w, midpoint(a.w,b.w));
    let other = vec4u(ids.y, old.yzw);
    rows[base.y + q.edge] = select(old, other, reverse);
    rows[base.y + delta.other] = select(other, old, reverse);
    for (var k = 0u; k < 2u; k++) {
        let side = k ^ u32(reverse);
        let parent = rows[base.z + q.faces[k]];
        let child = vec4u(ids.z + side, parent.yzw);
        rows[base.z + q.faces[k]] = select(parent, child, reverse);
        rows[base.z + delta.children[k]] = select(child, parent, reverse);
        rows[base.y + delta.spokes[k]] = vec4u(ids.y + 1u + side, parent.y, ids.w, 0u);
    }
}

// The fixture has few surfaces with contiguous patch ranges.
fn surface_of(m: u32) -> u32 {
    var i = 0u;
    while i + 1u < arrayLength(&before) && before[i+1u].first_patch <= m { i++; }
    return i;
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn stage(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    stage_patch(ctx, group.x);
}

// Test variant. Dispatch stage for one patch, check visibility, then
// finish the remaining patches without revisiting the first.
@compute @workgroup_size(WORKGROUP_SIZE)
fn stage_rest(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    stage_patch(ctx, group.x + 1u);
}

fn stage_patch(ctx: WorkgroupContext, m: u32) {
    let i = surface_of(m);
    let side = m - before[i].first_patch;
    let revised = after[i].revision != before[i].revision;
    let d = mesh_desc_checked_rows(&mesh, m).desc;
    let base = bases(d);
    var choice: Plan;
    for (var j = 0u; j < JOBS; j++) {
        let p = plans[JOBS * i + j];
        if p.status == WON && (p.participants & (1u << side)) != 0u {
            choice = p;
        }
    }
    let split = choice.status == WON;
    let live = counts(d) + select(vec3u(), GROW, split);
    var q: SplitOffer;
    // The bid proved an interior offer and room for rank zero on
    // this exact copy. No other winner can touch it before commit.
    if split && ctx.index == 0u {
        q = split_offer(&mesh, d, local_edge(d, choice.edge));
        split_initialize(&mesh, d, q, 0u);
        transfer(d, base, q, choice.ids);
    }
    storageBarrier();
    if split && ctx.index == 0u { split_commit(&mesh, d, q, 0u); }
    if revised {
        for (var k = 0u; k < 3u; k++) {
            for (var j = ctx.index; j < live[k]; j += WORKGROUP_SIZE) {
                rows[base[k] + j].z = after[i].revision;
            }
        }
    }
    storageBarrier();
    if revised && ctx.index == 0u { set_mesh_growth(&mesh, m, live, after[i].revision); }
}

// A single record selects topology, attributes and table together.
// Bank, revision, outcome and diagnostic bits. All zeroes fail closed.
const ORIGINAL = 1u;
const PUBLISHED = 2u;
const REJECTED = 3u;
const INVALID_INPUT = 4u;
// The original is readable before publication, but no request has a
// final outcome yet. In particular old plan words cannot authorize a retry.
const PENDING = 5u;
@group(0) @binding(11) var<storage, read_write> decisions: array<vec4u>;

// Install a valid fallback before touching the trial. Refresh this on
// every attempt even if publication is skipped or its buffers are reused.
@compute @workgroup_size(1)
fn begin_round(@builtin(workgroup_id) group: vec3u) {
    let i = group.x;
    if passed(precheck[i]) {
        decisions[i] = vec4u(0u, before[i].revision, PENDING, 0u);
    } else {
        decisions[i] = vec4u(INVALID, INVALID, INVALID_INPUT, precheck[i].bits);
    }
}

@compute @workgroup_size(1)
fn publish(@builtin(workgroup_id) group: vec3u) {
    let i = group.x;
    let rev = before[i].revision;
    if !passed(precheck[i]) {
        decisions[i] = vec4u(INVALID, INVALID, INVALID_INPUT, precheck[i].bits);
    } else if after[i].revision == rev {
        decisions[i] = vec4u(0u, rev, ORIGINAL, 0u);
    } else if !passed(postcheck[i]) {
        decisions[i] = vec4u(0u, rev, REJECTED, postcheck[i].bits);
    } else {
        decisions[i] = vec4u(1u, after[i].revision, PUBLISHED, 0u);
    }
}

// Independent reader in a later dispatch. Check every selected row's
// revision, including untouched patches of a surface with a winner.
@group(0) @binding(12) var<storage, read_write> trial_mesh: array<u32>;
@group(0) @binding(13) var<storage, read> trial_rows: array<vec4u>;
// One receipt per patch follows the surface records in the same buffer.
// Reading both validation reports still fits eight bindings.

fn visible_bank(i: u32) -> u32 {
    let choice = decisions[i];
    if !passed(precheck[i]) { return INVALID; }
    let trial = choice.x == 1u && choice.z == PUBLISHED;
    let original = choice.x == 0u &&
        (choice.z == ORIGINAL || choice.z == REJECTED || choice.z == PENDING);
    if !(trial || original) || before[i].revision >= INVALID - choice.x ||
        choice.y != before[i].revision + choice.x { return INVALID; }
    if trial && !passed(postcheck[i]) { return INVALID; }
    return choice.x;
}

// Optional projection for the application. A dense output index maps
// to exactly one private slot. Only the driver knows those indices.
@group(0) @binding(20) var<storage, read> request_order: array<u32>;
@group(0) @binding(21) var<storage, read_write> split_reports: array<SplitReport>;

fn final_split(slot: u32) -> SplitReport {
    let i = slot / JOBS;
    if i >= arrayLength(&before) { return SplitReport(); }
    let job = jobs[slot];
    if job.x == INVALID { return SplitReport(); }
    let q = SplitRequest(i, job.x, job.y, job.w);
    let choice = decisions[i];
    if choice.z == PENDING { return SplitReport(); }
    if !passed(precheck[i]) &&
        all(choice == vec4u(INVALID, INVALID, INVALID_INPUT, precheck[i].bits)) {
        return SplitReport(q, INVALID_SURFACE, INVALID, INVALID, INVALID);
    }
    // Inconsistent or uninitialized proof is not a terminal result.
    if visible_bank(i) == INVALID { return SplitReport(); }
    if choice.z == REJECTED {
        if passed(postcheck[i]) || choice.w != postcheck[i].bits { return SplitReport(); }
        return SplitReport(q, SURFACE_ROLLED_BACK, choice.y, INVALID, INVALID);
    }
    if choice.w != 0u { return SplitReport(); }
    let p = plans[slot];
    if p.edge != q.edge { return SplitReport(); }
    if p.status == WON {
        if choice.z != PUBLISHED || p.ids.w != choice.y ||
            q.edge >= before[i].counts.y { return SplitReport(); }
        // ID assignment is append-only in this experiment. Check the
        // exact reservation, even for the second disjoint winner.
        var first = before[i].counts.xyz;
        for (var k = i * JOBS; k < slot; k++) {
            if plans[k].status == WON { first += GROW; }
        }
        if any(p.ids.xyz != first) { return SplitReport(); }
        return SplitReport(q, APPLIED, choice.y, p.ids.x, p.ids.y);
    }
    var status: u32;
    switch p.status {
        case STALE: {
            status = select(STALE_REQUEST, REVISION_EXHAUSTED, q.revision == before[i].revision);
        }
        case UNSUPPORTED: { status = NOT_SUPPORTED; }
        case SHORTAGE: { status = NEEDS_CAPACITY; }
        case LOST: { status = CONTENDED; }
        default: { return SplitReport(); }
    }
    return SplitReport(q, status, choice.y, INVALID, INVALID);
}

@compute @workgroup_size(1)
fn report_splits(@builtin(workgroup_id) group: vec3u) {
    let j = group.x;
    let r = final_split(request_order[j]);
    if split_outcome(r, r.request) == NO_REPORT {
        split_reports[j] = SplitReport();
    } else {
        split_reports[j] = r;
    }
}

// Optional read immediately after report_splits verified the input.
// Recheck the publication and its postcondition, using the eighth
// binding for the participants required by the accepted split. The
// lookup reads no payloads from the reference table.
@group(0) @binding(22) var<storage, read_write> midpoints: array<VertexSample>;

fn published_midpoint(r: SplitReport) -> VertexSample {
    let q = r.request;
    let i = q.surface;
    if split_outcome(r, q) != APPLIED || i >= arrayLength(&before) ||
        any(decisions[i] != vec4u(1u, r.revision, PUBLISHED, 0u)) ||
        !passed(postcheck[i]) { return VertexSample(); }
    let s = before[i];
    if q.revision != s.revision || r.midpoint < s.counts.x { return VertexSample(); }
    var required = 0u;
    for (var j = 0u; j < JOBS; j++) {
        let p = plans[i * JOBS + j];
        if p.status == WON && p.edge == q.edge && p.ids.x == r.midpoint &&
            p.ids.y == r.other_half && p.ids.w == r.revision {
            required = p.participants;
        }
    }
    if required == 0u { return VertexSample(); }
    var present = 0u;
    var owner = INVALID;
    var payload = 0u;
    var found_owner = false;
    for (var p = 0u; p < s.patch_count; p++) {
        let checked = mesh_desc_checked_rows(&trial_mesh, s.first_patch + p);
        let d = checked.desc;
        if !checked.ok || d.revision != r.revision { return VertexSample(); }
        let base = bases(d).x;
        let bit = 1u << p;
        for (var v = 0u; v < d.vertex_count; v++) {
            let row = trial_rows[base + v];
            if row.x != r.midpoint { continue; }
            if (present & bit) != 0u || row.z != r.revision ||
                (present != 0u && (owner != row.y || payload != row.w)) {
                return VertexSample();
            }
            present |= bit;
            owner = row.y;
            payload = row.w;
            found_owner = found_owner || p == owner;
        }
    }
    if !found_owner || present != required { return VertexSample(); }
    return VertexSample(q, r.midpoint, r.revision, owner, countOneBits(present),
        payload & 0xffffu, payload >> 16u);
}

@compute @workgroup_size(1)
fn read_midpoints(@builtin(workgroup_id) group: vec3u) {
    midpoints[group.x] = published_midpoint(split_reports[group.x]);
}

@compute @workgroup_size(1)
fn read_visible(@builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let i = surface_of(m);
    let choice = decisions[i];
    decisions[arrayLength(&before) + m] = vec4u(INVALID);
    let bank = visible_bank(i);
    if bank == INVALID { return; }
    let trial = bank == 1u;
    var d: MeshDesc;
    if trial {
        d = mesh_desc_checked_rows(&trial_mesh, m).desc;
    } else {
        d = mesh_desc_checked_rows(&mesh, m).desc;
    }
    if d.revision != choice.y { return; }
    let base = bases(d);
    let live = counts(d);
    for (var k = 0u; k < 3u; k++) {
        for (var j = 0u; j < live[k]; j++) {
            let id = base[k] + j;
            if trial {
                if trial_rows[id].z != choice.y { return; }
            } else if rows[id].z != choice.y { return; }
        }
    }
    decisions[arrayLength(&before) + m] = vec4u(live, choice.y);
}

// One optional capacity retry. The source and trial stay live while a
// separate dense allocation is filled from the published selection.
@group(0) @binding(14) var<storage, read_write> next_surfaces: array<Surface>;
@group(0) @binding(15) var<storage, read_write> next_elements: array<Element>;
@group(0) @binding(16) var<storage, read_write> next_jobs: array<vec4u>;
@group(0) @binding(17) var<storage, read_write> next_mesh: array<u32>;
@group(0) @binding(18) var<storage, read_write> next_rows: array<vec4u>;

// Scheduling experiment only. Reissue a lost bid after publication
// on this fixed set of feature segments. A new revision alone can
// never authorize a retry. Check that the original feature still
// joins the same vertices, then let bid check all copies again.
fn reissue(slot: u32) -> bool {
    // This experiment only retries contention. Do not carry the
    // capacity requests that ordinary relocation would schedule.
    next_jobs[slot] = vec4u(INVALID);
    let i = slot / JOBS;
    let old = before[i];
    let s = next_surfaces[i];
    let job = jobs[slot];
    if plans[slot].status != LOST || plans[slot].edge != job.x || s.revision == INVALID ||
        old.revision != job.y || s.revision != job.y + 1u ||
        job.x >= old.counts.y || job.x >= s.counts.y { return false; }
    let a = source[old.first_element + old.counts.x + job.x];
    let b = next_elements[s.first_element + s.counts.x + job.x];
    if b.payload != FEATURE || any(a.vertices != b.vertices) { return false; }
    next_jobs[slot] = vec4u(job.x, s.revision, job.zw);
    return true;
}

@compute @workgroup_size(1)
fn rescan(@builtin(workgroup_id) group: vec3u) {
    _ = reissue(group.x);
}

// Indirect dispatch arguments are (count, 1, 1). There is one producer
// per original stable slot, so the queue cannot exceed its allocation.
@group(0) @binding(19) var<storage, read_write> queued: atomic<u32>;

@compute @workgroup_size(1)
fn enqueue(@builtin(workgroup_id) group: vec3u) {
    if reissue(group.x) {
        let at = JOBS * arrayLength(&before) + atomicAdd(&queued, 1u);
        next_jobs[at] = vec4u(group.x, 0u, 0u, 0u);
    }
}

@compute @workgroup_size(1)
fn carry_selection(@builtin(workgroup_id) group: vec3u) {
    let i = group.x;
    let bank = visible_bank(i);
    var s = before[i];
    if bank == 1u { s = after[i]; }
    if bank == INVALID || s.revision != decisions[i].y { s.revision = INVALID; }
    next_surfaces[i] = s;
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn carry_table(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let i = group.x;
    let s = next_surfaces[i];
    let choice = decisions[i];
    // Retry only capacity refusals on an unchanged, valid input. An
    // advanced surface needs fresh requests even on its untouched patches.
    for (var j = ctx.index; j < JOBS; j += WORKGROUP_SIZE) {
        let k = JOBS * i + j;
        next_jobs[k] = vec4u(INVALID);
        if s.revision != INVALID && choice.z == ORIGINAL &&
            plans[k].status == SHORTAGE && jobs[k].y == s.revision {
            next_jobs[k] = jobs[k];
        }
    }
    let total = s.counts.x + s.counts.y + s.counts.z;
    // Keep unused table entries invalid across relocation, including
    // every record belonging to an invalid input surface.
    var end = arrayLength(&next_elements);
    if i+1u < arrayLength(&next_surfaces) { end = next_surfaces[i+1u].first_element; }
    for (var j = ctx.index; j < end - s.first_element; j += WORKGROUP_SIZE) {
        let k = s.first_element + j;
        if s.revision == INVALID || j >= total {
            next_elements[k] = Element(INVALID, INVALID, INVALID, INVALID, vec4u(INVALID), vec4u(INVALID));
        } else if choice.x == 1u { next_elements[k] = predicted[k]; }
        else { next_elements[k] = source[k]; }
    }
}

fn copy_topology(src: MeshWords, d: MeshDesc, dst: MeshDesc, lane: u32) {
    for (var v = lane; v < d.vertex_count; v += WORKGROUP_SIZE) {
        set_vertex_edge(&next_mesh, dst, v, vertex_edge(src, d, v));
    }
    for (var e = lane; e < d.edge_count; e += WORKGROUP_SIZE) {
        set_edge_vertices(&next_mesh, dst, e, edge_vertices(src, d, e));
        set_edge_faces(&next_mesh, dst, e, edge_faces(src, d, e));
    }
    for (var f = lane; f < d.face_count; f += WORKGROUP_SIZE) {
        set_face_edges(&next_mesh, dst, f, face_edges(src, d, f));
    }
}

// Binding 2 is the newly selected surface table for this entry point.
// The host checked the new capacities against both banks with grow_to.
@compute @workgroup_size(WORKGROUP_SIZE)
fn carry_patch(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let i = surface_of(m);
    let rev = before[i].revision;
    let updated = decisions[i].x == 1u;
    let dest = mesh_desc_checked_rows(&next_mesh, m);
    let dst = dest.desc;
    var src: CheckedMeshDesc;
    var valid = false;
    if rev != INVALID && dest.ok {
        if updated { src = mesh_desc_checked_rows(&trial_mesh, m); }
        else { src = mesh_desc_checked_rows(&mesh, m); }
        let live = counts(src.desc);
        valid = src.ok && src.desc.revision == rev &&
            all(live <= vec3u(dst.vertex_capacity, dst.edge_capacity, dst.face_capacity)) &&
            (all(live <= counts(dst)) || all(live >= counts(dst)));
    }
    let d = src.desc;
    if valid {
        if updated { copy_topology(&trial_mesh, d, dst, ctx.index); }
        else { copy_topology(&mesh, d, dst, ctx.index); }
        let old = bases(d);
        let dest = bases(dst);
        let live = counts(d);
        for (var k = 0u; k < 3u; k++) {
            for (var j = ctx.index; j < live[k]; j += WORKGROUP_SIZE) {
                let at = old[k] + j;
                if updated { next_rows[dest[k] + j] = trial_rows[at]; }
                else { next_rows[dest[k] + j] = rows[at]; }
            }
        }
    }
    storageBarrier();
    if ctx.index == 0u {
        // A reused destination may hold more splits from an earlier
        // submission. Counts in this split-only fixture move together.
        if !valid {
            // Never validate a previous submission's same-revision
            // rows as a successful copy. The missing replicas make
            // the entire surface unreadable at the next precheck.
            set_mesh_shrink(&next_mesh, m, vec3u(), INVALID);
        } else if all(counts(d) <= counts(dst)) {
            set_mesh_shrink(&next_mesh, m, counts(d), rev);
        } else {
            set_mesh_growth(&next_mesh, m, counts(d), rev);
        }
    }
}
