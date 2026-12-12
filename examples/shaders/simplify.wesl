// Example placement policy for an already embedded, simplicial
// heightfield. Use the original incident planes for the entire run.
// Each vertex holds integer xyz and (scalar << 8) | pin/frozen flags.
// Each edge has a feature ID in x. Each face has a lock in y.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import mopmesh::flat::layout::{INVALID, MeshDesc, mesh_desc_checked_rows, mesh_header};
import mopmesh::flat::query::face_corners;
import mopmesh::flat::validate::{ValidationReport, VALIDATION_OK, FAULT_KINDS};
import mopmesh::flat::qem::{
    GridQuadric, add_quadrics, quadric_ok, vertex_quadric, plane_quadric, quadric_cost, quadric_fits,
    MAX_QEM_VERTICES, MAX_QEM_WEIGHT, MAX_QEM_PLANES,
};
import nibe_gpu::collectives::reduce::reduce_sum_u32;
import workgroup::scratch::scratch_max_missing;
import mopmesh::flat::collapse::{CollapseOffer, COLLAPSE_ALLOWED, collapse_offer};
import mopmesh::flat::query::{
    vertex_is_boundary, vertex_fan_begin, vertex_fan_next, VERTEX_FAN_WALKING, VERTEX_FAN_DONE,
};
import mopmesh::flat::policy::collapse_wedge;
import mopmesh::flat::grid::{replace_corner_grid, GRID_SPAN, GRID_DEGENERATE, GRID_WINDING};

@group(0) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage, read> attributes: array<vec4u>;
// Header (label base, revision, proposal base, sort base) per mesh.
@group(0) @binding(2) var<storage, read_write> jobs: array<vec4u>;

const TOPOLOGY = 1u;
const BOUNDARY = 2u;
const PINNED = 4u;
const FROZEN = 8u;
const FEATURE = 16u;
const LOCKED_FACE = 32u;
const SPAN = 64u;
const FLAT = 128u;
const TURNED = 256u;

fn xy(base: u32, vertex: u32) -> vec2i {
    return bitcast<vec2i>(attributes[base + vertex].xy);
}

// Return all policy failures for a directed offer. A position pin
// prevents removal. An incidence lock freezes the entire vertex star.
fn blockers(d: MeshDesc, vb: u32, q: CollapseOffer) -> u32 {
    if q.status != COLLAPSE_ALLOWED { return TOPOLOGY; }
    if vertex_is_boundary(&mesh, d, q.removed) { return BOUNDARY; }
    let eb = vb + d.vertex_capacity;
    let fb = eb + d.edge_capacity;
    let flags = attributes[vb + q.removed].w;
    var mask = select(0u, PINNED, (flags & 1u) != 0u) | select(0u, FROZEN, (flags & 2u) != 0u);
    var fan = vertex_fan_begin(&mesh, d, q.removed, d.edge_count);
    loop {
        fan = vertex_fan_next(&mesh, d, fan);
        if fan.state != VERTEX_FAN_WALKING { break; }
        let w = collapse_wedge(&mesh, d, q, fan);
        if !w.ok { return TOPOLOGY; }
        if (attributes[vb + fan.far].w & 2u) != 0u { mask |= FROZEN; }
        if attributes[eb + fan.edge].x != 0u { mask |= FEATURE; }
        if attributes[fb + fan.face].y != 0u { mask |= LOCKED_FACE; }
        if w.erased { continue; }
        let x = w.before[(w.corner + 1u) % 3u];
        let y = w.before[(w.corner + 2u) % 3u];
        let status = replace_corner_grid(xy(vb, q.removed), xy(vb, x), xy(vb, y), xy(vb, w.after[w.corner]));
        if status == GRID_SPAN { mask |= SPAN; }
        if status == GRID_DEGENERATE { mask |= FLAT; }
        if status == GRID_WINDING { mask |= TURNED; }
    }
    return select(TOPOLOGY, mask, fan.state == VERTEX_FAN_DONE);
}

// Diagnostics for both directions, using the same checked storage and
// job ranges as coarsen. Does not make any proposals or change topology.
@compute @workgroup_size(WORKGROUP_SIZE)
fn inspect(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let checked = mesh_desc_checked_rows(&mesh, group.x);
    if !checked.ok { return; }
    let d = checked.desc;
    let job = jobs[group.x];
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        let first = blockers(d, job.x, collapse_offer(&mesh, d, e, false));
        let second = blockers(d, job.x, collapse_offer(&mesh, d, e, true));
        jobs[job.z + e] = vec4u(first, second, 0u, 0u);
    }
}

// Stable vertex IDs index the cluster array. Rows can move and IDs
// retire, but none are issued again in this shrinking-only schedule.
struct Control {
    budget: u32,
    weight: u32,
    status: u32,
    rounds: u32,
    contracted: u32,
}

@group(0) @binding(3) var<storage, read> handles: array<u32>;
@group(0) @binding(4) var<storage, read_write> clusters: array<GridQuadric>;
@group(0) @binding(5) var<storage, read_write> controls: array<Control>;
@group(0) @binding(6) var<storage, read> checks: array<ValidationReport>;
@group(0) @binding(7) var<storage, read> results: array<vec4u>;

const RUNNING = 1u;
const SETTLED = 2u;
const REFUSED = 3u;
const FAILED = 4u;

fn checked_input(m: u32) -> bool {
    return checks[m].status == VALIDATION_OK && checks[m].checked == FAULT_KINDS;
}

fn point(vb: u32, v: u32) -> vec4u {
    let data = attributes[vb + v];
    return vec4u(data.xyz, data.w >> 8u);
}

fn initial_quadric(d: MeshDesc, vb: u32, v: u32) -> GridQuadric {
    var q = vertex_quadric(point(vb, v));
    var fan = vertex_fan_begin(&mesh, d, v, d.edge_count);
    loop {
        fan = vertex_fan_next(&mesh, d, fan);
        if fan.state != VERTEX_FAN_WALKING || fan.face == INVALID { break; }
        let f = face_corners(&mesh, d, fan.face);
        let plane = plane_quadric(point(vb, f.x).xyz, point(vb, f.y).xyz, point(vb, f.z).xyz);
        q = add_quadrics(q, plane);
    }
    return q;
}

// The host supplies checked disjoint allocations and initial handle
// permutations. Every original face contributes to three vertex sums.
@compute @workgroup_size(WORKGROUP_SIZE)
fn initialize(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let checked = mesh_desc_checked_rows(&mesh, m);
    let d = checked.desc;
    let job = jobs[m];
    let valid = checked.ok && checked_input(m) && job.y == d.revision
        && d.vertex_count <= MAX_QEM_VERTICES && d.face_count <= MAX_QEM_PLANES / 3u
        && controls[m].weight <= MAX_QEM_WEIGHT;
    var bad = u32(!valid);
    if valid {
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            let q = initial_quadric(d, job.x, v);
            let id = handles[3u * (job.x + v)];
            clusters[d.vertex_base + id] = q;
            if !quadric_ok(q) { bad = 1u; }
        }
    }
    let failures = reduce_sum_u32(bad, ctx);
    let missing = scratch_max_missing(ctx);
    if ctx.index == 0u {
        controls[m].status = select(RUNNING, REFUSED, failures != 0u || missing != 0u);
        controls[m].rounds = 0u;
        controls[m].contracted = 0u;
    }
}

// Bijective mixing breaks ties along a strip without using the dense
// row order. The application assigns the initial, mesh-local edge IDs.
fn tie_key(id: u32) -> u32 {
    let x = id * 2654435769u;
    return (x ^ (x >> 16u)) * 0x85ebca6bu;
}

fn choose(d: MeshDesc, vb: u32, e: u32, c: Control) -> vec4u {
    let first = collapse_offer(&mesh, d, e, false);
    if first.status != COLLAPSE_ALLOWED { return vec4u(); }
    var second = first;
    second.kept = first.removed;
    second.removed = first.kept;
    let i = handles[3u * (vb + first.kept)];
    let j = handles[3u * (vb + second.kept)];
    let sum = add_quadrics(clusters[d.vertex_base + i], clusters[d.vertex_base + j]);
    let a = quadric_cost(sum, point(vb, first.kept), c.weight);
    let b = quadric_cost(sum, point(vb, second.kept), c.weight);
    let left = quadric_fits(a, c.budget) && blockers(d, vb, first) == 0u;
    let right = quadric_fits(b, c.budget) && blockers(d, vb, second) == 0u;
    if !left && !right { return vec4u(); }
    let flip = !left || (right && (b.words.x < a.words.x || (b.words.x == a.words.x && j < i)));
    let edge_id = handles[3u * (vb + d.vertex_capacity + e)];
    return vec4u(~select(a.words.x, b.words.x, flip), tie_key(edge_id), u32(flip), 1u);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn propose(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let checked = mesh_desc_checked_rows(&mesh, m);
    if !checked.ok { return; }
    let d = checked.desc;
    let job = jobs[m];
    let c = controls[m];
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        var proposal = vec4u();
        if c.status == RUNNING && checked_input(m) && d.revision == job.y {
            proposal = choose(d, job.x, e, c);
        }
        jobs[job.z + e] = proposal;
    }
}

// Follow only successful, newly published pairs. No two winners share
// a vertex. Thus no invocation reads a cluster another one is writing.
@compute @workgroup_size(WORKGROUP_SIZE)
fn advance(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let checked = mesh_desc_checked_rows(&mesh, m);
    let d = checked.desc;
    let outcome = results[m];
    let live = controls[m].status == RUNNING;
    let next_revision = jobs[m].y + u32(outcome.z != 0u);
    let ok = checked.ok && checked_input(m) && outcome.x == 1u
        && d.revision == outcome.y && next_revision == outcome.y;
    if live && ok && outcome.z > 0u {
        let base = mesh_header(&mesh).mesh_count + d.vertex_base;
        for (var v = ctx.index; v < d.vertex_capacity; v += WORKGROUP_SIZE) {
            let pair = results[base + v];
            if pair.x != INVALID {
                let a = d.vertex_base + pair.z;
                let b = d.vertex_base + pair.x;
                clusters[a] = add_quadrics(clusters[a], clusters[b]);
            }
        }
    }
    storageBarrier();
    if ctx.index == 0u && live {
        if !ok { controls[m].status = FAILED; }
        else if outcome.z == 0u { controls[m].status = SETTLED; }
        else {
            controls[m].rounds++;
            controls[m].contracted += outcome.z;
            jobs[m].y = d.revision;
        }
    }
}
