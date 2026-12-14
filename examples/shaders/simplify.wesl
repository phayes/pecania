// Example placement policy for an already embedded, simplicial
// heightfield. Use the original incident planes for the entire run.
// Each vertex holds integer xyz and (scalar << 8) | pin/frozen flags.
// Each edge has a feature ID in x. Each face has a lock in y.
public import workgroup::context::WORKGROUP_SIZE;
import package::coarsen::job_fits;
import workgroup::context::WorkgroupContext;
import pecania::workgroup::layout::{INVALID, MeshDesc, mesh_desc_checked_rows, mesh_header, edge_vertices};
import pecania::workgroup::query::face_corners;
import nibe_gpu::math::integer::wide::{mul_wide_i32, cmp_i64};
import pecania::workgroup::validate::{ValidationReport, VALIDATION_OK, FAULT_KINDS};
import pecania::workgroup::qem::{
    GridQuadric, add_quadrics, quadric_ok, vertex_quadric, plane_quadric, quadric_cost, quadric_fits,
    MAX_QEM_VERTICES, MAX_QEM_WEIGHT, MAX_QEM_PLANES,
};
import nibe_gpu::collectives::reduce::reduce_sum_u32;
import workgroup::scratch::scratch_max_missing;
import pecania::workgroup::collapse::{CollapseOffer, COLLAPSE_ALLOWED, collapse_offer};
import pecania::workgroup::query::{
    vertex_is_boundary, vertex_fan_begin, vertex_fan_next, VERTEX_FAN_WALKING, VERTEX_FAN_DONE,
};
import pecania::workgroup::policy::collapse_wedge;
import pecania::workgroup::grid::{replace_corner_grid, GRID_SPAN, GRID_DEGENERATE, GRID_WINDING};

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

// Only write diagnostics or clear old proposals within a checked range.
// The host supplies one header per mesh, disjoint from all these ranges.
fn proposals_fit(d: MeshDesc, base: u32) -> bool {
    let length = arrayLength(&jobs);
    return base >= mesh_header(&mesh).mesh_count && base <= length && d.edge_count <= length - base;
}

// Diagnostics on a host-validated mesh. Overwrite stale masks even if
// the caller has not refreshed the header since the last edit.
@compute @workgroup_size(WORKGROUP_SIZE)
fn inspect(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let checked = mesh_desc_checked_rows(&mesh, group.x);
    if !checked.ok || group.x >= arrayLength(&jobs) { return; }
    let d = checked.desc;
    let job = jobs[group.x];
    if !proposals_fit(d, job.z) { return; }
    let valid = job.y == d.revision && job_fits(d, job, arrayLength(&attributes),
        mesh_header(&mesh).mesh_count, arrayLength(&jobs));
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        if !valid {
            jobs[job.z + e] = vec4u(INVALID);
            continue;
        }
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
        if fan.state != VERTEX_FAN_WALKING { break; }
        // An open fan has one last neighbour with no face.
        if fan.face == INVALID { continue; }
        let f = face_corners(&mesh, d, fan.face);
        let plane = plane_quadric(point(vb, f.x).xyz, point(vb, f.y).xyz, point(vb, f.z).xyz);
        q = add_quadrics(q, plane);
    }
    if fan.state != VERTEX_FAN_DONE { q.planes = INVALID; }
    return q;
}

fn storage_fits(d: MeshDesc, job: vec4u) -> bool {
    let rows = min(arrayLength(&attributes), arrayLength(&handles) / 3u);
    let length = arrayLength(&clusters);
    return job_fits(d, job, rows, mesh_header(&mesh).mesh_count, arrayLength(&jobs))
        && d.vertex_base <= length && d.vertex_capacity <= length - d.vertex_base;
}

// The host supplies checked disjoint allocations and initial handle
// permutations. Every original face contributes to three vertex sums.
@compute @workgroup_size(WORKGROUP_SIZE)
fn initialize(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let checked = mesh_desc_checked_rows(&mesh, m);
    let d = checked.desc;
    let job = jobs[m];
    let valid = checked.ok && checked_input(m) && job.y == d.revision && storage_fits(d, job)
        && d.vertex_count <= MAX_QEM_VERTICES && d.face_count <= MAX_QEM_PLANES / 3u
        && controls[m].weight <= MAX_QEM_WEIGHT;
    var bad = u32(!valid);
    if valid {
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            let id = handles[3u * (job.x + v)];
            // Check the inverse too. Two original rows cannot own the
            // same output cluster, even with a damaged handle table.
            if id >= d.vertex_capacity || handles[3u * (job.x + id) + 1u] != v {
                bad = 1u;
                continue;
            }
            let q = initial_quadric(d, job.x, v);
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
    // Link status and site are symmetric. Only kept and removed depend
    // on direction, so reuse the checked site instead of walking both fans twice.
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
    if !proposals_fit(d, job.z) { return; }
    let c = controls[m];
    let enabled = c.status == RUNNING && checked_input(m)
        && d.revision == job.y && storage_fits(d, job);
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        var proposal = vec4u();
        if enabled {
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

// Optional exact audit. Both surfaces must be embedded on the same
// domain. All retained vertices are original points. Compare continuous
// piecewise affine height and scalar values, excluding material labels.
// Each vector stores height numerator/denominator and scalar n/d.
struct Quality {
    samples: vec4u,
    continuous: vec4u,
}

@group(0) @binding(8) var<storage, read_write> original: array<u32>;
@group(0) @binding(9) var<storage, read> source_points: array<vec4u>;
@group(0) @binding(10) var<storage, read_write> quality: array<Quality>;
var<workgroup> maxima: array<Quality, 256>;
var<workgroup> areas: array<vec2i, 256>;
const ZERO_ERROR = vec4u(0u, 1u, 0u, 1u);

fn unpack(data: vec4u) -> vec4i {
    return vec4i(vec4u(data.xyz, data.w >> 8u));
}

fn higher(a: vec2u, b: vec2u) -> vec2u {
    let x = mul_wide_i32(i32(a.x), i32(b.y));
    let y = mul_wide_i32(i32(b.x), i32(a.y));
    let order = cmp_i64(x, y);
    return select(a, b, order < 0 || (order == 0 && b.y < a.y));
}

// Zero denominators propagate a missing sample or invalid surface.
fn peak(a: vec4u, b: vec4u) -> vec4u {
    if a.y == 0u || b.y == 0u { return vec4u(); }
    return vec4u(higher(a.xy, b.xy), higher(a.zw, b.zw));
}

fn determinant(a: vec2i, b: vec2i) -> i32 {
    return a.x * b.y - a.y * b.x;
}

fn ratio(delta: vec2i, den: i32) -> vec4u {
    return vec4u(u32(abs(delta.x)), u32(abs(den)), u32(abs(delta.y)), u32(abs(den)));
}

// Locate an original sample in any closed final triangle containing
// it. Interpolation agrees across shared edges in both channels.
fn at_sample(d: MeshDesc, vb: u32, p: vec4i) -> vec4u {
    for (var f = 0u; f < d.face_count; f++) {
        let ids = face_corners(&mesh, d, f);
        let a = vec4i(point(vb, ids.x));
        let b = vec4i(point(vb, ids.y));
        let c = vec4i(point(vb, ids.z));
        let u = determinant(b.xy - p.xy, c.xy - p.xy);
        let v = determinant(c.xy - p.xy, a.xy - p.xy);
        let w = determinant(a.xy - p.xy, b.xy - p.xy);
        let sides = vec3i(u, v, w);
        if any(sides < vec3i(0)) && any(sides > vec3i(0)) { continue; }
        return ratio(u * (a.zw - p.zw) + v * (b.zw - p.zw) + w * (c.zw - p.zw), u + v + w);
    }
    return vec4u();
}

// Compare old segment ab with new segment cd. Contacts and overlaps
// only add old vertices, already covered above. All component differences
// fit i32. Each determinant has magnitude <= 2*127², and even the sum
// of the three absolute products fits i32. Comparing ratios needs i64.
fn at_crossing(a: vec4i, b: vec4i, c: vec4i, d: vec4i) -> vec4u {
    let r = b - a;
    let s = d - c;
    let q = c - a;
    let den = determinant(r.xy, s.xy);
    let t = determinant(q.xy, s.xy);
    let u = determinant(q.xy, r.xy);
    if min(t, u) <= min(0, den) || max(t, u) >= max(0, den) { return ZERO_ERROR; }
    return ratio(t * r.zw - u * s.zw - den * q.zw, den);
}

fn signed_area(ids: vec3u, vb: u32, initial: bool) -> i32 {
    var p: array<vec2i, 3>;
    for (var i = 0u; i < 3u; i++) {
        let v = vb + ids[i];
        if initial { p[i] = vec2i(source_points[v].xy); }
        else { p[i] = vec2i(attributes[v].xy); }
    }
    return determinant(p[1] - p[0], p[2] - p[0]);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn measure(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if WORKGROUP_SIZE > 256u {
        if ctx.index == 0u { quality[m] = Quality(); }
        return;
    }
    let before = mesh_desc_checked_rows(&original, m);
    let after = mesh_desc_checked_rows(&mesh, m);
    let vb = jobs[m].x;
    let state = controls[m].status;
    var local: Quality;
    var area = vec2i(0);
    if before.ok && after.ok && checked_input(m) && (state == RUNNING || state == SETTLED)
        && before.desc.face_count > 0u && before.desc.face_count <= MAX_QEM_PLANES / 3u
        && after.desc.face_count <= before.desc.face_count {
        let d = after.desc;
        let old = before.desc;
        local.samples = ZERO_ERROR;
        // Require a consistent nonzero winding and equal signed area.
        // These are sanity checks, not a proof of identical domains.
        let orientation = sign(signed_area(face_corners(&original, old, 0u), vb, true));
        for (var f = ctx.index; f < old.face_count; f += WORKGROUP_SIZE) {
            let x = signed_area(face_corners(&original, old, f), vb, true);
            if x == 0 || sign(x) != orientation { local.samples = vec4u(); }
            area.x += x;
        }
        for (var f = ctx.index; f < d.face_count; f += WORKGROUP_SIZE) {
            let x = signed_area(face_corners(&mesh, d, f), vb, false);
            if x == 0 || sign(x) != orientation { local.samples = vec4u(); }
            area.y += x;
        }
        for (var v = ctx.index; v < old.vertex_count; v += WORKGROUP_SIZE) {
            let p = unpack(source_points[vb + v]);
            local.samples = peak(local.samples, at_sample(d, vb, p));
        }
        local.continuous = local.samples;
        for (var i = ctx.index; i < old.edge_count; i += WORKGROUP_SIZE) {
            let pair = edge_vertices(&original, old, i);
            let a = unpack(source_points[vb + pair.x]);
            let b = unpack(source_points[vb + pair.y]);
            for (var j = 0u; j < d.edge_count; j++) {
                let ends = edge_vertices(&mesh, d, j);
                let c = vec4i(point(vb, ends.x));
                let e = vec4i(point(vb, ends.y));
                local.continuous = peak(local.continuous, at_crossing(a, b, c, e));
            }
        }
    }
    let lane = ctx.index;
    maxima[lane] = local;
    areas[lane] = area;
    workgroupBarrier();
    for (var stride = 1u; stride < WORKGROUP_SIZE; stride *= 2u) {
        if lane % (2u * stride) == 0u && lane + stride < WORKGROUP_SIZE {
            let b = maxima[lane + stride];
            areas[lane] += areas[lane + stride];
            maxima[lane].samples = peak(maxima[lane].samples, b.samples);
            maxima[lane].continuous = peak(maxima[lane].continuous, b.continuous);
        }
        workgroupBarrier();
    }
    if lane == 0u {
        if areas[0].x != areas[0].y { quality[m] = Quality(); }
        else { quality[m] = maxima[0]; }
    }
}
