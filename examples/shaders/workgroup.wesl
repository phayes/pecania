// An application pipeline over planar, positively oriented triangles.
// Dispatch one workgroup per mesh. Validate before each measurement.
// Results use dispatch IDs, so even a refused descriptor gets a fresh slot.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import mopmesh::flat::validate::{ValidationReport, VALIDATION_OK};
import mopmesh::flat::layout::{MeshDesc, mesh_desc_checked, mesh_desc_checked_rows, set_mesh_revision};
import mopmesh::flat::reduce::{TopologyCounts, mesh_topology_counts};
import mopmesh::flat::quad::Quad;
import mopmesh::flat::policy::{flip_rows, flip_corners, FlipProtection, flip_allowed};
import mopmesh::flat::select::{FlipState, flip_scratch, flip_select};
import mopmesh::flat::batch::{
    FLIP_FAN_LIMIT, FLIP_RESULT_FLIPPED, flip_begin, flip_offer, flip_request,
    flip_candidate_count, flip_selected, flip_apply_one, flip_applied, flip_end,
};

struct Summary {
    ready: u32,
    missing: u32,
    revision: u32,
    counts: TopologyCounts,
}
struct Result {
    before: Summary,
    after: Summary,
    attempted: u32,
    flips: u32,
    old_current: u32,
    new_current: u32,
}

// One column for each kind, addressed independently. This demo uses the
// maximum of the three attribute lengths so the columns share one binding.
struct Locks {
    vertex: u32,
    edge: u32,
    face: u32,
}

@group(0) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> claims: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> edits: array<u32>;
@group(0) @binding(3) var<storage, read> positions: array<vec2f>;
@group(0) @binding(4) var<storage, read_write> uv: array<vec2f>;
@group(0) @binding(5) var<storage, read> reports: array<ValidationReport>;
@group(0) @binding(6) var<storage, read_write> results: array<Result>;
@group(0) @binding(7) var<storage, read> locks: array<Locks>;

fn summarize(m: u32, ctx: WorkgroupContext) -> Summary {
    let checked = mesh_desc_checked_rows(&mesh, m);
    let ok = checked.ok && reports[m].status == VALIDATION_OK;
    var out: Summary;
    if broadcast_u32(select(0u, 1u, ok), 0u, ctx) != 0u {
        out.revision = checked.desc.revision;
        out.counts = mesh_topology_counts(&mesh, checked.desc, ctx);
        out.missing = scratch_max_missing(ctx);
        out.ready = select(0u, 1u, out.missing == 0u);
    }
    return out;
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn measure_before(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let value = summarize(group.x, ctx);
    if ctx.index == 0u {
        results[group.x].before = value;
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn measure_after(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let value = summarize(group.x, ctx);
    if ctx.index == 0u {
        results[group.x].after = value;
    }
}

// Swap in a shorter diagonal when both new triangles retain positive
// area and the old diagonal is continuous at both texture coordinates.
fn positive(a: vec2f, b: vec2f, c: vec2f) -> bool {
    let u = b - a;
    let v = c - a;
    return u.x * v.y > u.y * v.x;
}

fn wants_flip(desc: MeshDesc, q: Quad) -> bool {
    let a = positions[desc.vertex_base + q.a];
    let b = positions[desc.vertex_base + q.b];
    let c = positions[desc.vertex_base + q.c];
    let d = positions[desc.vertex_base + q.d];
    if !(dot(c - d, c - d) < dot(a - b, a - b) && positive(a, d, c) && positive(d, b, c)) {
        return false;
    }
    let src = flip_corners(desc, q);
    let seam = any(uv[src.a.x] != uv[src.a.y]) || any(uv[src.b.x] != uv[src.b.y]);
    let rows = flip_rows(desc, q);
    let v = rows.vertices;
    let f = rows.faces;
    return flip_allowed(FlipProtection(
        locks[rows.diagonal].edge != 0u,
        vec4(locks[v.x].vertex, locks[v.y].vertex, locks[v.z].vertex, locks[v.w].vertex) != vec4u(),
        vec2(locks[f.x].face, locks[f.y].face) != vec2u(),
        seam,
    ));
}

var<workgroup> state: FlipState;

@compute @workgroup_size(WORKGROUP_SIZE)
fn edit(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let checked = mesh_desc_checked(&mesh, m, arrayLength(&claims), arrayLength(&edits));
    let desc = checked.desc;
    let before = results[m].before;
    let ok = checked.ok && reports[m].status == VALIDATION_OK
        && before.ready == 1u && before.revision == desc.revision;
    if broadcast_u32(select(0u, 1u, ok), 0u, ctx) == 0u {
        if ctx.index == 0u {
            results[m].attempted = 0u;
            results[m].flips = 0u;
        }
        return;
    }

    let s = flip_scratch(desc);
    flip_begin(&claims, &edits, desc, s, 0u, &state, ctx);
    for (var e = ctx.index; e < desc.edge_count; e += WORKGROUP_SIZE) {
        let q = flip_offer(&mesh, desc, e);
        flip_request(&edits, s, q, q.ok && wants_flip(desc, q), &state);
    }
    flip_select(&mesh, &claims, &edits, desc, s, 4u, 42u, FLIP_FAN_LIMIT, &state, ctx);

    let count = flip_candidate_count(&state);
    for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
        let q = flip_selected(&mesh, &edits, desc, s, i);
        if !q.ok { continue; }
        // Snapshot all six sources before overwriting either destination.
        let src = flip_corners(desc, q);
        let first = array(uv[src.first.x], uv[src.first.y], uv[src.first.z]);
        let second = array(uv[src.second.x], uv[src.second.y], uv[src.second.z]);
        let delta = flip_apply_one(&mesh, &edits, desc, s, q);
        let base = 3u * (desc.face_base + delta.faces);
        for (var k = 0u; k < 3u; k++) {
            uv[base.x + k] = first[k];
            uv[base.y + k] = second[k];
        }
    }
    flip_applied(&state, ctx);
    flip_end(&edits, s, &state, ctx);
    if ctx.index == 0u {
        let flipped = edits[s.results + FLIP_RESULT_FLIPPED];
        if flipped != 0u {
            set_mesh_revision(&mesh, m, desc.revision + 1u);
        }
        results[m].attempted = 1u;
        results[m].flips = flipped;
    }
}

// Counts are unchanged by a flip. A cache keyed only by counts would
// miss the change in connectivity. Check the revision on the GPU.
@compute @workgroup_size(1)
fn consume(@builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let checked = mesh_desc_checked_rows(&mesh, m);
    let ok = checked.ok && reports[m].status == VALIDATION_OK;
    let revision = checked.desc.revision;
    let old = results[m].before;
    let current = results[m].after;
    results[m].old_current = select(0u, 1u, ok && old.ready == 1u && old.revision == revision);
    results[m].new_current = select(0u, 1u, ok && current.ready == 1u && current.revision == revision);
}
