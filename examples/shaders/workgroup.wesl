// An application pipeline over consistently wound projected grid triangles.
// Dispatch one workgroup per mesh. Validate before each measurement.
// Results use dispatch IDs, so even a refused descriptor gets a fresh slot.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import pecania::workgroup::validate::{ValidationReport, VALIDATION_OK};
import pecania::workgroup::layout::{
    MeshDesc, mesh_desc_checked_rows, vertex_rows_fit, edge_rows_fit, face_rows_fit, corner_rows_fit,
};
import pecania::workgroup::summary::{SUMMARY_READY, SummaryReport, summarize_mesh};
import pecania::workgroup::grid::delaunay_grid;
import pecania::workgroup::policy::{FlipProtection, flip_allowed};
import pecania::workgroup::flip::{
    Quad, FlipState, FlipReport, FlipDelta, FlipCorners, flip_begin_at, flip_offer, flip_request,
    flip_select, flip_selected, flip_apply_one, flip_end, flip_rows, flip_corners,
};

struct Result {
    before: SummaryReport,
    after: SummaryReport,
    edit: FlipReport,
    old_current: u32,
    new_current: u32,
    short_attributes: u32,
}

// Three independent domains share one binding sized to the longest.
// Address individual fields. Different meshes can own different columns
// at the same index. Never read or assign the entire struct in the shader.
struct Attributes {
    // Immutable lock bits.
    vertex: u32,
    edge: u32,
    face: u32,
    chart: u32, // per face, distinct charts may have identical UV values
    // Dirty rows store the responsible local diagonal ID plus one.
    // Only one vertex-disjoint set can be represented at a time.
    vertex_owner: u32,
    edge_owner: u32,
    face_owner: u32,
    // On the changed diagonal, its previous endpoints.
    old_ends: array<u32, 2>,
    // On each changed face, absolute source slots in the old UV array.
    sources: array<u32, 3>,
}

@group(0) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> claims: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> edits: array<u32>;
@group(0) @binding(3) var<storage, read> positions: array<vec2i>;
@group(0) @binding(4) var<storage, read_write> uv: array<vec2f>;
@group(0) @binding(5) var<storage, read> reports: array<ValidationReport>;
@group(0) @binding(6) var<storage, read_write> results: array<Result>;
@group(0) @binding(7) var<storage, read_write> attributes: array<Attributes>;

// A zero report means validation prevented a measurement. Overwrite
// even this slot so an old successful measurement cannot authorize edits.
fn measure_validated(m: u32, ctx: WorkgroupContext) -> SummaryReport {
    let valid = m < arrayLength(&reports) && reports[m].status == VALIDATION_OK;
    if broadcast_u32(select(0u, 1u, valid), 0u, ctx) == 0u {
        return SummaryReport();
    }
    return summarize_mesh(&mesh, m, ctx);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn measure_before(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if group.x >= arrayLength(&results) { return; }
    let value = measure_validated(group.x, ctx);
    if ctx.index == 0u {
        results[group.x].before = value;
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn measure_after(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if group.x >= arrayLength(&results) { return; }
    let value = measure_validated(group.x, ctx);
    if ctx.index == 0u {
        results[group.x].after = value;
    }
}

// Ask for exact projected Delaunay flips. A convex tie is resolved
// by coordinates. Label locks and attribute seams take priority.
fn wants_flip(desc: MeshDesc, q: Quad) -> bool {
    let a = positions[desc.vertex_base + q.a];
    let b = positions[desc.vertex_base + q.b];
    let c = positions[desc.vertex_base + q.c];
    let d = positions[desc.vertex_base + q.d];
    if !delaunay_grid(a, b, c, d).wanted {
        return false;
    }
    let src = flip_corners(desc, q);
    let rows = flip_rows(desc, q);
    let v = rows.vertices;
    let f = rows.faces;
    let seam = attributes[f.x].chart != attributes[f.y].chart ||
        any(uv[src.a.x] != uv[src.a.y]) || any(uv[src.b.x] != uv[src.b.y]);
    return flip_allowed(FlipProtection(
        attributes[rows.diagonal].edge != 0u,
        vec4(attributes[v.x].vertex, attributes[v.y].vertex, attributes[v.z].vertex, attributes[v.w].vertex) != vec4u(),
        vec2(attributes[f.x].face, attributes[f.y].face) != vec2u(),
        seam,
    ));
}

fn bindings_fit(d: MeshDesc) -> bool {
    let n = arrayLength(&attributes);
    return vertex_rows_fit(d, min(n, arrayLength(&positions))) && edge_rows_fit(d, n) &&
        face_rows_fit(d, n) && corner_rows_fit(d, arrayLength(&uv));
}

// Start a fresh record for every live row, even if no flip wins.
fn clear_changes(d: MeshDesc, ctx: WorkgroupContext) {
    for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
        attributes[d.vertex_base + v].vertex_owner = 0u;
    }
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        attributes[d.edge_base + e].edge_owner = 0u;
        attributes[d.edge_base + e].old_ends = array(0u, 0u);
    }
    for (var f = ctx.index; f < d.face_count; f += WORKGROUP_SIZE) {
        attributes[d.face_base + f].face_owner = 0u;
        attributes[d.face_base + f].sources = array(0u, 0u, 0u);
    }
    storageBarrier();
}

// An edge cache depends on both incident triangles. All four outer
// edges need a refresh even though their endpoints stay fixed.
fn record_change(d: MeshDesc, change: FlipDelta, src: FlipCorners) {
    let owner = change.edge + 1u;
    let vertices = d.vertex_base + vec4(change.old_ends, change.new_ends);
    for (var i = 0u; i < 4u; i++) {
        attributes[vertices[i]].vertex_owner = owner;
        attributes[d.edge_base + change.outer_edges[i]].edge_owner = owner;
    }
    let diagonal = d.edge_base + change.edge;
    attributes[diagonal].edge_owner = owner;
    attributes[diagonal].old_ends = array(change.old_ends.x, change.old_ends.y);
    let faces = d.face_base + change.faces;
    attributes[faces.x].face_owner = owner;
    attributes[faces.y].face_owner = owner;
    attributes[faces.x].sources = array(src.first.x, src.first.y, src.first.z);
    attributes[faces.y].sources = array(src.second.x, src.second.y, src.second.z);
}

var<workgroup> state: FlipState;

@compute @workgroup_size(WORKGROUP_SIZE)
fn edit(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if m >= arrayLength(&results) { return; }
    let before = results[m].before;
    let ok = m < arrayLength(&reports) && reports[m].status == VALIDATION_OK && before.status == SUMMARY_READY;
    // Topology stays fixed from validation through binding checks
    // and flip_begin_at, which also checks scratch and revision.
    let checked = mesh_desc_checked_rows(&mesh, m);
    let short = ok && checked.ok && !bindings_fit(checked.desc);
    if ctx.index == 0u { results[m].short_attributes = u32(short); }
    if broadcast_u32(u32(ok && checked.ok && !short), 0u, ctx) == 0u {
        if ctx.index == 0u {
            results[m].edit = FlipReport();
        }
        return;
    }

    let batch = flip_begin_at(&mesh, &claims, &edits, m, before.revision, &state, ctx);
    let desc = batch.desc;
    clear_changes(desc, ctx);
    for (var e = ctx.index; e < desc.edge_count; e += WORKGROUP_SIZE) {
        let q = flip_offer(&mesh, batch, e);
        flip_request(&edits, batch, q, q.ok && wants_flip(desc, q), &state);
    }
    let count = flip_select(&mesh, &claims, &edits, batch, &state, ctx);
    for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
        let q = flip_selected(&mesh, &edits, batch, i);
        if !q.ok { continue; }
        // Snapshot all six sources before overwriting either destination.
        let src = flip_corners(desc, q);
        let first = array(uv[src.first.x], uv[src.first.y], uv[src.first.z]);
        let second = array(uv[src.second.x], uv[src.second.y], uv[src.second.z]);
        let delta = flip_apply_one(&mesh, &edits, batch, q);
        record_change(desc, delta, src);
        let base = 3u * (desc.face_base + delta.faces);
        for (var k = 0u; k < 3u; k++) {
            uv[base.x + k] = first[k];
            uv[base.y + k] = second[k];
        }
    }
    let result = flip_end(&mesh, &edits, batch, &state, ctx);
    if ctx.index == 0u {
        results[m].edit = result;
    }
}

// Counts are unchanged by a flip. A cache keyed only by counts would
// miss the change in connectivity. Check the revision on the GPU.
@compute @workgroup_size(1)
fn consume(@builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if m >= arrayLength(&results) { return; }
    let checked = mesh_desc_checked_rows(&mesh, m);
    let ok = checked.ok && m < arrayLength(&reports) && reports[m].status == VALIDATION_OK;
    let revision = checked.desc.revision;
    let old = results[m].before;
    let current = results[m].after;
    results[m].old_current = select(0u, 1u, ok && old.status == SUMMARY_READY && old.revision == revision);
    results[m].new_current = select(0u, 1u, ok && current.status == SUMMARY_READY && current.revision == revision);
}
