// Independent WESL consumer. The application owns every binding,
// the diagnostic dispatch and the number of edit rounds.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import pecania::workgroup::layout::{INVALID, mesh_desc_checked_rows, edge_rows_fit};
import pecania::workgroup::collapse::{collapse_offer, COLLAPSE_ALLOWED};
import pecania::workgroup::endpoint::endpoint_cost;
import pecania::workgroup::validate::ValidationReport;
import pecania::workgroup::simplify::{
    Face, Vertex, Job, BAD_INPUT, simplification_allowed,
    simplification, concurrent, simplification_words,
    start_simplification, simplify_one, simplify_batch,
};

@group(0) @binding(0) var<storage,read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage,read_write> claims: array<atomic<u32>>;
@group(0) @binding(2) var<storage,read> points: array<vec4f>;
@group(0) @binding(3) var<storage,read_write> faces: array<Face>;
@group(0) @binding(4) var<storage,read_write> vertices: array<Vertex>;
@group(0) @binding(5) var<storage,read_write> jobs: array<Job>;
@group(0) @binding(6) var<storage,read> checks: array<ValidationReport>;
@group(0) @binding(7) var<storage,read_write> history: array<vec4u>;
@group(0) @binding(8) var<storage,read_write> scratch: array<u32>;
@group(0) @binding(9) var<storage,read> pins: array<u32>;
// Bind the pin buffer for writing only in the application policy pass.
@group(0) @binding(10) var<storage,read_write> marks: array<u32>;

// One dispatch on the first terrain mesh. Keep the whole y = 2 contour
// in place and aim to remove half the faces, up to 12 edits. The host
// chooses the parallelism and allocates the workspace.
@compute @workgroup_size(WORKGROUP_SIZE)
fn mark_contour(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    // Only the host can assert the point rows are current by supplying
    // an unused slot. A replay leaves the completed request intact.
    let fresh = jobs[m].status == 0u;
    storageBarrier();
    if !fresh { return; }
    let checked = mesh_desc_checked_rows(&mesh, m);
    if !checked.ok { return; }
    let d = checked.desc;
    for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
        let row = d.vertex_base + v;
        marks[row] = u32(points[row].y == 2.0);
    }
    if ctx.index == 0u {
        let request = simplification(d.face_count / 2u, 12u, 0.0, d.revision);
        let cap = jobs[m].cap;
        let base = jobs[m].base;
        jobs[m] = concurrent(request, base, simplification_words(d), cap);
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn initialize(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if group.x >= arrayLength(&checks) { return; }
    start_simplification(&mesh, &points, &pins, &faces, &vertices, &jobs,
        checks[group.x], arrayLength(&history), group.x, ctx);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn step(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    simplify_one(&mesh, &claims, &faces, &vertices, &jobs, &history, group.x, ctx);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn step_batch(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    simplify_batch(&mesh, &claims, &faces, &vertices, &jobs, &history, &scratch, group.x, ctx);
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
                if simplification_allowed(&mesh, &vertices, d, q) {
                    let cost = endpoint_cost(vertices[d.vertex_base+q.kept].q,
                                             vertices[d.vertex_base+q.removed].q, job.weight);
                    if cost.valid { row[2u + side] = bitcast<u32>(cost.value) & 0x7fffffffu; }
                }
            }
        }
        history[d.edge_base + e] = row;
    }
}
