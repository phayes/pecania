// Application-owned loop. Link with mesh_read_only and one free
// ordinary scratch word per lane. Dispatch one group per mesh. Keep
// all bindings stable except the alternating rows and their parity.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import pecania::workgroup::positions::VertexReport;
import pecania::workgroup::positions::begin_field;
import pecania::workgroup::smooth::laplacian;
import pecania::workgroup::layout::mesh_desc_checked_rows;
import pecania::workgroup::relax::{
    Goal, RelaxationReport, until, taubin, start_relaxation, advance_relaxation,
    finish_relaxation, relaxation_matches, CONVERGED,
};

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read> source: array<vec4f>;
@group(0) @binding(2) var<storage, read> reports: array<VertexReport>;
@group(0) @binding(3) var<storage, read_write> output: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> destination: array<VertexReport>;
@group(0) @binding(5) var<storage, read_write> progress: array<RelaxationReport>;
@group(0) @binding(6) var<storage, read> locks: array<u32>;
@group(0) @binding(7) var<storage, read> parity: u32;
@group(0) @binding(8) var<storage, read> damping: array<f32>;
@group(0) @binding(9) var<storage, read_write> draw: array<u32>;

@group(0) @binding(10) var<storage, read> pairs: array<u32>;

const TOLERANCE = 0.0625;
const STEPS = 3u;

// Bind the original positions and reports, with the even buffer as output.
@compute @workgroup_size(WORKGROUP_SIZE)
fn start(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let step = begin_field(&mesh, group.x, &source, &reports, &output, &destination);
    start_relaxation(step, &source, &output, &destination, until(laplacian(0.5), TOLERANCE, STEPS), &progress, ctx);
}

// Record STEPS + 1 dispatches, alternating even -> odd and odd -> even.
@compute @workgroup_size(WORKGROUP_SIZE)
fn half_step(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    advance_relaxation(&mesh, group.x, &source, &output, &locks,
        until(laplacian(0.5), TOLERANCE, STEPS), 4u, parity, &progress, ctx);
}

// Or choose damping per mesh. Missing parameters refuse just that mesh.
fn damped(m: u32) -> Goal {
    var factor = -1.0;
    if m < arrayLength(&damping) { factor = damping[m]; }
    return until(laplacian(factor), TOLERANCE, STEPS);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn start_per_mesh(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let step = begin_field(&mesh, group.x, &source, &reports, &output, &destination);
    start_relaxation(step, &source, &output, &destination, damped(group.x), &progress, ctx);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn per_mesh(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    advance_relaxation(&mesh, group.x, &source, &output, &locks,
        damped(group.x), 4u, parity, &progress, ctx);
}

// Choose complete pairs per mesh. Record two advances per pair up
// to the largest requested count. Reject missing or overflowing counts.
fn paired(m: u32) -> Goal {
    if m >= arrayLength(&pairs) { return taubin(0xffffffffu); }
    return taubin(pairs[m]);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn start_pairs(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let step = begin_field(&mesh, group.x, &source, &reports, &output, &destination);
    start_relaxation(step, &source, &output, &destination, paired(group.x), &progress, ctx);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn paired_step(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    advance_relaxation(&mesh, group.x, &source, &output, &locks,
        paired(group.x), 4u, parity, &progress, ctx);
}

// Bind odd as source and even as output. The next pass only needs even.
@compute @workgroup_size(WORKGROUP_SIZE)
fn finish(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    finish_relaxation(&mesh, group.x, &source, &output, &progress, &destination, ctx);
}

// An application can require convergence before displaying a mesh.
@compute @workgroup_size(WORKGROUP_SIZE)
fn check_draw(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if ctx.index != 0u || m >= arrayLength(&draw) { return; }
    draw[m] = 0u;
    let checked = mesh_desc_checked_rows(&mesh, m);
    if !checked.ok || m >= arrayLength(&destination) || m >= arrayLength(&progress) { return; }
    let r = progress[m];
    draw[m] = u32(r.reason == CONVERGED && relaxation_matches(checked.desc, destination[m], r));
}
