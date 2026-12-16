// Application-owned bindings. Link with mesh_read_only, one group per
// mesh, and at least WORKGROUP_SIZE ordinary scratch words. Rebind
// source, destination and both report arrays between steps.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import pecania::workgroup::layout::mesh_desc_checked_rows;
import pecania::workgroup::positions::{
    VertexReport, POSITIONS_READY, normals_match, position_slot, mark_written,
};
import pecania::workgroup::positions::finish_positions;
import pecania::workgroup::smooth::{
    smooth_mesh, vertex_normals, laplacian, tangential, begin_step, smooth_vertex,
};

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read> source: array<vec4f>;
@group(0) @binding(2) var<storage, read> positions: array<VertexReport>;
@group(0) @binding(3) var<storage, read_write> destination: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> reports: array<VertexReport>;
@group(0) @binding(5) var<storage, read> limit: u32;
@group(0) @binding(6) var<storage, read> locked: array<u32>;
@group(0) @binding(7) var<storage, read_write> drawable: array<u32>;

@group(0) @binding(8) var<storage, read> field_id: u32;

// Only for new application-owned fields. Supply one distinct nonzero ID
// per buffer. Skip initialization when using Rust-managed fields.
@compute @workgroup_size(WORKGROUP_SIZE)
fn initialize(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if ctx.index == 0u && group.x < arrayLength(&reports) {
        reports[group.x] = position_slot(field_id);
    }
}

// After an external upload, bind its position reports as the output.
@compute @workgroup_size(WORKGROUP_SIZE)
fn publish(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if ctx.index == 0u {
        mark_written(&mesh, group.x, arrayLength(&source), &reports);
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn half_step(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    smooth_mesh(&mesh, group.x, &source, &positions, &destination, &locked,
        laplacian(0.5), limit, &reports, ctx);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn slide(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    smooth_mesh(&mesh, group.x, &source, &positions, &destination, &locked,
        tangential(0.5), limit, &reports, ctx);
}

// Preserve the direction of long steps and leave shorter motions unchanged.
fn capped(p: vec4f, next: vec4f) -> vec4f {
    let delta = next.xyz - p.xyz;
    let distance = length(delta);
    let cap = 1.0 / 16.0;
    if distance <= cap { return next; }
    return vec4f(p.xyz + delta * (cap / distance), p.w);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn capped_step(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let step = begin_step(&mesh, group.x, &source, &positions, &destination, &reports, &locked, laplacian(0.5));
    let d = step.vertices.desc;
    var failed = 0u;
    if step.vertices.status == POSITIONS_READY {
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            let row = smooth_vertex(&mesh, step, &source, &locked, v, limit);
            if !row.ok {
                failed += 1u;
                continue;
            }
            let i = d.vertex_base + v;
            destination[i] = capped(source[i], row.value);
        }
    }
    finish_positions(step.vertices, failed, &reports, ctx);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn refresh(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    vertex_normals(&mesh, group.x, &source, &positions, &destination, limit, &reports, ctx);
}

// Recheck both live versions before drawing. Only the four bindings
// used here are needed. Supply one slot per mesh in each array.
@compute @workgroup_size(WORKGROUP_SIZE)
fn check_draw(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if ctx.index != 0u { return; }
    let m = group.x;
    if m >= arrayLength(&drawable) { return; }
    if m >= arrayLength(&positions) || m >= arrayLength(&reports) {
        drawable[m] = 0u;
        return;
    }
    let checked = mesh_desc_checked_rows(&mesh, m);
    let ready = checked.ok && normals_match(checked.desc, positions[m], reports[m]);
    drawable[m] = select(0u, 1u, ready);
}
