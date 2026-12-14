// One group per mesh with two ordinary scratch words per lane.
// Link with mesh_read_only. The application chooses the admission rule.
import workgroup::context::WORKGROUP_SIZE;
import pecania::workgroup::inspection::{inspection_current, total_genus, INSPECTION_READY};
import pecania::workgroup::layout::{INVALID, mesh_desc_checked_rows};
import workgroup::context::WorkgroupContext;
import pecania::workgroup::boundary::BoundaryLink;
import pecania::workgroup::validate::{ValidationState, ValidationRules};
import pecania::workgroup::inspection::{InspectionReport, inspect_topology};

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> claims: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> links: array<BoundaryLink>;
@group(0) @binding(3) var<storage, read_write> temp_links: array<BoundaryLink>;
@group(0) @binding(4) var<storage, read_write> labels: array<u32>;
@group(0) @binding(5) var<storage, read_write> temp_labels: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> reports: array<InspectionReport>;
var<workgroup> state: ValidationState;

@group(0) @binding(7) var<storage, read_write> result: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn inspect(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if group.x >= arrayLength(&reports) { return; }
    let r = inspect_topology(&mesh, group.x, &claims, &state, ValidationRules(true),
                             &links, &temp_links, &labels, &temp_labels, ctx);
    if ctx.index == 0u { reports[group.x] = r; }
}

// Require the topology of one sphere with no stray vertices. Reject
// opposite-winding duplicates. Geometry needs its own checks.
@compute @workgroup_size(WORKGROUP_SIZE)
fn select_spheres(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if m >= arrayLength(&reports) || m >= arrayLength(&result) { return; }
    let r = inspect_topology(&mesh, m, &claims, &state, ValidationRules(false),
                             &links, &temp_links, &labels, &temp_labels, ctx);
    if ctx.index == 0u {
        reports[m] = r;
        result[m] = u32(r.status == INSPECTION_READY && r.components == 1u
            && r.boundary_loops == 0u && r.counts.isolated == 0u && total_genus(r) == 0u);
    }
}

// Alternatively, use a fresh output binding to export handle counts
// from a previous inspection. Unavailable measurements stay INVALID.
@compute @workgroup_size(WORKGROUP_SIZE)
fn read_genus(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if ctx.index != 0u || m >= arrayLength(&result) { return; }
    let checked = mesh_desc_checked_rows(&mesh, m);
    result[m] = INVALID;
    if checked.ok && m < arrayLength(&reports) && inspection_current(checked.desc, reports[m]) {
        result[m] = total_genus(reports[m]);
    }
}

// Recheck the sphere decision with its original report in a later pass.
@compute @workgroup_size(WORKGROUP_SIZE)
fn check_current(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if ctx.index != 0u || m >= arrayLength(&result) { return; }
    let checked = mesh_desc_checked_rows(&mesh, m);
    if !checked.ok || m >= arrayLength(&reports) || !inspection_current(checked.desc, reports[m]) {
        result[m] = 0u;
    }
}
