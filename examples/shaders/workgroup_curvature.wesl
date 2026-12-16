// Link with mesh_read_only. Each group uses two ordinary scratch words
// per lane. The application can spend its eighth storage slot on a
// limit or on a motion mask by choosing the limit in the shader.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import pecania::workgroup::positions::{POSITIONS_READY, VERTEX_REFUSED};
import pecania::workgroup::layout::{mesh_desc_checked_rows, attribute_rows_fit};
import pecania::workgroup::curvature::{CURVATURE_INTERIOR, curvature_matches};
import pecania::workgroup::positions::VertexReport;
import pecania::workgroup::curvature::{CotangentWeight, VertexCurvature, CurvatureReport, measure_curvature};

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read> source: array<vec4f>;
@group(0) @binding(2) var<storage, read> positions: array<VertexReport>;
@group(0) @binding(3) var<storage, read> limit: u32;
@group(0) @binding(4) var<storage, read_write> corners: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> weights: array<CotangentWeight>;
@group(0) @binding(6) var<storage, read_write> values: array<VertexCurvature>;
@group(0) @binding(7) var<storage, read_write> reports: array<CurvatureReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn curvature(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if m >= arrayLength(&reports) { return; }
    let r = measure_curvature(&mesh, m, &source, &positions, limit, &corners, &weights, &values, ctx);
    if ctx.index == 0u { reports[m] = r; }
}

@group(0) @binding(8) var<storage, read_write> mask: array<u32>;

// Freeze boundaries, unusable vertices and vertices with at least a
// quarter radian of absolute integrated angle defect. Bind the mask
// as motion locks only after success. Rerun before using a new shape.
@compute @workgroup_size(WORKGROUP_SIZE)
fn lock_bends(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if m >= arrayLength(&reports) { return; }
    let checked = mesh_desc_checked_rows(&mesh, m);
    let d = checked.desc;
    let fits = checked.ok && attribute_rows_fit(d.vertex_base, d.vertex_count, arrayLength(&mask));
    var r = measure_curvature(&mesh, m, &source, &positions, 0xffffffffu, &corners, &weights, &values, ctx);
    if !fits {
        r = CurvatureReport(VertexReport(VERTEX_REFUSED, 0u, 0u, 0u, 0u, 0u), 0u, 0u, 0u, 0u);
    }
    if fits {
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            let i = d.vertex_base + v;
            var locked = true;
            if r.source.status == POSITIONS_READY {
                let row = values[i];
                locked = row.kind != CURVATURE_INTERIOR || abs(row.defect) >= 0.25;
            }
            mask[i] = u32(locked);
        }
    }
    storageBarrier();
    if ctx.index == 0u { reports[m] = r; }
}

// A later pass checks live stamps. Here mask is a separate per-mesh output.
@compute @workgroup_size(WORKGROUP_SIZE)
fn check_current(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if ctx.index != 0u || m >= arrayLength(&mask) { return; }
    let checked = mesh_desc_checked_rows(&mesh, m);
    mask[m] = u32(checked.ok && m < arrayLength(&positions) && m < arrayLength(&reports)
        && curvature_matches(checked.desc, positions[m], reports[m]));
}
