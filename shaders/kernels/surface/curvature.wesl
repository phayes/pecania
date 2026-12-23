//! Compute cotangent edge weights, vertex areas and curvature.
//! Link with `mesh_read_only`. Dispatch one linear workgroup per mesh.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::mesh::positions::VertexReport;
import package::surface::curvature::{CotangentWeight, VertexCurvature, CurvatureReport, measure_curvature};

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
