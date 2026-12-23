//! Build vertex, edge and face connectivity from indexed triangles.
//! Group x indexes both counts and reports. Each output mesh must be empty.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::mesh::build::{BuildState, BuildReport, BUILD_INPUT, build_mesh};

@group(0) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> claims: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> edits: array<u32>;
@group(0) @binding(3) var<storage, read> counts: array<vec2u>;
@group(0) @binding(4) var<storage, read> triangles: array<u32>;
@group(0) @binding(5) var<storage, read_write> reports: array<BuildReport>;
var<workgroup> state: BuildState;

@compute @workgroup_size(WORKGROUP_SIZE)
fn build(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if m >= arrayLength(&reports) { return; }
    var report: BuildReport;
    report.status = BUILD_INPUT;
    if m < arrayLength(&counts) {
        report = build_mesh(&mesh, m, &triangles, counts[m], &claims, &edits, &state, ctx);
    }
    if ctx.index == 0u { reports[m] = report; }
}
