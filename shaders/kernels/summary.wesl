// Compile with mesh_read_only on. Dispatch one workgroup per mesh.
// Check topology separately after import or untrusted writes.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
public import super::super::workgroup::summary::SummaryReport;
import super::super::workgroup::summary::summarize_mesh;

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> reports: array<SummaryReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn summarize(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if group.x >= arrayLength(&reports) { return; }
    let report = summarize_mesh(&mesh, group.x, ctx);
    if ctx.index == 0u { reports[group.x] = report; }
}
