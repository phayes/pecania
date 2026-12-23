//! Count vertices, edges, faces and boundary edges for each mesh.
//! Compile with `mesh_read_only` on. Dispatch one workgroup per mesh.
//! Check topology separately after import or untrusted writes.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::mesh::summary::{SummaryReport, summarize_mesh};

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> reports: array<SummaryReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn summarize(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if group.x >= arrayLength(&reports) { return; }
    let report = summarize_mesh(&mesh, group.x, ctx);
    if ctx.index == 0u { reports[group.x] = report; }
}
