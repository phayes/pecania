// Link with mesh_read_only. Dispatch one workgroup per mesh along x and
// provide one result per mesh. Use a validated layout and topology.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import mopmesh::workgroup::summary::{SummaryReport, summarize_mesh};

@group(0) @binding(0) var<storage, read_write> results: array<SummaryReport>;
@group(0) @binding(1) var<storage, read> mesh: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn count(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if group.x >= arrayLength(&results) { return; }
    let summary = summarize_mesh(&mesh, group.x, ctx);
    if ctx.index == WORKGROUP_SIZE - 1u {
        results[group.x] = summary;
    }
}
