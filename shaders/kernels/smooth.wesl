// Link with mesh_read_only. Dispatch one linear workgroup per mesh.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import super::super::workgroup::positions::VertexReport;
import super::super::workgroup::smooth::{Rule, smooth_mesh};

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read> source: array<vec4f>;
@group(0) @binding(2) var<storage, read> reports: array<VertexReport>;
@group(0) @binding(3) var<storage, read_write> output: array<vec4f>;
struct Params {
    rule: Rule,
    limit: u32,
}
@group(0) @binding(4) var<storage, read> params: Params;
@group(0) @binding(5) var<storage, read> locks: array<u32>;
@group(0) @binding(6) var<storage, read_write> results: array<VertexReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn relax(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    smooth_mesh(&mesh, group.x, &source, &reports, &output, &locks, params.rule,
        params.limit, &results, ctx);
}
