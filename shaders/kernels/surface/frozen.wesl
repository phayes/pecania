//! Smooth the mesh while holding previously marked features fixed.
//! Link with `mesh_read_only`. Dispatch one linear workgroup per mesh.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::mesh::positions::VertexReport;
import package::surface::smooth::Rule;
import package::surface::analysis::{AnalysisReport, smooth_frozen};

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read> source: array<vec4f>;
@group(0) @binding(2) var<storage, read> reports: array<VertexReport>;
@group(0) @binding(3) var<storage, read_write> output: array<vec4f>;
struct Params {
    rule: Rule,
    limit: u32,
}
@group(0) @binding(4) var<storage, read> params: Params;
@group(0) @binding(5) var<storage, read> marks: array<u32>;
@group(0) @binding(6) var<storage, read> analysis: array<AnalysisReport>;
@group(0) @binding(7) var<storage, read_write> results: array<VertexReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn relax_frozen(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    smooth_frozen(&mesh, group.x, &source, &reports, &output, &marks, &analysis,
        params.rule, params.limit, &results, ctx);
}
