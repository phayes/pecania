//! Measure triangle quality and mark vertices on boundaries and creases.
//! Link with `mesh_read_only`. Dispatch one linear workgroup per mesh.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::mesh::positions::VertexReport;
import package::surface::analysis::{AnalysisReport, analyze_mesh};

struct Params {
    crease_cos: f32,
    limit: u32,
}

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read> source: array<vec4f>;
@group(0) @binding(2) var<storage, read> positions: array<VertexReport>;
@group(0) @binding(3) var<storage, read> locks: array<u32>;
@group(0) @binding(4) var<storage, read> params: Params;
@group(0) @binding(5) var<storage, read_write> faces: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> marks: array<u32>;
@group(0) @binding(7) var<storage, read_write> reports: array<AnalysisReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn analyze(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    analyze_mesh(&mesh, group.x, &source, &positions, &locks, params.crease_cos,
        params.limit, &faces, &marks, &reports, ctx);
}
