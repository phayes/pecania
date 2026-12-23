//! Initialize iterative smoothing from the current vertex positions.
//! Link with `mesh_read_only`. Dispatch one linear workgroup per mesh.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::mesh::positions::{VertexReport, POSITIONS_READY, VERTEX_STALE_FEATURES};
import package::mesh::positions::begin_field;
import package::surface::analysis::{AnalysisReport, frozen_locks_ready};
import package::surface::relax::{Goal, RelaxationReport, start_relaxation};

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read> source: array<vec4f>;
@group(0) @binding(2) var<storage, read> reports: array<VertexReport>;
@group(0) @binding(3) var<storage, read_write> even: array<vec4f>;
struct Params {
    goal: Goal,
    frozen: u32,
}
@group(0) @binding(4) var<storage, read> params: Params;
@group(0) @binding(5) var<storage, read> analysis: array<AnalysisReport>;
@group(0) @binding(6) var<storage, read_write> out: array<VertexReport>;
@group(0) @binding(7) var<storage, read_write> progress: array<RelaxationReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn start(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    var step = begin_field(&mesh, m, &source, &reports, &even, &out);
    if params.frozen != 0u && step.status == POSITIONS_READY {
        if m >= arrayLength(&analysis) || !frozen_locks_ready(step.desc, analysis[m]) {
            step.status = VERTEX_STALE_FEATURES;
        }
    }
    start_relaxation(step, &source, &even, &out, params.goal, &progress, ctx);
}
