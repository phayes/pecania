// Link with mesh_read_only. Dispatch one linear workgroup per mesh.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import super::super::workgroup::relax::{Goal, RelaxationReport, advance_relaxation};

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read> current: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> trial: array<vec4f>;
@group(0) @binding(3) var<storage, read> locks: array<u32>;
struct Params {
    goal: Goal,
    factor: f32,
    limit: u32,
    parity: u32,
}
@group(0) @binding(4) var<storage, read> params: Params;
@group(0) @binding(5) var<storage, read_write> progress: array<RelaxationReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn advance(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    advance_relaxation(&mesh, group.x, &current, &trial, &locks, params.factor,
        params.limit, params.goal, params.parity, &progress, ctx);
}
