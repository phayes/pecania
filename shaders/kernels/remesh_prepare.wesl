// One workgroup per mesh. See docs/uniform_remeshing.md for dispatch order.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import super::super::workgroup::remeshing::{Job, prepare_round};
import super::super::workgroup::remesh_trial::Trial;

@group(0) @binding(0) var<storage,read> mesh: array<u32>;
@group(0) @binding(1) var<storage,read> points: array<vec4f>;
@group(0) @binding(2) var<storage,read> ids: array<u32>;
@group(0) @binding(3) var<storage,read_write> pins: array<u32>;
@group(0) @binding(4) var<storage,read_write> segments: array<u32>;
@group(0) @binding(5) var<storage,read> charts: array<u32>;
@group(0) @binding(6) var<storage,read_write> jobs: array<Job>;
@group(0) @binding(7) var<storage,read_write> trials: array<Trial>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn remesh_prepare(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    prepare_round(&mesh,group.x,&points,&ids,&pins,&segments,&charts,&jobs,&trials,ctx);
}
