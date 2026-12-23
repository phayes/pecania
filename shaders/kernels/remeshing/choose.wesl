//! Choose an edge to split, collapse or flip in the current trial.
//! One workgroup per mesh. See [uniform remeshing](../../../docs/uniform_remeshing.md) for dispatch order.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::remeshing::trial::{Trial, select_trial};

@group(0) @binding(0) var<storage,read> mesh: array<u32>;
@group(0) @binding(1) var<storage,read> points: array<vec4f>;
@group(0) @binding(2) var<storage,read> ids: array<u32>;
@group(0) @binding(3) var<storage,read> pins: array<u32>;
@group(0) @binding(4) var<storage,read> segments: array<u32>;
@group(0) @binding(5) var<storage,read_write> trials: array<Trial>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn remesh_choose(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    select_trial(&mesh,m,&points,&ids,&pins,&segments,&trials,ctx);
}
