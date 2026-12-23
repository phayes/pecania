//! Update the bounding boxes in a large mesh's search tree and mark it ready.
//! After planning, bind `sorted` as `items`. Dispatch one `TreeStep` per level
//! in ascending order with at least one lane per reserved triangle, then
//! `FIT_FINISH` with one workgroup. See `spatial::prepare::fit_surface_step`.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::spatial::prepared::PreparedDesc;
import package::spatial::prepare::{TreeStep, fit_surface_step};
import nibe_gpu::spatial::bvh_build::{BvhItem, BvhBranch};
import nibe_gpu::spatial::bvh::BvhNode;

@group(0) @binding(0) var<uniform> step: TreeStep;
@group(0) @binding(1) var<storage,read> items: array<BvhItem>;
@group(0) @binding(2) var<storage,read> branches: array<BvhBranch>;
@group(0) @binding(3) var<storage,read_write> nodes: array<BvhNode>;
@group(0) @binding(4) var<storage,read_write> descs: array<PreparedDesc>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_fit_device(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u,
                       @builtin(num_workgroups) groups: vec3u) {
    fit_surface_step(step,&items,&branches,&nodes,&descs,group,groups,ctx);
}
