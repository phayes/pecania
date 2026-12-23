//! Build the branches of a large mesh's search tree from sorted triangle boxes.
//! After sorting, bind `sorted` as `items` and dispatch once with at least one
//! lane per reserved triangle. See `spatial::prepare::plan_surface_step`.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::spatial::prepared::PreparedDesc;
import package::spatial::prepare::{TreeStep, plan_surface_step};
import nibe_gpu::spatial::bvh_build::{BvhItem, BvhBranch};

@group(0) @binding(0) var<uniform> step: TreeStep;
@group(0) @binding(1) var<storage,read> items: array<BvhItem>;
@group(0) @binding(2) var<storage,read_write> branches: array<BvhBranch>;
@group(0) @binding(3) var<storage,read> descs: array<PreparedDesc>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_plan_device(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u,
                        @builtin(num_workgroups) groups: vec3u) {
    plan_surface_step(step,&items,&branches,&descs,group,groups,ctx);
}
