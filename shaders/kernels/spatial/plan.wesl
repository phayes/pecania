//! Build the branching structure of the bounding volume hierarchy.
//! One workgroup per mesh. See [prepared geometry](../../../docs/prepared_geometry.md).
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::spatial::prepared::PreparedDesc;
import package::spatial::prepare::plan_surface;
import nibe_gpu::spatial::bvh_build::{BvhItem, BvhBranch};

@group(0) @binding(0) var<storage,read> items: array<BvhItem>;
@group(0) @binding(1) var<storage,read_write> branches: array<BvhBranch>;
@group(0) @binding(2) var<storage,read_write> descs: array<PreparedDesc>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_plan(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    plan_surface(group.x,&items,&branches,&descs,ctx);
}
