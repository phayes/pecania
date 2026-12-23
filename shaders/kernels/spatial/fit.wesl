//! Update the search tree's bounding boxes for queries.
//! After planning, dispatch one workgroup per mesh with the sorted items
//! and one free scratch word per lane. This dispatch fits all tree levels.
//! See [prepared geometry](../../../docs/prepared_geometry.md).
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::spatial::prepared::PreparedDesc;
import package::spatial::prepare::fit_surface;
import nibe_gpu::spatial::bvh_build::{BvhItem, BvhBranch};
import nibe_gpu::spatial::bvh::BvhNode;

@group(0) @binding(0) var<storage,read> items: array<BvhItem>;
@group(0) @binding(1) var<storage,read> branches: array<BvhBranch>;
@group(0) @binding(2) var<storage,read_write> nodes: array<BvhNode>;
@group(0) @binding(3) var<storage,read_write> descs: array<PreparedDesc>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_fit(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    fit_surface(group.x,&items,&branches,&nodes,&descs,ctx);
}
