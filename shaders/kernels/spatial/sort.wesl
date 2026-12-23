//! Group nearby triangle boxes in `sorted` for the search tree.
//! Dispatch one workgroup per mesh after gathering and before planning.
//! Bind the node buffer as `words` for temporary storage. Allow four free
//! scratch words per lane. See [prepared geometry](../../../docs/prepared_geometry.md).
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::spatial::prepared::PreparedDesc;
import package::spatial::prepare::sort_surface;
import nibe_gpu::spatial::bvh_build::BvhItem;

@group(0) @binding(0) var<storage,read_write> items: array<BvhItem>;
@group(0) @binding(1) var<storage,read_write> words: array<u32>;
@group(0) @binding(2) var<storage,read_write> sorted: array<BvhItem>;
@group(0) @binding(3) var<storage,read_write> descs: array<PreparedDesc>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_sort(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    sort_surface(group.x,&items,&words,&sorted,&descs,ctx);
}
