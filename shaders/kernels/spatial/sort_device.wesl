//! Sort a large mesh's triangle boxes so nearby triangles tend to be neighbors.
//! After gathering, bind the node buffer as `words` and supply one `SortSurfaceStep`
//! per dispatch. Follow `spatial::prepare::sort_surface_step` for dispatch order,
//! workgroup counts, buffer ranges and scratch sizes.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::spatial::prepared::PreparedDesc;
import package::spatial::prepare::{SortSurfaceStep, sort_surface_step};
import nibe_gpu::spatial::bvh_build::BvhItem;

@group(0) @binding(0) var<uniform> step: SortSurfaceStep;
@group(0) @binding(1) var<storage,read_write> items: array<BvhItem>;
@group(0) @binding(2) var<storage,read_write> words: array<u32>;
@group(0) @binding(3) var<storage,read_write> sorted: array<BvhItem>;
@group(0) @binding(4) var<storage,read_write> descs: array<PreparedDesc>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_sort_device(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u,
                        @builtin(num_workgroups) groups: vec3u) {
    sort_surface_step(step,&items,&words,&sorted,&descs,group,groups,ctx);
}
