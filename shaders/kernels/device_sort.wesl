//! Run one step of a device-wide radix sort of indices by key.

import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::device::sort::{SortStep, radix_sort_indices};

@group(0) @binding(0) var<uniform> step: SortStep;
@group(0) @binding(1) var<storage, read> keys: array<u32>;
@group(0) @binding(2) var<storage, read_write> indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> workspace: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn sort_indices(ctx: WorkgroupContext, @builtin(workgroup_id) id: vec3u,
                @builtin(num_workgroups) grid: vec3u) {
    radix_sort_indices(step, &keys, &indices, &workspace, id, grid, ctx);
}
