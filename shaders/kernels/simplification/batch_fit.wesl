//! Adjust the remaining vertex positions to better match the input surface after merging.
//! Follow the order in `simplification::batch` and bind a `BatchStep` for each dispatch.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::dispatch::linear_invocation_index;
import package::simplification::internal::batch_tables::BatchStep;
import package::simplification::internal::batch_fit::fit_batch_step;

@group(0) @binding(0) var<uniform> step: BatchStep;
@group(0) @binding(1) var<storage,read_write> corners: array<u32>;
@group(0) @binding(2) var<storage,read_write> words: array<u32>;
@group(0) @binding(3) var<storage,read_write> atoms: array<atomic<u32>>;
// Start with the input positions. The shader updates only vertices that move.
@group(0) @binding(4) var<storage,read_write> fitted: array<vec4f>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn simplify_batch_fit(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u,
                     @builtin(num_workgroups) groups: vec3u) {
    let item = linear_invocation_index(group, groups, ctx.index, WORKGROUP_SIZE);
    fit_batch_step(step, &corners, &words, &atoms, &fitted, item);
}
