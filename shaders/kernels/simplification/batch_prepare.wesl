//! Check each job and group vertices that share a position. Clear `atoms` before the first
//! action.
//! Follow the order in `simplification::batch` and bind a `BatchStep` for each dispatch.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::dispatch::linear_invocation_index;
import package::simplification::batch::{BatchJob, prepare_batch_step};
import package::simplification::internal::batch_tables::BatchStep;

@group(0) @binding(0) var<uniform> step: BatchStep;
@group(0) @binding(1) var<storage,read> jobs: array<BatchJob>;
@group(0) @binding(2) var<storage,read> points: array<vec4f>;
@group(0) @binding(3) var<storage,read> tags: array<vec2u>;
// Pack components consecutively per vertex. With no attributes, a placeholder buffer suffices.
@group(0) @binding(4) var<storage,read> values: array<f32>;
@group(0) @binding(5) var<storage,read> indices: array<u32>;
@group(0) @binding(6) var<storage,read_write> corners: array<u32>;
@group(0) @binding(7) var<storage,read_write> words: array<u32>;
@group(0) @binding(8) var<storage,read_write> atoms: array<atomic<u32>>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn simplify_batch_prepare(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u,
                          @builtin(num_workgroups) groups: vec3u) {
    let item = linear_invocation_index(group, groups, ctx.index, WORKGROUP_SIZE);
    prepare_batch_step(step, &jobs, &points, &tags, &values, &indices, &corners, &words, &atoms, item);
}
