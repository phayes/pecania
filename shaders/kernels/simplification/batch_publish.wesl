//! Pack surviving triangles into the start of each input range and write one report per job.
//! Follow the order in `simplification::batch` and bind a `BatchStep` for each dispatch.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::dispatch::linear_invocation_index;
import package::simplification::batch::{BatchJob, publish_batch_step};
import package::simplification::internal::batch_tables::BatchStep;
import package::simplification::simplify::SimplifyReport;

@group(0) @binding(0) var<uniform> step: BatchStep;
@group(0) @binding(1) var<storage,read> jobs: array<BatchJob>;
@group(0) @binding(2) var<storage,read_write> indices: array<u32>;
@group(0) @binding(3) var<storage,read_write> corners: array<u32>;
@group(0) @binding(4) var<storage,read_write> words: array<u32>;
@group(0) @binding(5) var<storage,read_write> atoms: array<atomic<u32>>;
@group(0) @binding(6) var<storage,read_write> reports: array<SimplifyReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn simplify_batch_publish(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u,
                          @builtin(num_workgroups) groups: vec3u) {
    let item = linear_invocation_index(group, groups, ctx.index, WORKGROUP_SIZE);
    publish_batch_step(step, &jobs, &indices, &corners, &words, &atoms, &reports, item);
}
