//! Convert counts to starting offsets in place. Use the workgroup counts from the scan plan.
//! Follow the order in `simplification::batch` and bind a `BatchStep` for each dispatch.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::simplification::batch::scan_batch_step;
import package::simplification::internal::batch_tables::BatchStep;

@group(0) @binding(0) var<uniform> step: BatchStep;
@group(0) @binding(1) var<storage,read_write> atoms: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn simplify_batch_scan(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u,
                       @builtin(num_workgroups) groups: vec3u) {
    scan_batch_step(step, &atoms, group, groups, ctx);
}
