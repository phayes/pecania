//! Write each job's simplified indices back to its input range. Dispatch one workgroup
//! per job.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::simplification::simplify::{SimplifyJob, SimplifyReport, finish_simplify};

@group(0) @binding(0) var<storage,read> jobs: array<SimplifyJob>;
@group(0) @binding(1) var<storage,read_write> indices: array<u32>;
@group(0) @binding(2) var<storage,read_write> words: array<u32>;
@group(0) @binding(3) var<storage,read_write> reports: array<SimplifyReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn simplify_finish(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    finish_simplify(&jobs, &indices, &words, &reports, group.x, ctx);
}
