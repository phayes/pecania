//! Try another round of vertex merges for each active job. Dispatch one
//! workgroup per job.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::simplification::simplify::{SimplifyJob, SimplifyReport, advance_simplify};

@group(0) @binding(0) var<storage,read> jobs: array<SimplifyJob>;
@group(0) @binding(1) var<storage,read_write> words: array<u32>;
@group(0) @binding(2) var<storage,read_write> claims: array<atomic<u32>>;
@group(0) @binding(3) var<storage,read_write> reports: array<SimplifyReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn simplify_advance(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    advance_simplify(&jobs, &words, &claims, &reports, group.x, 1u, ctx);
}
