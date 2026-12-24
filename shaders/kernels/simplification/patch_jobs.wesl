//! Divide the triangle goal among patches and combine their reports into one mesh report.
//! Bind one `PatchStep` per dispatch. Follow the order and dispatch sizes in
//! `simplification::patches`.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::simplification::patches::{PatchStep, plan_patches_step};
import package::simplification::simplify::{SimplifyJob, SimplifyReport};

@group(0) @binding(0) var<uniform> step: PatchStep;
@group(0) @binding(1) var<storage,read_write> state: array<u32>;
@group(0) @binding(2) var<storage,read_write> jobs: array<SimplifyJob>;
@group(0) @binding(3) var<storage,read> reports: array<SimplifyReport>;
@group(0) @binding(4) var<storage,read_write> result: array<SimplifyReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn simplify_patch_jobs(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u,
                       @builtin(num_workgroups) groups: vec3u) {
    plan_patches_step(step, &state, &jobs, &reports, &result, group, groups, ctx);
}
