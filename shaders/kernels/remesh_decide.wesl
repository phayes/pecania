// One workgroup per mesh. See docs/uniform_remeshing.md for dispatch order.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import super::super::workgroup::remeshing::{Job, decide_round, ACTIVE, RESOURCE};
import super::super::workgroup::remesh_trial::Trial;
import super::super::workgroup::remesh_motion::Evaluation;

@group(0) @binding(0) var<storage,read> trials: array<Trial>;
@group(0) @binding(1) var<storage,read> results: array<Evaluation>;
@group(0) @binding(2) var<storage,read_write> jobs: array<Job>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn remesh_decide(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if ctx.index != 0u || m >= arrayLength(&jobs) || jobs[m].status != ACTIVE { return; }
    if m >= arrayLength(&trials) || m >= arrayLength(&results) {
        jobs[m].status = RESOURCE;
        return;
    }
    jobs[m] = decide_round(jobs[m],trials[m],results[m]);
}
