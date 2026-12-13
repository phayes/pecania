// One workgroup per mesh. See docs/uniform_remeshing.md for dispatch order.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import super::super::workgroup::remeshing::{Job, begin_motion};
import super::super::workgroup::remesh_trial::Trial;
import super::super::workgroup::surface::SurfaceReport;
import super::super::workgroup::remesh_motion::{Evaluation, SHORTAGE};

@group(0) @binding(0) var<storage,read> trials: array<Trial>;
@group(0) @binding(1) var<storage,read> surfaces: array<SurfaceReport>;
@group(0) @binding(2) var<storage,read> jobs: array<Job>;
@group(0) @binding(3) var<storage,read_write> results: array<Evaluation>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn remesh_begin(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if ctx.index != 0u || m >= arrayLength(&results) { return; }
    if m >= arrayLength(&jobs) || m >= arrayLength(&trials) || m >= arrayLength(&surfaces) {
        results[m] = Evaluation();
        results[m].status = SHORTAGE;
        return;
    }
    results[m] = begin_motion(jobs[m],trials[m],surfaces[m]);
}
