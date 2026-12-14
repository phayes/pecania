// Capture before edits, then begin after the last topology dispatch.
// Each relax and assess pair uses the same post-edit and original data.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import pecania::workgroup::projection::SourceTriangle;
import pecania::workgroup::surface::{SurfaceReport, capture_surface};
import pecania::workgroup::smooth::VertexReport;
import pecania::workgroup::remesh_trial::Trial;
import pecania::workgroup::remesh_motion::{
    Evaluation, sampled_trial, projected_trial, relax_trial, assess_trial, SHORTAGE,
};

@if(!mesh_read_only)
@group(0) @binding(0) var<storage,read_write> mesh: array<u32>;
@if(mesh_read_only)
@group(0) @binding(0) var<storage,read> mesh: array<u32>;
@group(0) @binding(1) var<storage,read> points: array<vec4f>;
@group(0) @binding(2) var<storage,read> pins: array<u32>;
@group(0) @binding(3) var<storage,read> original: array<SourceTriangle>;
@group(0) @binding(4) var<storage,read> reports: array<SurfaceReport>;
@group(0) @binding(5) var<storage,read_write> moved: array<vec4f>;
@group(0) @binding(6) var<storage,read_write> prepared: array<SourceTriangle>;
@group(0) @binding(7) var<storage,read_write> decisions: array<Evaluation>;
@group(0) @binding(8) var<storage,read> trials: array<Trial>;
@group(0) @binding(9) var<storage,read> candidates: array<SourceTriangle>;
@group(0) @binding(10) var<storage,read> options: array<vec4u>;
@group(0) @binding(11) var<storage,read_write> reference: array<SourceTriangle>;
@group(0) @binding(12) var<storage,read_write> captured: array<SurfaceReport>;
@group(0) @binding(13) var<storage,read> positions: array<VertexReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn capture(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if m >= arrayLength(&options) {
        if ctx.index == 0u && m < arrayLength(&captured) { captured[m] = SurfaceReport(); }
        return;
    }
    capture_surface(&mesh,m,&points,&positions,options[m].x,&reference,&captured,ctx);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn begin(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if ctx.index != 0u || m >= arrayLength(&decisions) { return; }
    if m >= arrayLength(&trials) || m >= arrayLength(&reports) || m >= arrayLength(&options) {
        decisions[m] = Evaluation();
        decisions[m].status = SHORTAGE;
        return;
    }
    let config = options[m];
    if config.w == 0u {
        decisions[m] = projected_trial(trials[m],reports[m]);
    } else {
        decisions[m] = sampled_trial(trials[m],reports[m],bitcast<f32>(config.z),config.y);
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn relax(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    relax_trial(&mesh,group.x,&points,&pins,&original,&reports,&moved,&prepared,&decisions,ctx);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn assess(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    assess_trial(group.x,&original,&reports,&candidates,&decisions,ctx);
}
