// One workgroup per mesh. See docs/uniform_remeshing.md for dispatch order.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import super::super::workgroup::projection::SourceTriangle;
import super::super::workgroup::surface::SurfaceReport;
import super::super::workgroup::remesh_motion::{Evaluation, assess_trial};

@group(0) @binding(0) var<storage,read> original: array<SourceTriangle>;
@group(0) @binding(1) var<storage,read> surfaces: array<SurfaceReport>;
@group(0) @binding(2) var<storage,read> prepared: array<SourceTriangle>;
@group(0) @binding(3) var<storage,read_write> results: array<Evaluation>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn remesh_assess(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    assess_trial(m,&original,&surfaces,&prepared,&results,ctx);
}
