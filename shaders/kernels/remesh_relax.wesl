// One workgroup per mesh. See docs/uniform_remeshing.md for dispatch order.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import super::super::workgroup::projection::SourceTriangle;
import super::super::workgroup::surface::SurfaceReport;
import super::super::workgroup::remesh_motion::{Evaluation, relax_trial};

@group(0) @binding(0) var<storage,read> mesh: array<u32>;
@group(0) @binding(1) var<storage,read> points: array<vec4f>;
@group(0) @binding(2) var<storage,read> pins: array<u32>;
@group(0) @binding(3) var<storage,read> original: array<SourceTriangle>;
@group(0) @binding(4) var<storage,read> surfaces: array<SurfaceReport>;
@group(0) @binding(5) var<storage,read_write> moved: array<vec4f>;
@group(0) @binding(6) var<storage,read_write> prepared: array<SourceTriangle>;
@group(0) @binding(7) var<storage,read_write> results: array<Evaluation>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn remesh_relax(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    relax_trial(&mesh,m,&points,&pins,&original,&surfaces,&moved,&prepared,&results,ctx);
}
