//! Sample both surfaces to measure how far the trial strays from the original.
//! One workgroup per mesh. See [uniform remeshing](../../../docs/uniform_remeshing.md) for dispatch order.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::geom::source::SourceTriangle;
import package::surface::capture::SurfaceReport;
import package::remeshing::motion::{Evaluation, assess_trial};

@group(0) @binding(0) var<storage,read> original: array<SourceTriangle>;
@group(0) @binding(1) var<storage,read> surfaces: array<SurfaceReport>;
@group(0) @binding(2) var<storage,read> prepared: array<SourceTriangle>;
@group(0) @binding(3) var<storage,read_write> results: array<Evaluation>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn remesh_assess(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    assess_trial(m,&original,&surfaces,&prepared,&results,ctx);
}
