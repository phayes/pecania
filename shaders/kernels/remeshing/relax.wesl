//! Even out vertex spacing and project free vertices onto the original
//! surface.
//! One workgroup per mesh. See [uniform remeshing](../../../docs/uniform_remeshing.md) for dispatch order.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::geom::source::SourceTriangle;
import package::surface::capture::SurfaceReport;
import package::remeshing::motion::{Evaluation, relax_trial};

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
