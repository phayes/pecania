//! Initialize each mesh’s remeshing job from its target length and original
//! surface.
//! One workgroup per mesh. See [uniform remeshing](../../../docs/uniform_remeshing.md) for dispatch order.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::remeshing::run::{Request, Job, start_remeshing, BAD_INPUT, RESOURCE};
import package::mesh::layout::{mesh_desc_checked_rows, set_mesh_revision};
import package::mesh::positions::VertexReport;
import package::surface::capture::SurfaceReport;
import package::topology::validate::ValidationReport;

@group(0) @binding(0) var<storage,read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage,read_write> previous: array<u32>;
@group(0) @binding(2) var<storage,read> stamps: array<VertexReport>;
@group(0) @binding(3) var<storage,read> checks: array<ValidationReport>;
@group(0) @binding(4) var<storage,read> surfaces: array<SurfaceReport>;
@group(0) @binding(5) var<storage,read> requests: array<Request>;
@group(0) @binding(6) var<storage,read_write> jobs: array<Job>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn remesh_start(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if ctx.index != 0u || m >= arrayLength(&jobs) { return; }
    // Read the output revision before the first copy into it. Callers
    // may have used the output as the input to an in-place edit.
    let prior = max(mesh_desc_checked_rows(&previous,m).desc.revision,jobs[m].revision);
    let checked = mesh_desc_checked_rows(&mesh,m);
    var j: Job;
    if m >= arrayLength(&stamps) || m >= arrayLength(&checks)
        || m >= arrayLength(&surfaces) || m >= arrayLength(&requests) {
        j = start_remeshing(checked.desc,VertexReport(),ValidationReport(),SurfaceReport(),Request(),prior);
        j.status = RESOURCE;
    } else {
        j = start_remeshing(checked.desc,stamps[m],checks[m],surfaces[m],requests[m],prior);
        if !checked.ok { j.status = BAD_INPUT; }
    }
    jobs[m] = j;
    set_mesh_revision(&mesh,m,j.revision);
}
