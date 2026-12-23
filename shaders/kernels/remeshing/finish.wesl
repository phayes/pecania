//! Report the final mesh counts, triangle quality and edge lengths.
//! One workgroup per mesh. See [uniform remeshing](../../../docs/uniform_remeshing.md) for dispatch order.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::remeshing::run::{Job, RemeshingReport, finish_remeshing, RESOURCE};
import package::mesh::positions::VertexReport;

@group(0) @binding(0) var<storage,read> mesh: array<u32>;
@group(0) @binding(1) var<storage,read> jobs: array<Job>;
@group(0) @binding(2) var<storage,read> points: array<vec4f>;
@group(0) @binding(3) var<storage,read> segments: array<u32>;
@group(0) @binding(4) var<storage,read_write> stamps: array<VertexReport>;
@group(0) @binding(5) var<storage,read_write> reports: array<RemeshingReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn remesh_finish(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    var j: Job;
    var old: VertexReport;
    if m < arrayLength(&jobs) { j = jobs[m]; }
    if m < arrayLength(&stamps) { old = stamps[m]; }
    if m >= arrayLength(&reports) { j.status = RESOURCE; }
    let r = finish_remeshing(&mesh,m,&points,&segments,j,old,ctx);
    storageBarrier();
    if ctx.index == 0u {
        if m < arrayLength(&stamps) { stamps[m] = r.positions; }
        if m < arrayLength(&reports) { reports[m] = r; }
    }
}
