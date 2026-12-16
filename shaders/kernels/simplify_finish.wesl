// Publish only completed jobs. Failed output rows are unspecified. Link
// with mesh_read_only. The host provisions all arrays for full capacity.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import super::super::workgroup::layout::{mesh_desc_checked_rows, INVALID, vertex_rows_fit};
import super::super::workgroup::positions::{
    VertexReport, position_result, POSITIONS_READY, VERTEX_STALE, VERTEX_REFUSED, VERTEX_EXHAUSTED,
};
import super::super::workgroup::simplify::{
    Job, Vertex, simplified, ACTIVE, STALE, BAD_INPUT, RESOURCE, EXHAUSTED, SimplificationReport,
};

@group(0) @binding(0) var<storage,read> mesh: array<u32>;
@group(0) @binding(1) var<storage,read> vertices: array<Vertex>;
@group(0) @binding(2) var<storage,read> jobs: array<Job>;
@group(0) @binding(3) var<storage,read_write> points: array<vec4f>;
@group(0) @binding(4) var<storage,read_write> origins: array<u32>;
@group(0) @binding(5) var<storage,read_write> stamps: array<VertexReport>;
@group(0) @binding(6) var<storage,read_write> reports: array<SimplificationReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn finish(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let job = jobs[m];
    let checked = mesh_desc_checked_rows(&mesh, m);
    let d = checked.desc;
    var stop = job.status;
    if !checked.ok || d.revision != job.revision || job.faces != d.face_count {
        stop = BAD_INPUT;
    } else if d.revision == INVALID {
        stop = EXHAUSTED;
    } else if stop <= ACTIVE || !vertex_rows_fit(d, arrayLength(&vertices))
        || !vertex_rows_fit(d, arrayLength(&points)) || !vertex_rows_fit(d, arrayLength(&origins)) {
        stop = RESOURCE;
    }
    var status = select(VERTEX_REFUSED, VERTEX_STALE, stop == STALE);
    if stop == job.status && simplified(job) {
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            let row = d.vertex_base + v;
            points[row] = vertices[row].q.sample;
            origins[row] = vertices[row].original;
        }
        status = POSITIONS_READY;
    }
    storageBarrier();
    if ctx.index == 0u {
        let stamp = position_result(stamps[m], d, status, 0u);
        if stamp.status == VERTEX_EXHAUSTED { stop = EXHAUSTED; }
        if status == POSITIONS_READY && stamp.status == VERTEX_REFUSED { stop = BAD_INPUT; }
        stamps[m] = stamp;
        reports[m] = SimplificationReport(stop, d.face_count, job.steps, stamp);
    }
}
