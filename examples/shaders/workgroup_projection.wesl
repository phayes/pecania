// WESL application, compiled with mesh_read_only. Record capture once,
// then project and publish for every new set of candidate positions.
// Supply one ordinary scratch word per lane and one group per mesh.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import pecania::workgroup::layout::mesh_desc_checked_rows;
import pecania::workgroup::positions::VertexReport;
import pecania::workgroup::source::SourceTriangle;
import pecania::workgroup::projection::Projection;
import pecania::workgroup::surface::{
    SurfaceReport, ProjectionReport, capture_surface, project_vertices, publish_projection,
    projection_matches,
};

@group(0) @binding(0) var<storage,read> mesh: array<u32>;
@group(0) @binding(1) var<storage,read> input: array<vec4f>;
@group(0) @binding(2) var<storage,read> reports: array<VertexReport>;
@group(0) @binding(3) var<storage,read> limits: array<u32>;
@group(0) @binding(4) var<storage,read_write> triangles: array<SourceTriangle>;
@group(0) @binding(5) var<storage,read_write> snapshots: array<SurfaceReport>;

// Bind the two capture outputs read-only for projection.
@group(0) @binding(6) var<storage,read> original: array<SourceTriangle>;
@group(0) @binding(7) var<storage,read> surfaces: array<SurfaceReport>;
@group(0) @binding(8) var<storage,read> pins: array<u32>;
@group(0) @binding(9) var<storage,read_write> candidates: array<Projection>;
@group(0) @binding(10) var<storage,read_write> progress: array<ProjectionReport>;

// Bind the candidates read-only for publication.
@group(0) @binding(11) var<storage,read> hits: array<Projection>;
@group(0) @binding(12) var<storage,read_write> output: array<vec4f>;
@group(0) @binding(13) var<storage,read_write> destination: array<VertexReport>;

// Original batch and original published positions at bindings 0..2.
// The caller supplies a different face limit for each mesh.
@compute @workgroup_size(WORKGROUP_SIZE)
fn capture(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    var limit = 0u;
    if m < arrayLength(&limits) { limit = limits[m]; }
    capture_surface(&mesh, m, &input, &reports, limit, &triangles, &snapshots, ctx);
}

// Working batch and current candidate positions at bindings 0..2.
// Use the same bindings for both dispatches. Keep all proposals private
// until publish. Do not reuse the partial results from a refused mesh.
@compute @workgroup_size(WORKGROUP_SIZE)
fn project(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    project_vertices(&mesh, group.x, &input, &reports, &pins,
                     &original, &surfaces, &candidates, &progress, ctx);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn publish(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    publish_projection(&mesh, group.x, &input, &reports, &hits, &progress, &output, &destination, ctx);
}

@group(0) @binding(14) var<storage,read_write> ready: array<u32>;

// A downstream pass can consume the original face IDs and interpolation
// weights only while the projected field is still current.
@compute @workgroup_size(WORKGROUP_SIZE)
fn check_result(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if ctx.index != 0u || m >= arrayLength(&ready) { return; }
    ready[m] = 0u;
    let checked = mesh_desc_checked_rows(&mesh, m);
    if !checked.ok || m >= arrayLength(&destination) || m >= arrayLength(&progress)
        || m >= arrayLength(&surfaces) { return; }
    ready[m] = u32(projection_matches(checked.desc, destination[m], surfaces[m], progress[m]));
}
