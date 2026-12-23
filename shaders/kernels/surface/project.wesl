//! Find the closest point on a saved surface for each free vertex.
//! Link with `mesh_read_only`. Dispatch one linear workgroup per mesh.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::mesh::positions::VertexReport;
import package::geom::source::SourceTriangle;
import package::geom::projection::Projection;
import package::surface::capture::{SurfaceReport, ProjectionReport, project_vertices};

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read> source: array<vec4f>;
@group(0) @binding(2) var<storage, read> reports: array<VertexReport>;
@group(0) @binding(3) var<storage, read> original: array<SourceTriangle>;
@group(0) @binding(4) var<storage, read> surfaces: array<SurfaceReport>;
@group(0) @binding(5) var<storage, read> pins: array<u32>;
@group(0) @binding(6) var<storage, read_write> candidates: array<Projection>;
@group(0) @binding(7) var<storage, read_write> progress: array<ProjectionReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn project(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    project_vertices(&mesh, group.x, &source, &reports, &pins,
                     &original, &surfaces, &candidates, &progress, ctx);
}
