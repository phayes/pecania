//! Save the original triangles for later projection or spatial queries.
//! Link with `mesh_read_only`. Dispatch one linear workgroup per mesh.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::mesh::positions::VertexReport;
import package::geom::source::SourceTriangle;
import package::surface::capture::{SurfaceReport, capture_surface};

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read> source: array<vec4f>;
@group(0) @binding(2) var<storage, read> reports: array<VertexReport>;
@group(0) @binding(3) var<storage, read> limit: u32;
@group(0) @binding(4) var<storage, read_write> triangles: array<SourceTriangle>;
@group(0) @binding(5) var<storage, read_write> snapshots: array<SurfaceReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn capture(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    capture_surface(&mesh, group.x, &source, &reports, limit, &triangles, &snapshots, ctx);
}
