//! Write the projected vertex positions and record their new version.
//! Link with `mesh_read_only`. Dispatch one linear workgroup per mesh.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::mesh::positions::VertexReport;
import package::geom::projection::Projection;
import package::surface::capture::{ProjectionReport, publish_projection};

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read> source: array<vec4f>;
@group(0) @binding(2) var<storage, read> reports: array<VertexReport>;
@group(0) @binding(3) var<storage, read> hits: array<Projection>;
@group(0) @binding(4) var<storage, read_write> progress: array<ProjectionReport>;
@group(0) @binding(5) var<storage, read_write> output: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> destination: array<VertexReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn publish(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    publish_projection(&mesh, group.x, &source, &reports, &hits, &progress, &output, &destination, ctx);
}
