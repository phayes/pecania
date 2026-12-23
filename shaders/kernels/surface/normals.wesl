//! Compute an area-weighted normal for each vertex.
//! Link with `mesh_read_only`. Dispatch one linear workgroup per mesh.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::mesh::positions::VertexReport;
import package::surface::smooth::vertex_normals;

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read> source: array<vec4f>;
@group(0) @binding(2) var<storage, read> reports: array<VertexReport>;
@group(0) @binding(3) var<storage, read_write> output: array<vec4f>;
@group(0) @binding(4) var<storage, read> limit: u32;
@group(0) @binding(5) var<storage, read_write> results: array<VertexReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn normals(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    vertex_normals(&mesh, group.x, &source, &reports, &output, limit, &results, ctx);
}
