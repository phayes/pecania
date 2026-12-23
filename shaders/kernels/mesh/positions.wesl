//! Mark newly written positions as current for each mesh.
//! Link with `mesh_read_only`. Dispatch one linear workgroup per mesh.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::mesh::positions::{VertexReport, mark_written};

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read> positions: array<vec4f>;
@group(0) @binding(2) var<storage, read> meshes: vec2u;
@group(0) @binding(3) var<storage, read_write> reports: array<VertexReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn publish(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if ctx.index == 0u && group.x >= meshes.x && group.x < meshes.y {
        mark_written(&mesh, group.x, arrayLength(&positions), &reports);
    }
}
