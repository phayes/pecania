//! Label connected components of the vertex and edge graph.
//! Link with `mesh_read_only`. Dispatch one linear workgroup per mesh.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::topology::components::{ComponentReport, connected_components};

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> labels: array<u32>;
@group(0) @binding(2) var<storage, read_write> temp: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> reports: array<ComponentReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn components(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if group.x >= arrayLength(&reports) { return; }
    let r = connected_components(&mesh, group.x, &labels, &temp, ctx);
    if ctx.index == 0u { reports[group.x] = r; }
}
