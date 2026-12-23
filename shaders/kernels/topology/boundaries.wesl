//! Count boundary loops and link each boundary vertex to its successor.
//! Link with `mesh_read_only`. Dispatch one linear workgroup per mesh.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::topology::boundary::{BoundaryLink, BoundaryReport, boundary_loops};

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> links: array<BoundaryLink>;
@group(0) @binding(2) var<storage, read_write> temp: array<BoundaryLink>;
@group(0) @binding(3) var<storage, read_write> reports: array<BoundaryReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn boundaries(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if group.x >= arrayLength(&reports) { return; }
    let r = boundary_loops(&mesh, group.x, &links, &temp, ctx);
    if ctx.index == 0u { reports[group.x] = r; }
}
