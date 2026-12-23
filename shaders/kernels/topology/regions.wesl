//! Label face regions separated by marked edges.
//! Link with `mesh_read_only`. Dispatch one workgroup per mesh.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::topology::regions::{RegionReport,face_regions};

@group(0) @binding(0) var<storage,read> mesh: array<u32>;
@group(0) @binding(1) var<storage,read> barriers: array<u32>;
@group(0) @binding(2) var<storage,read_write> labels: array<u32>;
@group(0) @binding(3) var<storage,read_write> temp: array<atomic<u32>>;
@group(0) @binding(4) var<storage,read_write> reports: array<RegionReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn regions(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if group.x >= arrayLength(&reports) { return; }
    let r = face_regions(&mesh,group.x,&barriers,&labels,&temp,ctx);
    if ctx.index == 0u { reports[group.x] = r; }
}
