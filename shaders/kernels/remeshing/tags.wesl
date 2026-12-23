//! Copy vertex pins, protected edges and face chart IDs between meshes.
//! One workgroup per mesh. See [uniform remeshing](../../../docs/uniform_remeshing.md) for dispatch order.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::remeshing::run::{Job, copy_constraints};

@group(0) @binding(0) var<storage,read> mesh: array<u32>;
@group(0) @binding(1) var<storage,read> pins: array<u32>;
@group(0) @binding(2) var<storage,read> segments: array<u32>;
@group(0) @binding(3) var<storage,read> charts: array<u32>;
@group(0) @binding(4) var<storage,read_write> out_pins: array<u32>;
@group(0) @binding(5) var<storage,read_write> out_segments: array<u32>;
@group(0) @binding(6) var<storage,read_write> out_charts: array<u32>;
@group(0) @binding(7) var<storage,read_write> jobs: array<Job>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn remesh_tags(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    copy_constraints(&mesh,group.x,&pins,&segments,&charts,&out_pins,&out_segments,&out_charts,&jobs,ctx);
}
