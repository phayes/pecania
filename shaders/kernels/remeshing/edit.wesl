//! Apply the chosen edge edit to the working mesh.
//! One workgroup per mesh. See [uniform remeshing](../../../docs/uniform_remeshing.md) for dispatch order.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::remeshing::trial::{Trial, apply_trial};

@group(0) @binding(0) var<storage,read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage,read_write> claims: array<atomic<u32>>;
@group(0) @binding(2) var<storage,read_write> points: array<vec4f>;
@group(0) @binding(3) var<storage,read_write> ids: array<u32>;
@group(0) @binding(4) var<storage,read_write> pins: array<u32>;
@group(0) @binding(5) var<storage,read_write> segments: array<u32>;
@group(0) @binding(6) var<storage,read_write> charts: array<u32>;
@group(0) @binding(7) var<storage,read_write> trials: array<Trial>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn remesh_edit(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    apply_trial(&mesh,m,&claims,&points,&ids,&pins,&segments,&charts,&trials,ctx);
}
