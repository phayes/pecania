//! Copy the initial or accepted mesh, positions and vertex IDs to the output.
//! One workgroup per mesh. See [uniform remeshing](../../../docs/uniform_remeshing.md) for dispatch order.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::remeshing::run::{Job, save_round};

@group(0) @binding(0) var<storage,read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage,read_write> output: array<u32>;
@group(0) @binding(2) var<storage,read_write> points: array<vec4f>;
@group(0) @binding(3) var<storage,read> moved: array<vec4f>;
@group(0) @binding(4) var<storage,read_write> published: array<vec4f>;
@group(0) @binding(5) var<storage,read> ids: array<u32>;
@group(0) @binding(6) var<storage,read_write> origins: array<u32>;
@group(0) @binding(7) var<storage,read_write> jobs: array<Job>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn remesh_save(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    save_round(&mesh,group.x,&output,&points,&moved,&published,&ids,&origins,&jobs,ctx);
}
