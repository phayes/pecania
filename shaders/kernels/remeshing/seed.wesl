//! Copy the starting positions and assign each vertex its original index.
//! One workgroup per mesh. See [uniform remeshing](../../../docs/uniform_remeshing.md) for dispatch order.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::remeshing::run::{Job, seed_vertices};

@group(0) @binding(0) var<storage,read> mesh: array<u32>;
@group(0) @binding(1) var<storage,read> source: array<vec4f>;
@group(0) @binding(2) var<storage,read_write> points: array<vec4f>;
@group(0) @binding(3) var<storage,read_write> ids: array<u32>;
@group(0) @binding(4) var<storage,read_write> jobs: array<Job>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn remesh_seed(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    seed_vertices(&mesh,group.x,&source,&points,&ids,&jobs,ctx);
}
