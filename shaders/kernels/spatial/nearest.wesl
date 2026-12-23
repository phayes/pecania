//! Find the closest surface point for each job and write results in job order.
//! Set `mode` to three words in order — use the index (1) or scan (0), total
//! jobs, and jobs per workgroup. Give each job one `hits` entry. Dispatch
//! enough workgroups along x to cover all jobs. Lanes take new jobs as they finish.
//! See [prepared geometry](../../../docs/prepared_geometry.md).
import workgroup::context::WORKGROUP_SIZE;
import package::spatial::prepared::{
    NearestSearch, PointJob, PreparedDesc, QueryHit, nearest_start, nearest_step,
};
import package::geom::source::SourceTriangle;
import package::mesh::layout::INVALID;
import nibe_gpu::spatial::bvh::BvhNode;

@group(0) @binding(0) var<storage,read> descs: array<PreparedDesc>;
@group(0) @binding(1) var<storage,read> triangles: array<SourceTriangle>;
@group(0) @binding(2) var<storage,read> nodes: array<BvhNode>;
@group(0) @binding(3) var<storage,read> jobs: array<PointJob>;
@group(0) @binding(4) var<storage,read> mode: array<u32>;
@group(0) @binding(5) var<storage,read_write> hits: array<QueryHit>;

var<workgroup> taken: atomic<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_nearest(@builtin(workgroup_id) group: vec3u) {
    let first = group.x * mode[2];
    let end = min(first + mode[2], min(mode[1], min(arrayLength(&jobs), arrayLength(&hits))));
    var search: NearestSearch;
    search.done = true;
    var i = INVALID;
    loop {
        if search.done {
            if i != INVALID { hits[i] = search.best; }
            i = first + atomicAdd(&taken,1u);
            if i >= end { break; }
            nearest_start(&search,&descs,&triangles,&nodes,jobs[i],mode[0] != 0u);
        }
        if !search.done { nearest_step(&search,&triangles,&nodes); }
    }
}
