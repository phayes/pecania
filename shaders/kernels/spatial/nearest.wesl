//! Find the closest surface point for each job and write `hits` in input order.
//! Bind one hit per job. Set the four words of `mode` in this order.
//!
//! 1. Use the prepared index (1) or scan all triangles (0).
//! 2. Total number of jobs.
//! 3. Jobs per workgroup, at least one.
//! 4. Follow `order` (1) or process jobs in input order (0).
//!
//! When enabled, `order` must list every input index exactly once. Otherwise
//! bind at least one word for `order`. Dispatch enough workgroups along x to
//! cover all jobs. See [prepared geometry](../../../docs/prepared_geometry.md).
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
@group(0) @binding(5) var<storage,read> order: array<u32>;
@group(0) @binding(6) var<storage,read_write> hits: array<QueryHit>;

var<workgroup> taken: atomic<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_nearest(@builtin(workgroup_id) group: vec3u) {
    let first = group.x * mode[2];
    let end = min(first + mode[2], min(mode[1], min(arrayLength(&jobs), arrayLength(&hits))));
    var search: NearestSearch;
    search.done = true;
    var job = INVALID;
    loop {
        if search.done {
            if job != INVALID { hits[job] = search.best; }
            let i = first + atomicAdd(&taken,1u);
            if i >= end { break; }
            job = i;
            if mode[3] != 0u { job = order[i]; }
            nearest_start(&search,&descs,&triangles,&nodes,jobs[job],mode[0] != 0u);
        }
        if !search.done { nearest_step(&search,&triangles,&nodes); }
    }
}
