// One lane per point. See docs/prepared_geometry.md.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import super::super::workgroup::prepared::PreparedDesc;
import super::super::workgroup::prepared::{PointJob, QueryHit, nearest};
import super::super::workgroup::projection::SourceTriangle;
import nibe_gpu::spatial::bvh::BvhNode;

@group(0) @binding(0) var<storage,read> descs: array<PreparedDesc>;
@group(0) @binding(1) var<storage,read> triangles: array<SourceTriangle>;
@group(0) @binding(2) var<storage,read> nodes: array<BvhNode>;
@group(0) @binding(3) var<storage,read> jobs: array<PointJob>;
@group(0) @binding(4) var<storage,read> mode: array<u32>;
@group(0) @binding(5) var<storage,read_write> hits: array<QueryHit>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_nearest(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let i = group.x * WORKGROUP_SIZE + ctx.index;
    if i < mode[1] && i < arrayLength(&jobs) && i < arrayLength(&hits) {
        hits[i] = nearest(&descs,&triangles,&nodes,jobs[i],mode[0] != 0u);
    }
}
