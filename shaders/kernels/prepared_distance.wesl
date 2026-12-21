//! Compute signed distance to a prepared solid, one lane per query.

import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import super::super::workgroup::prepared::PreparedDesc;
import super::super::workgroup::source::SourceTriangle;
import super::super::workgroup::solid::SolidReport;
import super::super::workgroup::signed_distance::{DistanceJob, DistanceHit, signed_distance};
import nibe_gpu::spatial::bvh::BvhNode;

@group(0) @binding(0) var<storage,read> descs: array<PreparedDesc>;
@group(0) @binding(1) var<storage,read> triangles: array<SourceTriangle>;
@group(0) @binding(2) var<storage,read> nodes: array<BvhNode>;
@group(0) @binding(3) var<storage,read> solids: array<SolidReport>;
@group(0) @binding(4) var<storage,read> jobs: array<DistanceJob>;
@group(0) @binding(5) var<storage,read> limits: array<u32>;
@group(0) @binding(6) var<storage,read_write> reports: array<DistanceHit>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_distance(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let i = group.x * WORKGROUP_SIZE + ctx.index;
    if i < limits[0] && i < arrayLength(&jobs) && i < arrayLength(&reports) {
        reports[i] = signed_distance(&descs,&triangles,&nodes,&solids,jobs[i],limits[1],limits[2]);
    }
}
