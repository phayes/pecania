//! Find triangles overlapping a query box, one lane per box.

import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import super::super::workgroup::prepared::PreparedDesc;
import super::super::workgroup::source::SourceTriangle;
import nibe_gpu::spatial::bvh::BvhNode;
import super::super::workgroup::spatial::{BoxJob, BoxReport, overlaps};

@group(0) @binding(0) var<storage,read> descs: array<PreparedDesc>;
@group(0) @binding(1) var<storage,read> triangles: array<SourceTriangle>;
@group(0) @binding(2) var<storage,read> nodes: array<BvhNode>;
@group(0) @binding(3) var<storage,read> jobs: array<BoxJob>;
@group(0) @binding(4) var<storage,read> mode: array<u32>;
@group(0) @binding(5) var<storage,read_write> ids: array<u32>;
@group(0) @binding(6) var<storage,read_write> reports: array<BoxReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_overlaps(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let i = group.x * WORKGROUP_SIZE + ctx.index;
    if i < mode[1] && i < arrayLength(&jobs) && i < arrayLength(&reports) {
        reports[i] = overlaps(&descs,&triangles,&nodes,jobs[i],mode[0] != 0u,i,mode[2],&ids);
    }
}
