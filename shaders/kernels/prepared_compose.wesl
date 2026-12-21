//! Combine two fields on a common grid.

import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::spatial::bvh::BvhNode;
import super::super::workgroup::source::SourceTriangle;
import super::super::workgroup::prepared::PreparedDesc;
import super::super::workgroup::solid::SolidReport;
import super::super::workgroup::compose::{BlendJob,BlendReport,compose,invalidate};

@group(0) @binding(0) var<storage,read> jobs: array<BlendJob>;
@group(0) @binding(1) var<storage,read> input: array<f32>;
@group(0) @binding(2) var<storage,read> descs: array<PreparedDesc>;
@group(0) @binding(3) var<storage,read> triangles: array<SourceTriangle>;
@group(0) @binding(4) var<storage,read> nodes: array<BvhNode>;
@group(0) @binding(5) var<storage,read> solids: array<SolidReport>;
@group(0) @binding(6) var<storage,read_write> output: array<f32>;
@group(0) @binding(7) var<storage,read_write> reports: array<BlendReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_compose(ctx: WorkgroupContext,@builtin(workgroup_id) group: vec3u){
    let m=group.x;
    if m>=arrayLength(&reports) {
        if ctx.index==0u { invalidate(m,&jobs,&output); }
        return;
    }
    let r=compose(m,&jobs,&input,&descs,&triangles,&nodes,&solids,&output,ctx);
    if ctx.index==0u { reports[m]=r; }
}
