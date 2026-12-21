//! Find candidate face pairs for two prepared meshes.

import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::spatial::prepared::PreparedDesc;
import package::geom::source::SourceTriangle;
import package::spatial::solid::SolidReport;
import package::boolean::pair_job::PairJob;
import package::boolean::pair::PairReport;
import package::boolean::candidates::{PairLimits,pair_candidates};
import nibe_gpu::spatial::bvh::BvhNode;

@group(0) @binding(0) var<storage,read> descs: array<PreparedDesc>;
@group(0) @binding(1) var<storage,read> triangles: array<SourceTriangle>;
@group(0) @binding(2) var<storage,read> nodes: array<BvhNode>;
@group(0) @binding(3) var<storage,read> checks: array<SolidReport>;
@group(0) @binding(4) var<storage,read> jobs: array<PairJob>;
@group(0) @binding(5) var<storage,read> limits: PairLimits;
@group(0) @binding(6) var<storage,read_write> pairs: array<vec2u>;
@group(0) @binding(7) var<storage,read_write> reports: array<PairReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_candidates(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let r = pair_candidates(m,&jobs,&descs,&triangles,&nodes,&checks,limits,&pairs,ctx);
    if ctx.index == 0u && m < arrayLength(&reports) { reports[m] = r; }
}
