//! Construct triangle cuts for the candidate face pairs.

import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import super::super::workgroup::prepared::{PreparedDesc,FaceFeatures};
import super::super::workgroup::source::SourceTriangle;
import super::super::workgroup::pair::PairReport;
import super::super::workgroup::intersection::TriangleCut;
import super::super::workgroup::cuts::construct_cuts;

@group(0) @binding(0) var<storage,read> descs: array<PreparedDesc>;
@group(0) @binding(1) var<storage,read> triangles: array<SourceTriangle>;
@group(0) @binding(2) var<storage,read> prior: array<PairReport>;
@group(0) @binding(3) var<storage,read> pairs: array<vec2u>;
@group(0) @binding(4) var<storage,read> capacity: u32;
@group(0) @binding(5) var<storage,read> features: array<FaceFeatures>;
@group(0) @binding(6) var<storage,read_write> cuts: array<TriangleCut>;
@group(0) @binding(7) var<storage,read_write> reports: array<PairReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_cuts(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let r = construct_cuts(m,&descs,&triangles,&prior,&pairs,capacity,&features,&cuts,ctx);
    if ctx.index == 0u && m < arrayLength(&reports) { reports[m] = r; }
}
