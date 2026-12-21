//! Split the faces of both operands along their intersection.

import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import super::super::workgroup::prepared::{PreparedDesc,FaceFeatures};
import super::super::workgroup::source::SourceTriangle;
import super::super::workgroup::pair::PairReport;
import super::super::workgroup::intersection::TriangleCut;
import super::super::workgroup::split_face::FaceSplit;
import super::super::workgroup::corefine::{RefinementReport,corefine};
@if(retry_dense)
import super::super::workgroup::internal::splitter::RETRY_DENSE;
@if(retry_dense)
import nibe_gpu::collectives::reduce::reduce_sum_u32;

@group(0) @binding(0) var<storage,read> descs: array<PreparedDesc>;
@group(0) @binding(1) var<storage,read> triangles: array<SourceTriangle>;
@group(0) @binding(2) var<storage,read> features: array<FaceFeatures>;
@group(0) @binding(3) var<storage,read> prior: array<PairReport>;
@group(0) @binding(4) var<storage,read> pairs: array<vec2u>;
@group(0) @binding(5) var<storage,read> cuts: array<TriangleCut>;
@group(0) @binding(6) var<storage,read_write> splits: array<FaceSplit>;
@group(0) @binding(7) var<storage,read_write> reports: array<RefinementReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_corefine(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    @if(retry_dense) {
        // Only lane zero reads and replaces the transient report.
        var retry = 0u;
        if ctx.index == 0u && m < arrayLength(&reports) {
            retry = u32(reports[m].reserved == RETRY_DENSE);
        }
        if reduce_sum_u32(retry,ctx) == 0u { return; }
    }
    let r = corefine(m,&descs,&triangles,&features,&prior,&pairs,&cuts,&splits,ctx);
    if ctx.index == 0u && m < arrayLength(&reports) { reports[m] = r; }
}
