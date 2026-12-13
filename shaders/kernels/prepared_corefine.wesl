public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import super::super::workgroup::prepared::{PreparedDesc,FaceFeatures};
import super::super::workgroup::projection::SourceTriangle;
import super::super::workgroup::pair::PairReport;
import super::super::workgroup::intersection::TriangleCut;
import super::super::workgroup::split_face::FaceSplit;
import super::super::workgroup::corefine::{RefinementReport,corefine};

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
    let r = corefine(m,&descs,&triangles,&features,&prior,&pairs,&cuts,&splits,ctx);
    if ctx.index == 0u && m < arrayLength(&reports) { reports[m] = r; }
}
