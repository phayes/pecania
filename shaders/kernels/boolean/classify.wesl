//! Classify each split face against the other operand.

import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import super::super::workgroup::prepared::PreparedDesc;
import super::super::workgroup::corefine::RefinementReport;
import super::super::workgroup::split_face::FaceSplit;
import super::super::workgroup::fragment::Neighbors;
import super::super::workgroup::classification::{classify,ClassificationReport};

@group(0) @binding(0) var<storage,read> descs: array<PreparedDesc>;
@group(0) @binding(1) var<storage,read> prior: array<RefinementReport>;
@group(0) @binding(2) var<storage,read> faces: array<FaceSplit>;
@group(0) @binding(3) var<storage,read> neighbors: array<Neighbors>;
@group(0) @binding(4) var<storage,read_write> labels: array<u32>;
@group(0) @binding(5) var<storage,read_write> temp: array<atomic<u32>>;
@group(0) @binding(6) var<storage,read_write> sides: array<u32>;
@group(0) @binding(7) var<storage,read_write> reports: array<ClassificationReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_classify(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if m >= arrayLength(&reports) { return; }
    let r = classify(m,&descs,&prior,&faces,&neighbors,&labels,&temp,&sides,ctx);
    if ctx.index == 0u { reports[m] = r; }
}
