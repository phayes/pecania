//! Select the pieces of the classified pair for a Boolean operation.

import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import super::super::workgroup::construction::BooleanReport;
import super::super::workgroup::prepared::PreparedDesc;
import super::super::workgroup::classification::ClassificationReport;
import super::super::workgroup::split_face::FaceSplit;
import super::super::workgroup::fragment::Neighbors;
import super::super::workgroup::selection::{select_faces,Selection};

@group(0) @binding(0) var<storage,read> descs: array<PreparedDesc>;
@group(0) @binding(1) var<storage,read> prior: array<ClassificationReport>;
@group(0) @binding(2) var<storage,read> faces: array<FaceSplit>;
@group(0) @binding(3) var<storage,read> links: array<Neighbors>;
@group(0) @binding(4) var<storage,read> sides: array<u32>;
@group(0) @binding(5) var<storage,read> options: Selection;
@group(0) @binding(6) var<storage,read_write> origins: array<u32>;
@group(0) @binding(7) var<storage,read_write> reports: array<BooleanReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_select(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if m >= arrayLength(&reports) { return; }
    let r = select_faces(m,&descs,&prior,&faces,&links,&sides,options,&origins,ctx);
    if ctx.index == 0u { reports[m] = r; }
}
