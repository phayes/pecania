//! Check whether a prepared surface bounds a solid.

import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import super::super::workgroup::prepared::PreparedDesc;
import super::super::workgroup::source::SourceTriangle;
import super::super::workgroup::inspection::InspectionReport;
import super::super::workgroup::self_contact::{ContactReport,ContactBudget};
import super::super::workgroup::solid::{SolidReport,check_solid};
import nibe_gpu::spatial::bvh::BvhNode;

@group(0) @binding(0) var<storage,read> descs: array<PreparedDesc>;
@group(0) @binding(1) var<storage,read> triangles: array<SourceTriangle>;
@group(0) @binding(2) var<storage,read> nodes: array<BvhNode>;
@group(0) @binding(3) var<storage,read> inspections: array<InspectionReport>;
@group(0) @binding(4) var<storage,read> contacts: array<ContactReport>;
@group(0) @binding(5) var<storage,read> budget: ContactBudget;
@group(0) @binding(6) var<storage,read_write> reports: array<SolidReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_solid(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let r = check_solid(m,&descs,&triangles,&nodes,&inspections,&contacts,budget,ctx);
    if ctx.index == 0u && m < arrayLength(&reports) { reports[m] = r; }
}
