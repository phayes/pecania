//! Check a prepared mesh for self-contact.

import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import super::super::workgroup::prepared::{PreparedDesc,FaceFeatures};
import super::super::workgroup::source::SourceTriangle;
import super::super::workgroup::self_contact::{ContactReport,ContactBudget,self_contacts};
import nibe_gpu::spatial::bvh::BvhNode;

@group(0) @binding(0) var<storage,read> descs: array<PreparedDesc>;
@group(0) @binding(1) var<storage,read> triangles: array<SourceTriangle>;
@group(0) @binding(2) var<storage,read> features: array<FaceFeatures>;
@group(0) @binding(3) var<storage,read> nodes: array<BvhNode>;
@group(0) @binding(4) var<storage,read> budget: ContactBudget;
@group(0) @binding(5) var<storage,read_write> reports: array<ContactReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_contacts(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let r = self_contacts(m,&descs,&triangles,&features,&nodes,budget,ctx);
    if ctx.index == 0u && m < arrayLength(&reports) { reports[m] = r; }
}
