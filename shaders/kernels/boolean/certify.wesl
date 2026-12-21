//! Check the build and solid reports before publishing a Boolean result.

import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::boolean::construction::BooleanReport;
import package::mesh::build::BuildReport;
import package::spatial::solid::SolidReport;
import package::boolean::selection::Selection;
import package::boolean::certify::certify;

@group(0) @binding(0) var<storage,read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage,read> prior: array<BooleanReport>;
@group(0) @binding(2) var<storage,read> builds: array<BuildReport>;
@group(0) @binding(3) var<storage,read> solids: array<SolidReport>;
@group(0) @binding(4) var<storage,read> options: Selection;
@group(0) @binding(5) var<storage,read_write> reports: array<BooleanReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_certify(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if ctx.index == 0u { certify(m,options,&mesh,&prior,&builds,&solids,&reports); }
}
