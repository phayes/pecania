//! Check the mesh extracted from a field before publication.

import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import super::super::workgroup::field::FieldReport;
import super::super::workgroup::prepared::PreparedDesc;
import super::super::workgroup::build::BuildReport;
import super::super::workgroup::solid::SolidReport;
import super::super::workgroup::check_field::check_field;

@group(0) @binding(0) var<storage,read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage,read> prior: array<FieldReport>;
@group(0) @binding(2) var<storage,read> builds: array<BuildReport>;
@group(0) @binding(3) var<storage,read> solids: array<SolidReport>;
@group(0) @binding(4) var<storage,read> captures: array<PreparedDesc>;
@group(0) @binding(5) var<storage,read_write> reports: array<FieldReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_check_field(ctx: WorkgroupContext,@builtin(workgroup_id) group: vec3u) {
    if ctx.index==0u { check_field(group.x,&mesh,&prior,&builds,&solids,&captures,&reports); }
}
