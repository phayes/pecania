//! Build vertex and index arrays for the selected faces.

import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import super::super::workgroup::construction::BooleanReport;
import super::super::workgroup::split_face::FaceSplit;
import super::super::workgroup::index_faces::index_faces;

@group(0) @binding(0) var<storage,read> prior: array<BooleanReport>;
@group(0) @binding(1) var<storage,read> faces: array<FaceSplit>;
@group(0) @binding(2) var<storage,read> origins: array<u32>;
@group(0) @binding(3) var<storage,read_write> temp: array<atomic<u32>>;
@group(0) @binding(4) var<storage,read_write> positions: array<vec4f>;
@group(0) @binding(5) var<storage,read_write> indices: array<u32>;
@group(0) @binding(6) var<storage,read_write> counts: array<vec2u>;
@group(0) @binding(7) var<storage,read_write> reports: array<BooleanReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_index(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if m >= arrayLength(&reports) { return; }
    let r = index_faces(m,&prior,&faces,&origins,&temp,&positions,&indices,&counts,ctx);
    if ctx.index == 0u { reports[m] = r; }
}
