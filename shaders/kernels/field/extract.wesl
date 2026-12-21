//! Extract an indexed surface with one workgroup per grid.

import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import super::super::workgroup::field::{Grid,FieldReport};
import super::super::workgroup::extract::extract;

@group(0) @binding(0) var<storage,read> jobs: array<Grid>;
@group(0) @binding(1) var<storage,read> values: array<f32>;
@group(0) @binding(2) var<storage,read_write> offsets: array<vec2u>;
@group(0) @binding(3) var<storage,read_write> points: array<vec4f>;
@group(0) @binding(4) var<storage,read_write> indices: array<u32>;
@group(0) @binding(5) var<storage,read_write> sizes: array<vec2u>;
@group(0) @binding(6) var<storage,read_write> reports: array<FieldReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_extract(ctx: WorkgroupContext,@builtin(workgroup_id) group: vec3u) {
    let m=group.x;
    if m>=arrayLength(&reports) {
        if ctx.index==0u && m<arrayLength(&sizes) { sizes[m]=vec2u(); }
        return;
    }
    let r=extract(m,&jobs,&values,&offsets,&points,&indices,&sizes,ctx);
    if ctx.index==0u { reports[m]=r; }
}
