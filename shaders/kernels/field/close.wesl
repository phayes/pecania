//! Apply binary closing to a sampled field.

import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import super::super::workgroup::field::Grid;
import super::super::workgroup::closing::{ClosingReport, close_grid, invalidate};

@group(0) @binding(0) var<storage,read> jobs: array<Grid>;
@group(0) @binding(1) var<storage,read> input: array<f32>;
@group(0) @binding(2) var<storage,read_write> output: array<f32>;
@group(0) @binding(3) var<storage,read_write> temp: array<f32>;
@group(0) @binding(4) var<storage,read_write> reports: array<ClosingReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_close(ctx: WorkgroupContext,@builtin(workgroup_id) group: vec3u) {
    let m=group.x;
    if m>=arrayLength(&reports) {
        if ctx.index==0u { invalidate(m,&jobs,&output); }
        return;
    }
    let r=close_grid(m,&jobs,&input,&output,&temp,ctx);
    if ctx.index==0u { reports[m]=r; }
}
