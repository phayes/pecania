public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import super::super::workgroup::weld::{weld_vertices,WeldReport};

@group(0) @binding(0) var<storage,read> job:vec2u;
@group(0) @binding(1) var<storage,read> rows:array<vec4u>;
@group(0) @binding(2) var<storage,read_write> table:array<atomic<u32>>;
@group(0) @binding(3) var<storage,read_write> remap:array<u32>;
@group(0) @binding(4) var<storage,read_write> source:array<u32>;
@group(0) @binding(5) var<storage,read_write> unique:array<vec4u>;
@group(0) @binding(6) var<storage,read_write> reports:array<WeldReport>;

// Dispatch exactly one workgroup.
@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_weld(ctx:WorkgroupContext) {
    let r=weld_vertices(&rows,0u,job.x,job.y,&table,&remap,&source,&unique,ctx);
    if ctx.index==0u { reports[0]=r; }
}
