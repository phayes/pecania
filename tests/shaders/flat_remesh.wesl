// Probe the three policies independently on the SAME validated snapshot.
// Real callers refresh every input after committing an edit.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import pecania::workgroup::remesh::{
    Choice, choose_edit, split_long, collapse_short, improve_shape,
};

@if(mesh_read_only)
@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@if(!mesh_read_only)
@group(0) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage, read> points: array<vec4f>;
@group(0) @binding(2) var<storage, read> ids: array<u32>;
@group(0) @binding(3) var<storage, read> pins: array<u32>;
@group(0) @binding(4) var<storage, read> marks: array<u32>;
@group(0) @binding(5) var<storage, read> requests: array<vec2u>;
@group(0) @binding(6) var<storage, read_write> choices: array<Choice>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn classify(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let h = bitcast<f32>(requests[m].x);
    let a = choose_edit(&mesh,m,&points,&ids,&pins,&marks,split_long(h),ctx);
    let b = choose_edit(&mesh,m,&points,&ids,&pins,&marks,collapse_short(h,requests[m].y),ctx);
    let c = choose_edit(&mesh,m,&points,&ids,&pins,&marks,improve_shape(h),ctx);
    let base = 3u * (m * WORKGROUP_SIZE + ctx.index);
    choices[base] = a;
    choices[base+1u] = b;
    choices[base+2u] = c;
}
