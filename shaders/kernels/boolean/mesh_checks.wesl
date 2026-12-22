//! Check indexed triangles with one workgroup per input mesh.

import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::boolean::construction::BooleanReport;
import package::boolean::checks::{CheckOptions,MeshCheckReport,validate};

@group(0) @binding(0) var<storage,read> sizes: array<vec2u>;
@group(0) @binding(1) var<storage,read> points: array<vec4f>;
@group(0) @binding(2) var<storage,read> indices: array<u32>;
@group(0) @binding(3) var<storage,read> prior: array<BooleanReport>;
@group(0) @binding(4) var<storage,read> options: CheckOptions;
@group(0) @binding(5) var<storage,read_write> lists: array<atomic<u32>>;
@group(0) @binding(6) var<storage,read_write> tree: array<u32>;
@group(0) @binding(7) var<storage,read_write> reports: array<MeshCheckReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn mesh_checks(ctx:WorkgroupContext,@builtin(workgroup_id) group:vec3u) {
    let m=group.x;
    let result=validate(m,options,&sizes,&points,&indices,&prior,&lists,&tree,ctx);
    if ctx.index==0u && m<arrayLength(&reports) { reports[m]=result; }
}
