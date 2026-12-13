public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import mopmesh::workgroup::prepared::PreparedDesc;
import mopmesh::workgroup::corefine::RefinementReport;
import mopmesh::workgroup::split_face::FaceSplit;
import mopmesh::workgroup::verify_split::{verify,Neighbors};

// Bindings 4 and 5 are the immutable source BVH and source triangles.
@group(0) @binding(0) var<storage,read> descs: array<PreparedDesc>;
@group(0) @binding(1) var<storage,read> prior: array<RefinementReport>;
@group(0) @binding(2) var<storage,read> faces: array<FaceSplit>;
@group(0) @binding(3) var<storage,read_write> neighbors: array<Neighbors>;
@group(0) @binding(6) var<storage,read_write> reports: array<RefinementReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_verify(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let r = verify(m,&descs,&prior,&faces,&neighbors,ctx);
    if ctx.index == 0u && m < arrayLength(&reports) { reports[m] = r; }
}
