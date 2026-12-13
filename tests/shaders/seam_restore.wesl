// Resolve per pair after both passes. The masked second pass writes
// NO_PAIR and leaves face and neighbor storage alone.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import mopmesh::workgroup::seam::{SeamReport,NEEDS_RESIDUAL,MATCHED,INCOMPLETE};
import mopmesh::workgroup::corefine::RefinementReport;

@group(0) @binding(0) var<storage,read_write> plans: array<SeamReport>;
@group(0) @binding(1) var<storage,read> first: array<RefinementReport>;
@group(0) @binding(2) var<storage,read_write> retry: array<RefinementReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn seam_restore(ctx:WorkgroupContext,@builtin(workgroup_id) group:vec3u) {
    if ctx.index!=0u {return;}
    let m=group.x;
    if plans[m].status==NEEDS_RESIDUAL {
        plans[m].status=INCOMPLETE;
    } else if plans[m].status!=MATCHED {
        retry[m]=first[m];
    }
}
