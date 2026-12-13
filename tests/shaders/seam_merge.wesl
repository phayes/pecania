// Replace only whole unchanged rows in the residual subdivision. A
// residual cut propagating into a claimed star must force a full retry.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import mopmesh::workgroup::layout::INVALID;
import mopmesh::workgroup::seam::{SeamReport,NEEDS_RESIDUAL};
import mopmesh::workgroup::corefine::{RefinementReport,SPLIT};
import mopmesh::workgroup::split_face::{FaceSplit,corner_key,SPLIT_OK};
@group(0) @binding(0) var<storage,read> plan: SeamReport;
@group(0) @binding(1) var<storage,read> proposed: array<FaceSplit>;
@group(0) @binding(2) var<storage,read> prior: RefinementReport;
@group(0) @binding(3) var<storage,read_write> rows: array<FaceSplit>;

// Both refinements have one pair at base zero and equal row capacities.
// The Rust harness binds these together, never a caller-supplied table.
@compute @workgroup_size(WORKGROUP_SIZE)
fn seam_merge(ctx:WorkgroupContext) {
    if plan.status!=NEEDS_RESIDUAL || prior.status!=SPLIT {return;}
    for (var i=ctx.index;i<prior.faces_a+prior.faces_b;i+=WORKGROUP_SIZE) {
        if proposed[i].reserved==0u {continue;}
        var clean=rows[i].count==1u && rows[i].vertices==3u && rows[i].status==SPLIT_OK &&
                  proposed[i].count==1u && proposed[i].vertices==3u && proposed[i].status==SPLIT_OK;
        for (var j=0u;j<3u;j++) {
            clean=clean && corner_key(rows[i].corners[j])[u32(i<prior.faces_a)]==INVALID;
        }
        if !clean {rows[i].status=INVALID;continue;}
        rows[i].reserved=0u;
        for (var j=0u;j<3u;j++) {rows[i].corners[j]=proposed[i].corners[j];}
        rows[i].pieces[0]=proposed[i].pieces[0];
    }
}
