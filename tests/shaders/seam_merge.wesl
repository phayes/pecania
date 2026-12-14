// Replace only whole unchanged rows in the residual subdivision. A
// residual cut propagating into a claimed star must force a full retry.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import pecania::workgroup::layout::INVALID;
import pecania::workgroup::seam::{SeamReport,NEEDS_RESIDUAL};
import pecania::workgroup::corefine::{RefinementReport,SPLIT};
import pecania::workgroup::split_face::{FaceSplit,corner_key,SPLIT_OK};
import super::seam_saved::{SavedFace,saved_start};
@group(0) @binding(0) var<storage,read> plans: array<SeamReport>;
@if(!bench_shared) @group(0) @binding(1) var<storage,read> proposed: array<FaceSplit>;
@if(bench_shared) @group(0) @binding(1) var<storage,read> proposed: array<SavedFace>;
@group(0) @binding(2) var<storage,read> reports: array<RefinementReport>;
@group(0) @binding(3) var<storage,read_write> rows: array<FaceSplit>;

// Corner keys and side tests are local to a pair. Only row accesses
// take a batch offset. A layout mismatch must also fail seam_commit.
@compute @workgroup_size(WORKGROUP_SIZE)
fn seam_merge(ctx:WorkgroupContext,@builtin(workgroup_id) group:vec3u) {
    let m=group.x;
    let plan=plans[m];
    let prior=reports[m];
    let capacity=arrayLength(&rows)/arrayLength(&plans);
    if plan.status!=NEEDS_RESIDUAL || prior.status!=SPLIT ||
       prior.base!=m*capacity || prior.capacity!=capacity ||
       prior.faces_a!=plan.faces_a || prior.faces_b!=plan.faces_b ||
       prior.faces_a+prior.faces_b>capacity {return;}
    for (var local=ctx.index;local<prior.faces_a+prior.faces_b;local+=WORKGROUP_SIZE) {
        let i=prior.base+local;
        var slot=i;
        @if(bench_shared) slot=saved_start(prior.base)+local;
        if proposed[slot].reserved==0u {continue;}
        var clean=rows[i].count==1u && rows[i].vertices==3u && rows[i].status==SPLIT_OK &&
                  proposed[slot].count==1u && proposed[slot].vertices==3u && proposed[slot].status==SPLIT_OK;
        for (var j=0u;j<3u;j++) {
            clean=clean && corner_key(rows[i].corners[j])[u32(local<prior.faces_a)]==INVALID;
        }
        if !clean {rows[i].status=INVALID;continue;}
        rows[i].reserved=0u;
        for (var j=0u;j<3u;j++) {rows[i].corners[j]=proposed[slot].corners[j];}
        rows[i].pieces[0]=proposed[slot].pieces[0];
    }
}
