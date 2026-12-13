// Single-pair experiment only. The matcher has already excluded any
// original contact crossing from a claimed star to an unclaimed one.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;
import mopmesh::workgroup::pair::{PairReport,CANDIDATES,RESOURCE};
import mopmesh::workgroup::seam::{SeamReport,NEEDS_RESIDUAL};
import mopmesh::workgroup::split_face::FaceSplit;

@group(0) @binding(0) var<storage,read> source: PairReport;
@group(0) @binding(1) var<storage,read> pairs: array<vec2u>;
@group(0) @binding(2) var<storage,read> plan: SeamReport;
@group(0) @binding(3) var<storage,read> proposed: array<FaceSplit>;
@group(0) @binding(4) var<storage,read_write> residual: PairReport;
@group(0) @binding(5) var<storage,read_write> output: array<vec2u>;

// p is a trusted pair of local face IDs emitted by prepared_candidates
// on these same two captures. The planner already consumed every pair.
fn unclaimed(p:vec2u)->bool {
    return proposed[p.x].reserved==0u && proposed[plan.faces_a+p.y].reserved==0u;
}
@compute @workgroup_size(WORKGROUP_SIZE)
fn seam_filter(ctx:WorkgroupContext) {
    var r=source;
    if r.status!=CANDIDATES || r.base!=0u || r.count>arrayLength(&pairs) || plan.status!=NEEDS_RESIDUAL ||
       plan.faces_a+plan.faces_b>arrayLength(&proposed) {
        r.status=RESOURCE;
    } else {
        var count=0u;
        for (var i=ctx.index;i<r.count;i+=WORKGROUP_SIZE) {
            count+=u32(unclaimed(pairs[i]));
        }
        let scan=inclusive_scan_sum_total(count,ctx);
        let missing=scratch_max_missing(ctx);
        if missing!=0u || scan.total==0u || scan.total>arrayLength(&output) {
            r.status=RESOURCE;
        } else {
            var at=scan.through-count;
            for (var i=ctx.index;i<r.count;i+=WORKGROUP_SIZE) {
                let p=pairs[i];
                if unclaimed(p) {output[at]=p;at++;}
            }
            r.count=scan.total;
        }
    }
    if ctx.index==0u {residual=r;}
}
