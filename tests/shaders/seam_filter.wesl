// One group per pair. The matcher has already excluded any
// original contact crossing from a claimed star to an unclaimed one.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;
import mopmesh::workgroup::pair::{PairReport,CANDIDATES,RESOURCE};
import mopmesh::workgroup::seam::{SeamReport,NEEDS_RESIDUAL};
import mopmesh::workgroup::split_face::FaceSplit;

@group(0) @binding(0) var<storage,read> source: array<PairReport>;
@group(0) @binding(1) var<storage,read> pairs: array<vec2u>;
@group(0) @binding(2) var<storage,read> plans: array<SeamReport>;
@group(0) @binding(3) var<storage,read> proposed: array<FaceSplit>;
@group(0) @binding(4) var<storage,read_write> residual: array<PairReport>;
@group(0) @binding(5) var<storage,read_write> output: array<vec2u>;

// p is a trusted pair of local face IDs emitted by prepared_candidates
// on these same two captures. The planner already consumed every pair.
fn unclaimed(p:vec2u,base:u32,faces_a:u32)->bool {
    return proposed[base+p.x].reserved==0u && proposed[base+faces_a+p.y].reserved==0u;
}
@compute @workgroup_size(WORKGROUP_SIZE)
fn seam_filter(ctx:WorkgroupContext,@builtin(workgroup_id) group:vec3u) {
    let m=group.x;
    let jobs=arrayLength(&plans);
    let stride=arrayLength(&pairs)/jobs;
    let capacity=arrayLength(&proposed)/jobs;
    let base=m*capacity;
    let plan=plans[m];
    var r=source[m];
    if r.status!=CANDIDATES || r.capacity!=stride || r.base!=m*stride || r.count>stride ||
       plan.status!=NEEDS_RESIDUAL || plan.faces_a+plan.faces_b>capacity {
        r.status=RESOURCE;
    } else {
        var count=0u;
        for (var i=ctx.index;i<r.count;i+=WORKGROUP_SIZE) {
            count+=u32(unclaimed(pairs[r.base+i],base,plan.faces_a));
        }
        let scan=inclusive_scan_sum_total(count,ctx);
        let missing=scratch_max_missing(ctx);
        if missing!=0u || scan.total==0u || scan.total>stride {
            r.status=RESOURCE;
        } else {
            var at=r.base+scan.through-count;
            for (var i=ctx.index;i<r.count;i+=WORKGROUP_SIZE) {
                let p=pairs[r.base+i];
                if unclaimed(p,base,plan.faces_a) {output[at]=p;at++;}
            }
            r.count=scan.total;
        }
    }
    if ctx.index==0u {residual[m]=r;}
}
