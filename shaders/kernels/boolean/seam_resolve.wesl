//! Choose between the matched seam and the result of cutting the meshes.
//! The matcher has its own private refinement allocation. On rejection,
//! the ordinary cutter and verifier have overwritten its proposed rows.
//! Only a certified match can bypass those stages.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::mesh::layout::INVALID;
import package::boolean::seam::{SeamReport,MATCHED};
import package::boolean::internal::seam::SEAM_TAG;
import package::boolean::pair::{PairReport,RESOURCE};
import package::boolean::corefine::{RefinementReport,NO_PAIR};
import package::boolean::verify::VERIFIED;
@group(0) @binding(0) var<storage,read> matched: array<SeamReport>;
@group(0) @binding(1) var<storage,read> fallback: array<RefinementReport>;
@group(0) @binding(2) var<storage,read> headers: array<PairReport>;
@group(0) @binding(3) var<storage,read_write> reports: array<RefinementReport>;
@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_resolve(ctx:WorkgroupContext,@builtin(workgroup_id) group:vec3u) {
    if ctx.index!=0u {return;}
    let m=group.x;
    var r=fallback[m];
    let s=matched[m];
    if s.status==MATCHED && headers[m].status==RESOURCE && r.status==NO_PAIR &&
       s.faces_a+s.faces_b<=r.capacity && r.base==m*r.capacity {
        r.job=headers[m].job;
        r.status=VERIFIED;
        r.faces_a=s.faces_a;
        r.faces_b=s.faces_b;
        r.pieces_a=s.live_a;
        r.pieces_b=s.live_b;
        // A verified partial weld includes additional residual pieces.
        r.first=INVALID;
        r.second=INVALID;
        r.reason=0u;
        r.checks=s.checks;
        r.reserved=SEAM_TAG;
    }
    reports[m]=r;
}
