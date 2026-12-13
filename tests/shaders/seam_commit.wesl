// Only an exhaustive verification of the *combined* embedding may mask
// exact fallback. Keep the original candidates intact on every refusal.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import mopmesh::workgroup::pair::{PairReport,CANDIDATES,RESOURCE};
import mopmesh::workgroup::seam::{SeamReport,NEEDS_RESIDUAL,MATCHED,INCOMPLETE,SEAM_TAG};
import mopmesh::workgroup::corefine::RefinementReport;
import mopmesh::workgroup::split_face::FaceSplit;
import mopmesh::workgroup::verify_split::{VERIFIED,Neighbors};

@group(0) @binding(0) var<storage,read_write> source: array<PairReport>;
@group(0) @binding(1) var<storage,read_write> plans: array<SeamReport>;
@group(0) @binding(2) var<storage,read_write> faces: array<FaceSplit>;
@group(0) @binding(3) var<storage,read_write> links: array<Neighbors>;
@group(0) @binding(4) var<storage,read> results: array<RefinementReport>;
@group(0) @binding(5) var<storage,read> rows: array<FaceSplit>;
@group(0) @binding(6) var<storage,read> verified: array<Neighbors>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn seam_commit(ctx:WorkgroupContext,@builtin(workgroup_id) group:vec3u) {
    let m=group.x;
    let plan=plans[m];
    let result=results[m];
    let capacity=arrayLength(&faces)/arrayLength(&plans);
    let job=source[m].job;
    let partial=plan.status==NEEDS_RESIDUAL;
    let accept=partial && source[m].status==CANDIDATES && result.status==VERIFIED &&
               job.a==result.job.a && job.b==result.job.b &&
               job.epoch_a==result.job.epoch_a && job.epoch_b==result.job.epoch_b &&
               result.base==m*capacity && result.capacity==capacity &&
               result.faces_a==plan.faces_a && result.faces_b==plan.faces_b &&
               result.faces_a+result.faces_b<=capacity;
    if accept {
        for (var local=ctx.index;local<result.faces_a+result.faces_b;local+=WORKGROUP_SIZE) {
            let i=result.base+local;
            faces[i].status=rows[i].status;
            faces[i].reserved=0u;
            faces[i].vertices=rows[i].vertices;
            faces[i].count=rows[i].count;
            for (var j=0u;j<rows[i].vertices;j++) {faces[i].corners[j]=rows[i].corners[j];}
            for (var j=0u;j<rows[i].count;j++) {
                faces[i].pieces[j]=rows[i].pieces[j];
                links[i].links[j]=verified[i].links[j];
            }
        }
    }
    storageBarrier();
    if ctx.index==0u && partial {
        plans[m].status=INCOMPLETE;
        if accept {
            plans[m].status=MATCHED;
            plans[m].checks=result.checks;
            source[m].status=RESOURCE;
            source[m].areas=SEAM_TAG;
            source[m].points=result.pieces_a;
            source[m].segments=result.pieces_b;
        }
    }
}
