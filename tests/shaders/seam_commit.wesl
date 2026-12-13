// Only an exhaustive verification of the *combined* embedding may mask
// exact fallback. Keep the original candidates intact on every refusal.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import mopmesh::workgroup::pair::{PairReport,CANDIDATES,RESOURCE};
import mopmesh::workgroup::seam::{SeamReport,NEEDS_RESIDUAL,MATCHED,INCOMPLETE,SEAM_TAG};
import mopmesh::workgroup::corefine::RefinementReport;
import mopmesh::workgroup::split_face::FaceSplit;
import mopmesh::workgroup::verify_split::{VERIFIED,Neighbors};

@group(0) @binding(0) var<storage,read_write> source: PairReport;
@group(0) @binding(1) var<storage,read_write> plan: SeamReport;
@group(0) @binding(2) var<storage,read_write> faces: array<FaceSplit>;
@group(0) @binding(3) var<storage,read_write> links: array<Neighbors>;
@group(0) @binding(4) var<storage,read> result: RefinementReport;
@group(0) @binding(5) var<storage,read> rows: array<FaceSplit>;
@group(0) @binding(6) var<storage,read> verified: array<Neighbors>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn seam_commit(ctx:WorkgroupContext) {
    let partial=plan.status==NEEDS_RESIDUAL;
    let accept=partial && source.status==CANDIDATES && result.status==VERIFIED &&
               result.base==0u && result.faces_a==plan.faces_a && result.faces_b==plan.faces_b &&
               result.faces_a+result.faces_b<=min(arrayLength(&faces),arrayLength(&links));
    if accept {
        for (var i=ctx.index;i<result.faces_a+result.faces_b;i+=WORKGROUP_SIZE) {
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
        plan.status=INCOMPLETE;
        if accept {
            plan.status=MATCHED;
            plan.checks=result.checks;
            source.status=RESOURCE;
            source.areas=SEAM_TAG;
            source.points=result.pieces_a;
            source.segments=result.pieces_b;
        }
    }
}
