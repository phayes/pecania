// Only an exhaustive verification of the *combined* embedding may mask
// exact fallback. Keep the original candidates intact on every refusal.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import pecania::workgroup::pair::{PairReport,CANDIDATES,RESOURCE};
import pecania::workgroup::seam::{SeamReport,NEEDS_RESIDUAL,MATCHED,INCOMPLETE,SEAM_TAG};
import pecania::workgroup::corefine::RefinementReport;
import pecania::workgroup::split_face::FaceSplit;
import pecania::workgroup::fragment::Neighbors;
import pecania::workgroup::verify_split::VERIFIED;

@group(0) @binding(0) var<storage,read_write> source: array<PairReport>;
@group(0) @binding(1) var<storage,read_write> plans: array<SeamReport>;
@group(0) @binding(2) var<storage,read_write> faces: array<FaceSplit>;
@if(!bench_shared) @group(0) @binding(3) var<storage,read_write> links: array<Neighbors>;
@group(0) @binding(4) var<storage,read> results: array<RefinementReport>;
@if(!bench_shared) @group(0) @binding(5) var<storage,read> rows: array<FaceSplit>;
@if(!bench_shared) @group(0) @binding(6) var<storage,read> verified: array<Neighbors>;

@if(bench_shared) @group(0) @binding(3) var<storage,read> original: array<PairReport>;
@if(bench_shared) @group(0) @binding(5) var<storage,read> backup: array<vec2u>;
@if(bench_shared) @group(0) @binding(6) var<storage,read_write> pairs: array<vec2u>;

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
    @if(bench_shared) let stride=arrayLength(&backup)/arrayLength(&plans);
    @if(bench_shared) let h=original[m];
    @if(bench_shared) let can_retry=h.status==CANDIDATES && h.base==m*stride &&
                                     h.capacity==stride && h.count<=stride;
    @if(bench_shared) if partial && !accept && can_retry {
        // Only rejected partials need the original list again. Preserve
        // its order so retries reconstruct identical pieces and links.
        for (var i=ctx.index;i<h.count;i+=WORKGROUP_SIZE) {
            pairs[h.base+i]=backup[h.base+i];
        }
    }
    @if(!bench_shared) if accept {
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
    if ctx.index!=0u {return;}
    @if(bench_shared) {
        // Ordinary full cuts have already run. Even a refused full cut
        // keeps its first verdict. Only a failed partial gets new work.
        if partial && !accept && can_retry {
            source[m]=h;
            return; // NEEDS_RESIDUAL distinguishes the retry in restore.
        }
        source[m].status=RESOURCE;
    }
    if partial {
        @if(!bench_shared) plans[m].status=INCOMPLETE;
        if accept {
            plans[m].status=MATCHED;
            plans[m].checks=result.checks;
            @if(!bench_shared) source[m].status=RESOURCE;
            source[m].areas=SEAM_TAG;
            source[m].points=result.pieces_a;
            source[m].segments=result.pieces_b;
        }
    }
}
