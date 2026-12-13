// A strip is a connected component of the bipartite
// graph of faces in contact. Adjoining strips may share an unmoved
// vertex. The mixed verifier still requires disjoint edited stars.
import workgroup::context::{WORKGROUP_SIZE,WorkgroupContext};
import nibe_gpu::collectives::reduce::reduce_max_u32;
import super::layout::INVALID;
import super::pair::{Candidates,PairReport};
import super::seam::{Slot,LIMIT,PENDING};

alias Work=ptr<storage,array<Slot>,read_write>;
var<private> base:u32;
var<private> spare:u32;
@if(bench_strip_trace) var<private> observed:u32;

// Untimed diagnostic. The mixed plan reserves this report word for
// residual work, so only the separate local control may read it.
public fn strip_passes()->u32 {
    @if(bench_strip_trace) return observed;
    @if(!bench_strip_trace) return 0u;
}

fn parent(w:Work,f:u32)->u32 {
    return atomicLoad(&(*w)[spare+f].head);
}

// A vertex incident on two different strips abstains. Its unrestricted
// best partner can influence only one vote, even at high valence.
fn owner(w:Work,v:u32)->u32 {
    var root=INVALID;
    for (var c=atomicLoad(&(*w)[base+v].head);c!=INVALID;c=(*w)[base+c].next) {
        if atomicLoad(&(*w)[base+c/3u].touched)==0u {continue;}
        let f=parent(w,c/3u);
        if root!=INVALID && root!=f {return INVALID;}
        root=f;
    }
    return root;
}

// The spare half has no synthetic points yet. Reuse four atomic fields
// per face for parent, votes and the two outside counts. The candidate
// bits in valence and the future split heads in best remain untouched.
public fn elect(w:Work,pairs:Candidates,r:PairReport,start:u32,na:u32,n:u32,
                ctx:WorkgroupContext)->u32 {
    base=start;
    spare=start+3u*n;
    for (var i=ctx.index;i<n;i+=WORKGROUP_SIZE) {
        atomicStore(&(*w)[spare+i].head,i);
        atomicStore(&(*w)[spare+i].degree,0u);
        atomicStore(&(*w)[spare+i].start,0u);
        atomicStore(&(*w)[spare+i].touched,0u);
    }
    storageBarrier();
    // Freeze the shortcut labels before any hooks are published. A
    // live atomic read during hooking could make the pass count (and
    // the decision at the limit) depend on the interleaving of lanes.
    for (var step=0u;step<16u;step++) {
        for (var i=ctx.index;i<n;i+=WORKGROUP_SIZE) {
            (*w)[spare+i].mapped=parent(w,parent(w,i));
        }
        storageBarrier();
        for (var i=ctx.index;i<n;i+=WORKGROUP_SIZE) {
            let root=(*w)[spare+i].mapped;
            if i!=root {atomicMin(&(*w)[spare+i].head,root);}
        }
        var dirty=0u;
        for (var p=ctx.index;p<r.count;p+=WORKGROUP_SIZE) {
            if (atomicLoad(&(*w)[base+p/32u].valence)&(1u<<(p%32u)))==0u {continue;}
            let ij=(*pairs)[r.base+p];
            let a=(*w)[spare+ij.x].mapped;
            let b=(*w)[spare+na+ij.y].mapped;
            if a!=b {
                atomicMin(&(*w)[spare+max(a,b)].head,min(a,b));
                dirty=1u;
            }
        }
        let unsettled=reduce_max_u32(dirty,ctx);
        storageBarrier();
        @if(bench_strip_trace) observed=step+1u;
        if unsettled==0u {break;}
        @if(bench_strip_one) if step==0u {return LIMIT;}
        if step==15u {return LIMIT;}
    }
    for (var v=ctx.index;v<3u*na;v+=WORKGROUP_SIZE) {
        let best=atomicLoad(&(*w)[base+v].best);
        if best==INVALID {continue;}
        let u=best&65535u;
        if (atomicLoad(&(*w)[base+u].best)&65535u)!=v {continue;}
        let root=owner(w,v);
        if root==INVALID || owner(w,u)!=root {continue;}
        atomicAdd(&(*w)[spare+root].degree,1u);
        atomicAdd(&(*w)[spare+root].start,atomicLoad(&(*w)[base+v].start));
        atomicAdd(&(*w)[spare+root].touched,atomicLoad(&(*w)[base+u].start));
    }
    storageBarrier();
    for (var i=ctx.index;i<n;i+=WORKGROUP_SIZE) {
        let root=spare+parent(w,i);
        let total=atomicLoad(&(*w)[root].degree);
        let outside=select(atomicLoad(&(*w)[root].start),atomicLoad(&(*w)[root].touched),i>=na);
        // Fewer than three independent anchors cannot establish a loop.
        // Leave the original touched marks for exact residual cutting.
        (*w)[spare+i].mapped=select(u32(2u*outside>total),2u,total<3u);
    }
    storageBarrier();
    return PENDING;
}
