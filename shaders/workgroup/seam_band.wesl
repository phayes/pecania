// Benchmark-only topological boundary of a virtual contact band.
// Keep the actual faces and original touched bits for coverage, attribution,
// all Boolean operations and exact fallback. A face can join the band
// without becoming a new source of contact evidence.
import workgroup::context::{WORKGROUP_SIZE,WorkgroupContext};
import nibe_gpu::collectives::reduce::{reduce_sum_u32,reduce_max_u32,reduce_max_f32};
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;
import nibe_gpu::geom::box::box_overlaps_3d_f32;
import super::layout::INVALID;
import super::projection::Surface;
import super::contact::{grid_face,face_axis,face_units};
import super::prepared::triangle_bounds;
import super::orientation::{crosses_probe,axis_box};
import super::cleanup::{following,previous};
import super::seam::{Slot,PENDING,INCOMPLETE,LIMIT};

alias Work=ptr<storage,array<Slot>,read_write>;
var<private> base:u32;
var<private> masks:u32;

// Every directed edge has exactly one opposite in the captured solid.
// Multiple fans in a vertex star produce multiple incoming/outgoing edges.
fn outline(w:Work,v:u32)->u32 {
    let s=base+v;
    let head=atomicLoad(&(*w)[s].head);
    var incoming=INVALID;
    var outgoing=INVALID;
    var split=0u;
    for (var c=head;c!=INVALID;c=(*w)[base+c].next) {
        if (*w)[masks+c/3u].live==0u {continue;}
        let x=(*w)[base+previous(c)].id;
        let y=(*w)[base+following(c)].id;
        var left=false;
        var right=false;
        for (var d=head;d!=INVALID;d=(*w)[base+d].next) {
            if (*w)[masks+d/3u].live!=0u {continue;}
            left=left || (*w)[base+following(d)].id==x;
            right=right || (*w)[base+previous(d)].id==y;
        }
        if left {
            if incoming!=INVALID {split=1u;}
            incoming=x;
        }
        if right {
            if outgoing!=INVALID {split=1u;}
            outgoing=y;
        }
    }
    if incoming!=outgoing && max(incoming,outgoing)==INVALID {split=1u;}
    if incoming!=INVALID && incoming==outgoing {split=1u;}
    (*w)[s].mapped=incoming;
    (*w)[s].successor=outgoing;
    (*w)[s].changed=split;
    return split;
}

fn expose(w:Work,start:u32,n:u32,ctx:WorkgroupContext)->vec2u {
    base=start;
    masks=start+3u*n;
    for (var i=ctx.index;i<n;i+=WORKGROUP_SIZE) {
        (*w)[masks+i].live=atomicLoad(&(*w)[base+i].touched);
    }
    storageBarrier();
    @if(bench_static_band) let rounds=0u;
    @if(!bench_static_band) let rounds=3u;
    var edits=0u;
    var work=0u;
    for (var k=0u;k<=rounds;k++) {
        var local=0u;
        // Bound the nested fan walk per lane over all growth rounds.
        for (var v=ctx.index;v<3u*n;v+=WORKGROUP_SIZE) {
            let d=atomicLoad(&(*w)[base+v].degree);
            work+=d*(d+1u);
            if work>262144u {break;}
            local+=outline(w,v);
        }
        if reduce_max_u32(work,ctx)>262144u {return vec2u(LIMIT,edits);}
        let pinches=reduce_sum_u32(local,ctx);
        storageBarrier();
        if pinches==0u {break;}
        if k==rounds {return vec2u(INCOMPLETE,edits);}
        // Grow through a bowtie by absorbing its entire one-ring. All
        // faces use the same immutable flags from this iteration.
        for (var i=ctx.index;i<n;i+=WORKGROUP_SIZE) {
            if (*w)[masks+i].live!=0u {continue;}
            for (var j=0u;j<3u;j++) {
                let v=(*w)[base+3u*i+j].id;
                if (*w)[base+v].changed!=0u {
                    (*w)[masks+i].live=1u;
                    break;
                }
            }
        }
        // Leave the diagnostic's 12-bit pinch field unambiguous.
        if edits+pinches>4095u {return vec2u(LIMIT,edits);}
        edits+=pinches;
        storageBarrier();
    }
    return vec2u(PENDING,edits);
}

// Name a loop by its lowest vertex. The fan test above ensures exactly
// one incoming and one outgoing edge. A large or broken walk refuses.
fn leader(w:Work,v:u32)->u32 {
    var root=v;
    var u=v;
    for (var step=0u;step<256u;step++) {
        let next=(*w)[base+u].successor;
        if next==INVALID || (*w)[base+next].mapped!=u {return INVALID;}
        root=min(root,next);
        u=next;
        if u==v {return root;}
    }
    return INVALID;
}

// All triangles left incident on a loop belong to a connected patch
// disjoint from the opposite original. Use one symbolic parity test on
// a surviving triangle. No point on the removed band votes on the side.
fn classify(w:Work,v:u32,t:Surface,starts:vec2u,na:u32,n:u32)->u32 {
    var f=INVALID;
    for (var c=atomicLoad(&(*w)[base+v].head);c!=INVALID;c=(*w)[base+c].next) {
        if (*w)[masks+c/3u].live==0u {f=min(f,c/3u);}
    }
    if f==INVALID {return 0u;}
    let side=u32(f>=na);
    let a=(*t)[starts[side]+f-side*na];
    let g=grid_face(a,face_units(a));
    if !g.ok {return 0u;}
    let axis=face_axis(g.p[0],g.p[1],g.p[2]);
    if axis>=3u {return 0u;}
    let ray=axis_box(a.a,axis);
    var parity=0u;
    for (var j=0u;j<select(n-na,na,side==1u);j++) {
        let b=(*t)[starts[1u-side]+j];
        if !box_overlaps_3d_f32(ray,triangle_bounds(b)) {continue;}
        let bit=crosses_probe(a,b,axis);
        if bit<0i {return 0u;}
        parity^=u32(bit);
    }
    return select(2u,1u,parity!=0u);
}

// The low bit denotes an inside rim, the next bit an outside rim.
// Keep both available for the operation-specific reach study.
var<private> result:vec3u;
fn selected_band()->vec3u {return result;}

fn build_band(w:Work,start:u32,na:u32,n:u32,t:Surface,starts:vec2u,ctx:WorkgroupContext) {
    let band=expose(w,start,n,ctx);
    result=vec3u(band.x,0u,band.y);
    if band.x!=PENDING {return;}
    // Bound total leader walks before starting any of them.
    var samples=0u;
    for (var v=ctx.index;v<3u*n;v+=WORKGROUP_SIZE) {
        samples+=u32((*w)[base+v].successor!=INVALID);
    }
    if reduce_sum_u32(samples,ctx)>1024u {result.x=LIMIT;return;}
    var error=PENDING;
    var tests=0u;
    for (var v=ctx.index;v<3u*n;v+=WORKGROUP_SIZE) {
        let s=base+v;
        (*w)[s].live=0u;
        // Whole-loop staging needs the original position of every donor.
        let head=atomicLoad(&(*w)[s].head);
        if head==INVALID {continue;}
        let p=(*w)[base+head].original;
        (*w)[s].point=p;
        (*w)[s].low=p;
        if (*w)[s].successor==INVALID {continue;}
        let root=leader(w,v);
        if root==INVALID {error=LIMIT;continue;}
        (*w)[s].changed=root;
        if root!=v {continue;}
        tests+=select(n-na,na,v>=3u*na);
        if tests>262144u {error=LIMIT;break;}
        let rim=classify(w,v,t,starts,na,n);
        (*w)[masks+v].changed=rim;
        if rim==0u {error=INCOMPLETE;}
    }
    result.x=reduce_max_u32(error,ctx);
    storageBarrier();
    if result.x!=PENDING {return;}
    for (var v=ctx.index;v<3u*n;v+=WORKGROUP_SIZE) {
        let s=base+v;
        if (*w)[s].successor==INVALID {continue;}
        let rim=(*w)[masks+(*w)[s].changed].changed;
        (*w)[s].live=u32(rim==1u);
        result.y+=u32(rim==1u);
        @if(bench_reach) {(*w)[s].live=rim;}
    }
    storageBarrier();
}

// For each Boolean keep only the two shores that would survive deleting
// the band. For each remaining vertex measure the nearest opposite edge,
// in both directions. Allow arbitrary insertion sites on the original
// rim, ignoring all other constraints. Diagnostic only, never a weld.
@if(bench_reach)
fn distances(w:Work,na:u32,n:u32,ctx:WorkgroupContext)->vec4f {
    var local=0u;
    for (var v=ctx.index;v<3u*n;v+=WORKGROUP_SIZE) {
        local+=u32((*w)[base+v].live!=0u);
    }
    let scan=inclusive_scan_sum_total(local,ctx);
    if scan.total>1024u {return vec4f(-2.);}
    var rank=scan.through-local;
    for (var v=ctx.index;v<3u*n;v+=WORKGROUP_SIZE) {
        if (*w)[base+v].live==0u {continue;}
        (*w)[masks+rank].queue=v;
        rank++;
    }
    storageBarrier();
    var maximum=vec4f();
    var populated=vec4u();
    for (var i=ctx.index;i<scan.total;i+=WORKGROUP_SIZE) {
        let v=(*w)[masks+i].queue;
        let p=(*w)[base+v].point;
        let second=v>=3u*na;
        let own=(*w)[base+v].live-1u;
        populated[2u*u32(second)+own]=1u;
        var closest=vec2f(1e35);
        for (var j=0u;j<scan.total;j++) {
            let u=(*w)[masks+j].queue;
            if (u>=3u*na)==second {continue;}
            let s=base+u;
            let d=p-(*w)[s].point;
            let e=(*w)[base+(*w)[s].successor].point-(*w)[s].point;
            let length2=dot(e,e);
            let delta=d-clamp(dot(d,e)/select(1.,length2,length2>0.),0.,1.)*e;
            let other=(*w)[s].live-1u;
            closest[other]=min(closest[other],dot(delta,delta));
        }
        for (var k=0u;k<2u;k++) {
            let op=select(own+2u*k,2u*own+k,second);
            maximum[op]=max(maximum[op],closest[k]);
        }
    }
    var gap=vec4f();
    for (var k=0u;k<4u;k++) {
        populated[k]=reduce_max_u32(populated[k],ctx);
        gap[k]=sqrt(reduce_max_f32(maximum[k],ctx));
    }
    for (var k=0u;k<4u;k++) {
        if populated[k%2u]==0u || populated[2u+k/2u]==0u {gap[k]=-1.;}
    }
    return gap;
}
