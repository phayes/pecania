// Shared contact-ring extraction and two benchmark-only proposals.
// Slot numbers are pair-local. In the original half, queue compacts the
// two boundaries, mapped/successor are their directed edges, low is the
// fixed donor, point is the current sample and high is phase scratch.
// The spare half holds candidate segments until projection completes,
// then virtual samples. start is reused from exterior marks to split votes.
import workgroup::context::{WORKGROUP_SIZE,WorkgroupContext};
import nibe_gpu::collectives::reduce::{reduce_sum_u32,reduce_max_u32};
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;
import super::layout::INVALID;
@if(bench_band)
import super::seam_band::selected_band;
import super::prepared::FaceFeatures;
import super::projection::SourceTriangle;
import super::contact::{triangle_contact,DISJOINT,CONTACT};
import super::cuts::feature_id;
import super::intersection::{triangle_cut,CUT_SEGMENT,CUT_POINT,NO_CUT};
import super::rational::rounded_point;
import super::cleanup::{following,previous};
import super::seam::{Slot,SeamReport,INCOMPLETE,LIMIT,PENDING};

alias Work=ptr<storage,array<Slot>,read_write>;
var<private> base:u32;
var<private> border:u32;
var<private> spare:u32;
var<private> count:u32;

public fn begin_boundary(start:u32,na:u32,n:u32) {
    base=start;
    border=3u*na;
    spare=3u*n;
}

// Classify corners against ALL incident crossing planes before extracting
// edges. At a crease a corner can lie inside one plane and outside the
// next. Treat it as exterior. Concave or branching strips can refuse.
fn mark(w:Work,i:u32,a:SourceTriangle,b:SourceTriangle) {
    let d=vec3f(dot(b.area,a.a-b.a),dot(b.area,a.b-b.a),dot(b.area,a.c-b.a));
    for (var k=0u;k<3u;k++) {
        if d[k]>=0. {
            let v=(*w)[base+3u*i+k].id;
            atomicStore(&(*w)[base+v].start,1u);
        }
    }
}
fn selected(w:Work,c:u32,side:vec2u)->bool {
    let v=(*w)[base+c].id;
    @if(!bench_no_ring && !bench_global) let choice=(*w)[base+spare+c/3u].mapped;
    @if(bench_no_ring || bench_global) let choice=side[u32(v>=border)];
    return atomicLoad(&(*w)[base+v].start)==choice;
}

public fn observe(w:Work,p:u32,ids:vec2u,a:SourceTriangle,b:SourceTriangle,
                  fa:FaceFeatures,fb:FaceFeatures,units:vec3u)->u32 {
    @if(bench_curve) {
        let s=base+spare+p;
        (*w)[s].live=0u;
        let c=triangle_cut(a,b,units);
        if c.kind==NO_CUT {return 0u;}
        if c.coplanar!=0u || (c.kind!=CUT_POINT && c.kind!=CUT_SEGMENT) {return 2u;}
        if c.kind==CUT_SEGMENT {
            let x=c.vertices[0];
            let y=c.vertices[1];
            let u=rounded_point(x.point,units);
            let v=rounded_point(y.point,units);
            if !u.ok || !v.ok || all(u.xyz==v.xyz) {return 2u;}
            (*w)[s].low=u.xyz;
            (*w)[s].high=v.xyz;
            (*w)[s].id=feature_id(fa,ids.x,x.on_a);
            (*w)[s].next=feature_id(fb,ids.y,x.on_b);
            (*w)[s].keep=feature_id(fa,ids.x,y.on_a);
            (*w)[s].kind=feature_id(fb,ids.y,y.on_b);
            (*w)[s].live=1u;
        }
    }
    @if(!bench_curve) {
        let relation=triangle_contact(a,b,vec3u(),vec3u(),false);
        if relation==DISJOINT {return 0u;}
        if relation!=CONTACT {return 2u;}
    }
    let j=border/3u+ids.y;
    atomicStore(&(*w)[base+ids.x].touched,1u);
    atomicStore(&(*w)[base+j].touched,1u);
    mark(w,ids.x,a,b);
    mark(w,j,b,a);
    return 1u;
}

fn vertex(w:Work,i:u32)->u32 {
    return (*w)[base+i%count].queue+select(0u,spare,i>=count);
}

// Use paired source feature IDs for connectivity. Floats only measure
// distance along an already connected curve. Each endpoint has exactly
// one mate on a different segment.
fn key(w:Work,e:u32)->vec2u {
    let s=base+spare+e/2u;
    return select(vec2u((*w)[s].id,(*w)[s].next),
                  vec2u((*w)[s].keep,(*w)[s].kind),(e&1u)!=0u);
}
fn segment(w:Work,k:u32)->u32 {return (*w)[base+spare+k].queue;}
fn link_end(w:Work,e:u32,n:u32)->u32 {
    let wanted=key(w,e);
    if any(wanted==vec2u(INVALID)) {return INVALID;}
    var found=INVALID;
    for (var k=0u;k<n;k++) {
        let p=segment(w,k);
        if p==e/2u {continue;}
        for (var end=2u*p;end<2u*p+2u;end++) {
            if all(key(w,end)==wanted) {
                if found!=INVALID {return INVALID;}
                found=end;
            }
        }
    }
    return found;
}

// A single lane walks each component once. The least endpoint key,
// then the least outgoing key, makes the origin independent of the
// candidate stream order. Store the perimeter on the root.
fn less(a:vec2u,b:vec2u)->bool {return a.x<b.x || (a.x==b.x && a.y<b.y);}
fn walk(w:Work,n:u32)->u32 {
    var left=n;
    while left>0u {
        var first=INVALID;
        var lo=vec2u(INVALID);
        var hi=vec2u(INVALID);
        for (var k=0u;k<n;k++) {
            let p=segment(w,k);
            if (*w)[base+spare+p].successor!=INVALID {continue;}
            let a=key(w,2u*p);
            let b=key(w,2u*p+1u);
            let flip=less(b,a);
            let x=select(a,b,flip);
            let y=select(b,a,flip);
            if less(x,lo) || (all(x==lo) && less(y,hi)) {
                first=2u*p+u32(flip);
                lo=x;
                hi=y;
            }
        }
        if first==INVALID {return INCOMPLETE;}
        var e=first;
        var t=0.;
        loop {
            let s=base+spare+e/2u;
            if left==0u || (*w)[s].successor!=INVALID {return INCOMPLETE;}
            let len=length((*w)[s].high-(*w)[s].low);
            if !(t+len>t) {return INCOMPLETE;}
            (*w)[s].original=vec3f(t,len,f32(e&1u));
            (*w)[s].successor=first/2u;
            t+=len;
            left--;
            e=select((*w)[s].mapped,(*w)[s].changed,(e&1u)!=0u);
            if e==first {break;}
        }
        (*w)[base+spare+first/2u].point.x=t;
    }
    return PENDING;
}

fn project(w:Work,v:u32,n:u32)->bool {
    let s=base+v;
    let p=(*w)[s].low;
    var distance=1e35;
    var t=1e35;
    var component=INVALID;
    var foot=vec3f();
    var tied=false;
    for (var k=0u;k<n;k++) {
        let j=base+spare+segment(w,k);
        let a=(*w)[j].low;
        let d=(*w)[j].high-a;
        let u=clamp(dot(p-a,d)/dot(d,d),0.,1.);
        let z=a+u*d;
        let d2=dot(z-p,z-p);
        let r=(*w)[j].original;
        let h=r.x+r.y*select(u,1.-u,r.z!=0.);
        let c=(*w)[j].successor;
        if d2==distance && c!=component {tied=true;}
        if d2<distance || (d2==distance && h<t) {
            if d2<distance {tied=false;}
            distance=d2;
            foot=z;
            t=h;
            component=c;
        }
    }
    if component==INVALID || tied {return false;}
    let perimeter=(*w)[base+spare+component].point.x;
    (*w)[s].high=vec3f(select(t,0.,t==perimeter),perimeter,f32(component));
    (*w)[s].point=foot;
    return true;
}

fn parameterize(w:Work,candidates:u32,ctx:WorkgroupContext)->u32 {
    var local=0u;
    for (var p=ctx.index;p<candidates;p+=WORKGROUP_SIZE) {
        local+=(*w)[base+spare+p].live;
    }
    let scan=inclusive_scan_sum_total(local,ctx);
    let n=scan.total;
    if n<3u || n>512u {return LIMIT;}
    var at=scan.through-local;
    for (var p=ctx.index;p<candidates;p+=WORKGROUP_SIZE) {
        if (*w)[base+spare+p].live!=0u {
            (*w)[base+spare+at].queue=p;
            at++;
        }
    }
    storageBarrier();
    var error=0u;
    for (var k=ctx.index;k<n;k+=WORKGROUP_SIZE) {
        let p=segment(w,k);
        let s=base+spare+p;
        let x=link_end(w,2u*p,n);
        let y=link_end(w,2u*p+1u,n);
        if x==INVALID || y==INVALID || x/2u==y/2u {error=INCOMPLETE;}
        (*w)[s].changed=x;
        (*w)[s].mapped=y;
        (*w)[s].successor=INVALID;
    }
    let broken=reduce_max_u32(error,ctx);
    storageBarrier();
    if broken!=0u {return broken;}
    if ctx.index==0u {error=walk(w,n);}
    let failed=reduce_max_u32(error,ctx);
    storageBarrier();
    if failed!=0u {return failed;}
    for (var i=ctx.index;i<count;i+=WORKGROUP_SIZE) {
        if !project(w,vertex(w,i),n) {error=INCOMPLETE;}
    }
    let missed=reduce_max_u32(error,ctx);
    storageBarrier();
    return missed;
}

fn delta(a:vec3f,b:vec3f)->f32 {
    let d=b.x-a.x;
    return d-select(0.,sign(d)*a.y,abs(d)>0.5*a.y);
}

// Synthetic ID = spare + the sample that needs a counterpart. The
// original endpoints stay available until the final guarded projection.
fn split(w:Work,v:u32,x:u32,y:u32,t:f32) {
    let s=base+spare+v;
    (*w)[s].live=1u;
    (*w)[s].next=x;
    (*w)[s].mapped=y;
    (*w)[s].original=vec3f(1.-t,t,0.);
    (*w)[s].low=(1.-t)*(*w)[base+x].low+t*(*w)[base+y].low;
    (*w)[s].point=(1.-t)*(*w)[base+x].point+t*(*w)[base+y].point;
    (*w)[s].peer=v;
}

fn mutual(w:Work,v:u32)->bool {
    let u=(*w)[base+v].changed;
    return u!=INVALID && (*w)[base+u].changed==v;
}

fn match_curve(w:Work,snap:f32,ctx:WorkgroupContext)->u32 {
    var error=PENDING;
    for (var i=ctx.index;i<count;i+=WORKGROUP_SIZE) {
        let v=vertex(w,i);
        let s=base+v;
        let p=(*w)[s].high;
        let a=(*w)[base+(*w)[s].mapped].high;
        let b=(*w)[base+(*w)[s].successor].high;
        if p.z!=a.z || p.z!=b.z || !(delta(p,a)*delta(p,b)<0.) {error=INCOMPLETE;}
        var best=INVALID;
        var d=snap;
        for (var j=0u;j<count;j++) {
            let u=vertex(w,j);
            let q=(*w)[base+u].high;
            if (v<border)==(u<border) || q.z!=p.z {continue;}
            let e=abs(delta(p,q));
            if e<d || (e==d && u<best) {best=u; d=e;}
        }
        (*w)[s].changed=best;
    }
    storageBarrier();
    for (var i=ctx.index;i<count;i+=WORKGROUP_SIZE) {
        let v=vertex(w,i);
        let s=base+v;
        if mutual(w,v) {
            (*w)[s].peer=(*w)[s].changed;
            continue;
        }
        // Locate missing counterparts on either operand. No need for
        // either bracketing sample to have already found a partner.
        let p=(*w)[s].high;
        var found=false;
        for (var j=0u;j<count;j++) {
            let x=vertex(w,j);
            if (v<border)==(x<border) {continue;}
            let y=(*w)[base+x].successor;
            let a=(*w)[base+x].high;
            let b=(*w)[base+y].high;
            if p.z!=a.z || p.z!=b.z || a.x==b.x {continue;}
            let t=delta(a,p)/delta(a,b);
            if !(t>0. && t<1.) {continue;}
            if found {error=INCOMPLETE; break;}
            found=true;
            split(w,v,x,y,t);
            (*w)[s].peer=spare+v;
        }
        if !found {error=INCOMPLETE;}
    }
    let result=reduce_max_u32(error,ctx);
    storageBarrier();
    return result;
}

fn side(v:u32)->bool {return (v%spare<border)!=(v>=spare);}

// A full nearest search on the live points after every simultaneous
// step. Ties are ambiguous. Never consult boxes from a previous step.
fn closest(w:Work,v:u32,n:u32)->u32 {
    let p=(*w)[base+v].point;
    var best=INVALID;
    var d=1e35;
    for (var j=0u;j<n;j++) {
        let u=vertex(w,j);
        if side(v)==side(u) || (*w)[base+u].live==0u {continue;}
        let q=(*w)[base+u].point-p;
        let e=dot(q,q);
        if e==d {best=INVALID;}
        if e<d {d=e; best=u;}
    }
    return best;
}

// Control for the effect of selecting a consistent ring. No motion,
// splits or collapses. Fit the real pairs only if all are reciprocal.
fn match_strip(w:Work,ctx:WorkgroupContext)->u32 {
    for (var i=ctx.index;i<count;i+=WORKGROUP_SIZE) {
        let v=vertex(w,i);
        (*w)[base+v].changed=closest(w,v,count);
    }
    storageBarrier();
    var error=PENDING;
    for (var i=ctx.index;i<count;i+=WORKGROUP_SIZE) {
        let v=vertex(w,i);
        if !mutual(w,v) {error=INCOMPLETE;continue;}
        (*w)[base+v].peer=(*w)[base+v].changed;
    }
    let failed=reduce_max_u32(error,ctx);
    storageBarrier();
    return failed;
}

// Find a retained sample, allowing up to seven missing counterparts.
// A bracketing edge always refers to the original mesh. Live subintervals
// on that edge are reconstructed from the current virtual samples below.
fn anchor(w:Work,v:u32,forward:bool)->u32 {
    var u=v;
    for (var k=0u;k<8u;k++) {
        let s=base+u;
        u=select((*w)[s].mapped,(*w)[s].successor,forward);
        if mutual(w,u) && (*w)[base+u].changed<spare {return u;}
    }
    return INVALID;
}

// Each original edge can win one split this round, near the middle of
// a stretched live subinterval. A subsequent search can refine it again.
// Atomic priority only schedules edits. The weld still needs a bijection.
fn plan_edit(w:Work,v:u32,short_limit:f32)->u32 {
    let s=base+v;
    (*w)[s].high=vec3f();
    if (*w)[s].live==0u || (*w)[s+spare].live!=0u || mutual(w,v) {return 0u;}
    let a=anchor(w,v,false);
    let b=anchor(w,v,true);
    if a==INVALID || b==INVALID || a==b {return 0u;}
    let x=(*w)[base+a].changed;
    let y=(*w)[base+b].changed;
    if (*w)[base+x].successor!=y && (*w)[base+y].successor!=x {return 0u;}
    let p=(*w)[s].point;
    let da=length(p-(*w)[base+(*w)[s].mapped].point);
    let db=length(p-(*w)[base+(*w)[s].successor].point);
    if short_limit>0. && min(da,db)<=short_limit &&
            a==(*w)[s].mapped && b==(*w)[s].successor {
        (*w)[s].keep=select(b,a,da<=db);
        (*w)[s].live=0u;
        return 1u;
    }
    let d=(*w)[base+b].low-(*w)[base+a].low;
    let t=dot((*w)[s].low-(*w)[base+a].low,d)/dot(d,d);
    if !(t>0. && t<1.) {return 0u;}
    var lo=0.;
    var hi=1.;
    var left=x;
    var right=y;
    for (var k=0u;k<count;k++) {
        let u=spare+vertex(w,k);
        let j=base+u;
        if (*w)[j].live==0u || (*w)[j].next!=x || (*w)[j].mapped!=y {continue;}
        let h=(*w)[j].original.y;
        if h==t {return 0u;}
        if h>lo && h<t {lo=h; left=u;}
        if h<hi && h>t {hi=h; right=u;}
    }
    let len=length((*w)[base+left].point-(*w)[base+right].point);
    if len<=1.5*min(da,db) {return 0u;}
    let score=u32(abs((t-lo)/(hi-lo)-0.5)*65534.);
    atomicMin(&(*w)[base+x].start,(score<<16u)|v);
    (*w)[s].high=vec3f(f32(x),f32(y),t);
    return 0u;
}

fn zipper(w:Work,snap:f32,short_limit:f32,out:ptr<function,SeamReport>,
          ctx:WorkgroupContext)->u32 {
    var previous_open=INVALID;
    // One initial search and up to six motion/remesh/search rounds.
    for (var k=0u;k<=6u;k++) {
        let n=select(count,2u*count,k>0u);
        for (var i=ctx.index;i<n;i+=WORKGROUP_SIZE) {
            let v=vertex(w,i);
            let s=base+v;
            (*w)[s].changed=INVALID;
            if (*w)[s].live!=0u {(*w)[s].changed=closest(w,v,n);}
        }
        storageBarrier();
        var incomplete=0u;
        var moved=0u;
        for (var i=ctx.index;i<n;i+=WORKGROUP_SIZE) {
            let v=vertex(w,i);
            let s=base+v;
            if (*w)[s].live==0u {continue;}
            let u=(*w)[s].changed;
            let paired=mutual(w,v) && (max(u,v)<spare || max(u,v)-min(u,v)==spare);
            (*w)[s].peer=select(INVALID,u,paired);
            incomplete+=u32(!paired);
            // Jacobi update. Limit displacement from the fixed donor,
            // including all preceding steps. Never compound the budget.
            let p=(*w)[s].point;
            var q=p;
            if u!=INVALID {
                let diff=(*w)[base+u].point-p;
                let step=diff*min(0.5,0.125*snap/max(1e-20,length(diff)));
                let d=p+step-(*w)[s].low;
                if dot(d,d)<=snap*snap {q=p+step;}
            }
            (*w)[s].high=q;
            moved+=u32(any(q!=p));
        }
        let missing=reduce_sum_u32(incomplete,ctx);
        let motion=reduce_sum_u32(moved,ctx);
        storageBarrier();
        if k>0u && missing==0u {return PENDING;}
        if k==6u {return LIMIT;}
        for (var i=ctx.index;i<n;i+=WORKGROUP_SIZE) {
            let s=base+vertex(w,i);
            if (*w)[s].live!=0u {(*w)[s].point=(*w)[s].high;}
        }
        storageBarrier();
        for (var i=ctx.index;i<count;i+=WORKGROUP_SIZE) {
            atomicStore(&(*w)[base+vertex(w,i)].start,INVALID);
        }
        storageBarrier();
        var edits=0u;
        for (var i=ctx.index;i<count;i+=WORKGROUP_SIZE) {
            edits+=plan_edit(w,vertex(w,i),short_limit);
        }
        storageBarrier();
        for (var i=ctx.index;i<count;i+=WORKGROUP_SIZE) {
            let v=vertex(w,i);
            let h=(*w)[base+v].high;
            let x=u32(h.x);
            if h.z>0. && (atomicLoad(&(*w)[base+x].start)&65535u)==v {
                split(w,v,x,u32(h.y),h.z);
                edits++;
            }
        }
        let made=reduce_sum_u32(edits,ctx);
        storageBarrier();
        (*out).reserved=k+1u;
        if missing!=0u && made==0u && (motion==0u || missing>=previous_open) {return INCOMPLETE;}
        previous_open=missing;
    }
    return LIMIT;
}

// Local status and sample count. All votes must be visible before
// extraction. The direct matcher consumes the sparse rings as-is.
public fn select_rings(w:Work,side:vec2u,ctx:WorkgroupContext)->vec2u {
    var error=PENDING;
    var local=0u;
    for (var v=ctx.index;v<spare;v+=WORKGROUP_SIZE) {
        let s=base+v;
        let head=atomicLoad(&(*w)[s].head);
        (*w)[s].live=0u;
        if head==INVALID {continue;}
        @if(bench_boundary) {
            (*w)[s].point=(*w)[base+head].original;
            (*w)[s].low=(*w)[s].point;
        }
        var a=INVALID;
        var b=INVALID;
        for (var c=head;c!=INVALID;c=(*w)[base+c].next) {
            if atomicLoad(&(*w)[base+c/3u].touched)==0u || !selected(w,c,side) {continue;}
            if selected(w,following(c),side) && !selected(w,previous(c),side) {
                if b!=INVALID {error=INCOMPLETE;}
                b=(*w)[base+following(c)].id;
            }
            if selected(w,previous(c),side) && !selected(w,following(c),side) {
                if a!=INVALID {error=INCOMPLETE;}
                a=(*w)[base+previous(c)].id;
            }
        }
        if a==INVALID && b==INVALID {continue;}
        if a==INVALID || b==INVALID || a==b {error=INCOMPLETE;}
        (*w)[s].mapped=a;
        (*w)[s].successor=b;
        (*w)[s].live=1u;
        local++;
    }
    return vec2u(error,local);
}

public fn propose(w:Work,snap:f32,short_limit:f32,out:ptr<function,SeamReport>,
                  ctx:WorkgroupContext)->u32 {
    @if(!bench_band) let rings=select_rings(w,vec2u(),ctx);
    @if(bench_band) let rings=selected_band();
    let local=rings.y;
    let scan=inclusive_scan_sum_total(local,ctx);
    count=scan.total;
    let broken=reduce_max_u32(rings.x,ctx);
    @if(bench_ring_probe) {
        let stage=select(select(0u,11u,count>256u),3u,count<6u);
        (*out).checks=16u*count+select(stage,2u,broken!=0u);
        @if(bench_band) {(*out).checks|=rings.z<<20u;}
    }
    if broken!=0u || count<6u {return INCOMPLETE;}
    if count>256u {return LIMIT;}
    var rank=scan.through-local;
    for (var v=ctx.index;v<spare;v+=WORKGROUP_SIZE) {
        if (*w)[base+v].live!=0u {
            (*w)[base+rank].queue=v;
            rank++;
        }
    }
    storageBarrier();
    @if(bench_curve) {
        let failed=parameterize(w,(*out).candidates,ctx);
        if failed!=0u {return failed;}
    }
    for (var i=ctx.index;i<count;i+=WORKGROUP_SIZE) {
        (*w)[base+spare+vertex(w,i)].live=0u;
    }
    storageBarrier();
    @if(bench_curve) {
        (*out).reserved=1u;
        return match_curve(w,snap,ctx);
    }
    @if(bench_strip) return match_strip(w,ctx);
    @if(!bench_curve && !bench_strip) return zipper(w,snap,short_limit,out,ctx);
}

// Link at most seven inserts on the same directed donor edge. Each
// synthetic sample owns its two links. Publish the two ends separately.
public fn bracket(w:Work,v:u32)->vec2u {
    let s=base+spare+v;
    let t=(*w)[s].original.y;
    var lo=0.;
    var hi=1.;
    var prev=INVALID;
    var next=INVALID;
    var length=1u;
    for (var k=0u;k<count;k++) {
        let u=vertex(w,k);
        let j=base+spare+u;
        if u==v || (*w)[base+u].peer!=spare+u || (*w)[j].next!=(*w)[s].next ||
               (*w)[j].mapped!=(*w)[s].mapped {continue;}
        let h=(*w)[j].original.y;
        length++;
        if h==t {return vec2u(INVALID);}
        if length>7u {return vec2u(INVALID,LIMIT);}
        if h>lo && h<t {lo=h; prev=spare+u;}
        if h<hi && h>t {hi=h; next=spare+u;}
    }
    (*w)[s].keep=prev;
    (*w)[s].kind=next;
    return vec2u(u32(prev==INVALID),u32(next==INVALID));
}
