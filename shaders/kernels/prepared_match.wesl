// Only box candidates have been generated. Search their incident
// features for a correspondence. Only the curve experiment constructs
// intersection points in this kernel.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;
import nibe_gpu::collectives::reduce::{reduce_sum_u32,reduce_max_f32,reduce_max_u32};
import super::super::workgroup::layout::INVALID;
import super::super::workgroup::prepared::{PreparedDesc,FaceFeatures};
import super::super::workgroup::projection::{SourceTriangle,HIT,source_triangle};
import super::super::workgroup::triangle::point_supported;
import super::super::workgroup::cuts::feature_id;
import super::super::workgroup::seam_boundary::{begin_boundary,observe,select_rings,propose,bracket};
import super::super::workgroup::seam_strips::{elect,strip_passes};
@if(bench_band)
import super::super::workgroup::seam_band::{build_band,selected_band};
@if(bench_reach)
import super::super::workgroup::seam_band::distances;
import super::super::workgroup::contact::{triangle_contact,DISJOINT,CONTACT};
import super::super::workgroup::pair::{PairReport,CANDIDATES,pair_current};
import super::super::workgroup::cleanup::{following,previous};
import super::super::workgroup::edit_guards::{Options,aligned,sign_on,Sample,sample_at,agrees};
import super::super::workgroup::seam::{Slot,SeamReport,PAIRED,SHORT,SIMPLIFY,INSERT,MAX_FAN,MAX_ROWS,
    PENDING,NO_CANDIDATE,INCOMPLETE,DISTORTION,PROTECTED,LIMIT};

@group(0) @binding(0) var<storage,read> descs: array<PreparedDesc>;
@group(0) @binding(1) var<storage,read> triangles: array<SourceTriangle>;
@group(0) @binding(2) var<storage,read> features: array<FaceFeatures>;
@group(0) @binding(3) var<storage,read> prior: array<PairReport>;
@group(0) @binding(4) var<storage,read> pairs: array<vec2u>;
@group(0) @binding(5) var<storage,read> options: Options;
@group(0) @binding(6) var<storage,read_write> work: array<Slot>;
@group(0) @binding(7) var<storage,read_write> reports: array<SeamReport>;

// With no benchmark switches this is the complete-weld path. Both
// shaders use packed children, and each contact strip elects its sides.
// The former single-sample layout is a measurement control only.
@if(bench_single && (!bench_no_ring || bench_boundary || bench_rounds)) const_assert false;
@if((bench_boundary || bench_curve) && !bench_no_ring) const_assert false;
@if(bench_inner && !bench_global) const_assert false;
@if(bench_strip_trace && (bench_no_ring || bench_global || bench_loops)) const_assert false;
@if(bench_strip_one && !bench_strip_trace) const_assert false;
// The zip pass ignores failed proposals and clears their reserved
// word. Pending proposals keep the ordinary residual contact count.
@if(bench_match_trace && (!bench_loops || bench_no_ring || bench_single)) const_assert false;
@if(bench_ring_probe && (bench_loops || bench_single || bench_curve)) const_assert false;
@if((bench_reach || bench_static_band) && !bench_band) const_assert false;
@if(bench_band && (!bench_ring_probe || bench_global || bench_inner)) const_assert false;

var<private> base: u32;
var<private> na: u32;
var<private> start_a: u32;
var<private> start_b: u32;

fn source(i:u32) -> u32 { return select(start_a+i,start_b+(i-na),i>=na); }
fn head(v:u32) -> u32 { return atomicLoad(&work[base+v].head); }
fn degree(v:u32) -> u32 { return atomicLoad(&work[base+v].degree); }
fn next(c:u32) -> u32 { return work[base+c].next; }
fn id(c:u32) -> u32 { return work[base+c].id; }
fn pos(v:u32) -> vec3f { return work[base+head(v)].original; }
fn partner(v:u32) -> u32 {
    let best = atomicLoad(&work[base+v].best);
    return select(best&65535u,INVALID,best==INVALID);
}
fn reciprocal(v:u32) -> bool {
    let u=partner(v);
    return u!=INVALID && partner(u)==v;
}

// A proposed contraction may only remove a redundant neighbor of
// a retained sample. Check the intersection of both endpoint links.
fn neighbor(v:u32,u:u32) -> bool {
    for (var c=head(v);c!=INVALID;c=next(c)) {
        if id(following(c))==u { return true; }
    }
    return false;
}
fn contractible(v:u32,u:u32) -> bool {
    var overlaps=0u;
    var a=INVALID;
    var b=INVALID;
    for (var c=head(v);c!=INVALID;c=next(c)) {
        let q=id(following(c));
        let r=id(previous(c));
        if q==u {a=r;}
        if r==u {b=q;}
        if neighbor(u,q) {overlaps++;}
    }
    if a==b || max(a,b)==INVALID || overlaps!=2u {return false;}
    for (var c=head(v);c!=INVALID;c=next(c)) {
        let x=id(following(c));
        let y=id(previous(c));
        if min(x,y)!=min(a,b) || max(x,y)!=max(a,b) {continue;}
        for (var j=head(u);j!=INVALID;j=next(j)) {
            let s=id(following(j));
            let t=id(previous(j));
            if min(s,t)==min(a,b) && max(s,t)==max(a,b) {return false;}
        }
    }
    return true;
}

fn read_sample(c:u32)->Sample {
    var w=vec3f();
    w[c%3u]=1.;
    return sample_at(options.data[base/6u+c/3u],w,false);
}
fn locked(v:u32,u:u32)->bool {
    if options.protect==0u {return false;}
    for (var c=head(v);c!=INVALID;c=next(c)) {
        let a=read_sample(c);
        for (var j=head(u);j!=INVALID;j=next(j)) {
            if !agrees(a,read_sample(j),options.uv,options.normal) {return true;}
        }
    }
    return false;
}
fn seam_smooth(v:u32,cosine:f32)->bool {
    for (var c=head(v);c!=INVALID;c=next(c)) {
        for (var j=head(v);j!=INVALID;j=next(j)) {
            if j<c && !aligned(triangles[source(c/3u)],triangles[source(j/3u)],cosine) {
                return false;
            }
        }
    }
    return true;
}

// Try projecting each endpoint onto the opposite support planes.
// Choose the least drift across BOTH stars, preserving an existing
// sharp crease whenever a planar slide is available. A single writer
// computes the shared position, so both sides use identical bits.
fn residual(v:u32,p:vec3f)->f32 {
    let d=p-pos(v);
    var worst=0.;
    for (var c=head(v);c!=INVALID;c=next(c)) {
        worst=max(worst,abs(dot(d,normalize(triangles[source(c/3u)].area))));
    }
    return worst;
}
fn project_pair(a:u32,b:u32)->vec3f {
    var best=vec3f();
    var error=1e35;
    var step=1e35;
    var winner=INVALID;
    for (var side=0u;side<2u;side++) {
        let x=select(a,b,side!=0u);
        let y=select(b,a,side!=0u);
        let p=pos(x);
        let q=pos(y);
        for (var c=head(y);c!=INVALID;c=next(c)) {
            let n=normalize(triangles[source(c/3u)].area);
            let distance=dot(q-p,n);
            let z=p+distance*n;
            if !point_supported(z) {continue;}
            let d=dot(z-p,z-p);
            if max(d,dot(z-q,z-q))>options.snap*options.snap {continue;}
            let e=max(residual(x,z),residual(y,z));
            if e<error || (e==error && (d<step || (d==step && c<winner))) {
                best=z;
                error=e;
                step=d;
                winner=c;
            }
        }
    }
    // No feasible projection. The distortion test will refuse this pair.
    if winner==INVALID {return vec3f(1e35);}
    return best;
}

// An inverse edge split is a poor anchor for a match. Prefer the
// endpoints of such short intervals. Break distance ties in favor
// of a crease, then by stable source ID. This is a search heuristic.
fn priority(v:u32,d2:f32,radius:f32)->u32 {
    let rank=work[base+v].queue;
    let spare=rank==2u && d2>0.;
    let flat=rank!=0u;
    return (u32(spare)<<31u) | (u32(min(1.,d2/radius)*16382.)<<17u) | (u32(flat)<<16u) | v;
}

@if(!bench_no_ring)
fn ring_edge(v:u32,u:u32)->bool {
    return work[base+v].live!=0u &&
        (work[base+v].mapped==u || work[base+v].successor==u);
}

// A surplus vertex lies between the two retained samples of a broken
// interval. Their partners must already form one edge on the other side.
fn interval(v:u32)->vec2u {
    var a=INVALID;
    var b=INVALID;
    for (var c=head(v);c!=INVALID;c=next(c)) {
        let u=id(following(c));
        @if(!bench_no_ring) if !ring_edge(v,u) {continue;}
        if !reciprocal(u) {continue;}
        if b!=INVALID {return vec2u(INVALID);}
        b=a;
        a=u;
    }
    if b==INVALID || neighbor(a,b) || !neighbor(partner(a),partner(b)) {return vec2u(INVALID);}
    @if(!bench_no_ring) if !ring_edge(partner(a),partner(b)) {return vec2u(INVALID);}
    let x=pos(v)-pos(a);
    let y=pos(v)-pos(b);
    // The triangle on either side of the interval can also supply a
    // common neighbor. Only a sample along the interval is eligible.
    if dot(normalize(x),normalize(y)) > -0.98 {return vec2u(INVALID);}
    let da=dot(x,x);
    let db=dot(y,y);
    return select(vec2u(b,a),vec2u(a,b),da<db || (da==db && a<b));
}

fn discover(i:u32,j:u32)->u32 {
    let a=triangles[source(i)];
    let b=triangles[source(j)];
    let relation=triangle_contact(a,b,vec3u(),vec3u(),false);
    if relation==DISJOINT {return 0u;}
    if relation!=CONTACT {return 2u;}
    atomicStore(&work[base+i].touched,1u);
    atomicStore(&work[base+j].touched,1u);
    vote(i,j,false);
    return 1u;
}

// Both vertices can travel snap. Keep the
// unchanged individual budgets in project_pair and final staging.
fn radius_squared()->f32 {
    @if(!bench_narrow_snap) return 4.*options.snap*options.snap;
    @if(bench_narrow_snap) return options.snap*options.snap;
}

fn vote(i:u32,j:u32,filtered:bool) {
    let radius=radius_squared();
    for (var k=0u;k<3u;k++) {
        let v=id(3u*i+k);
        @if(!bench_no_ring) if filtered && work[base+v].live==0u {continue;}
        let p=work[base+3u*i+k].original;
        for (var l=0u;l<3u;l++) {
            let u=id(3u*j+l);
            @if(!bench_no_ring) if filtered && work[base+u].live==0u {continue;}
            let d=p-work[base+3u*j+l].original;
            let d2=dot(d,d);
            if d2>radius {continue;}
            // Quantization only orders proposals. Recheck true travel.
            // A corner can be closer to a sample just around the bend
            // than to its mate. Rank unlike turns as spare candidates.
            @if(!bench_no_ring && !bench_no_turn) let penalty=u32(filtered && d2>0. &&
                work[base+v].changed!=work[base+u].changed)<<31u;
            @if(bench_no_ring || bench_no_turn) let penalty=0u;
            atomicMin(&work[base+v].best,priority(u,d2,radius)|penalty);
            atomicMin(&work[base+u].best,priority(v,d2,radius)|penalty);
        }
    }
}

// The initial unrestricted reciprocal pairs vote for one side per
// operand. A split decision along a loop can alternate between two
// rings and break its connectivity. Prefer the inner side on a tie.
@if(bench_global && !bench_inner)
fn chosen_sides(ctx:WorkgroupContext)->vec2u {
    var outside=vec2u();
    var pairs_found=0u;
    for (var v=ctx.index;v<3u*na;v+=WORKGROUP_SIZE) {
        if !reciprocal(v) {continue;}
        outside.x+=atomicLoad(&work[base+v].start);
        outside.y+=atomicLoad(&work[base+partner(v)].start);
        pairs_found++;
    }
    let total=reduce_sum_u32(pairs_found,ctx);
    let a=reduce_sum_u32(outside.x,ctx);
    let b=reduce_sum_u32(outside.y,ctx);
    return vec2u(u32(2u*a>total),u32(2u*b>total));
}

// If both sides are missing a single partner between the same two
// anchors, ring adjacency can supply a unique candidate even when
// its own incident triangles did not meet. Require a two-way choice.
@if(!bench_no_ring && !bench_no_bridge)
fn between_anchors(v:u32)->u32 {
    if reciprocal(v) {return INVALID;}
    let a=work[base+v].mapped;
    let b=work[base+v].successor;
    if !reciprocal(a) || !reciprocal(b) {return INVALID;}
    let x=partner(a);
    let y=partner(b);
    var found=INVALID;
    for (var j=0u;j<2u;j++) {
        let u=select(work[base+x].mapped,work[base+x].successor,j!=0u);
        if !ring_edge(u,y) || reciprocal(u) {continue;}
        let d=pos(v)-pos(u);
        if dot(d,d)>radius_squared() {continue;}
        if found!=INVALID {return INVALID;}
        found=u;
    }
    return found;
}

fn directed(a:u32,b:u32)->u32 {
    for (var c=head(a);c!=INVALID;c=next(c)) {
        if id(following(c))==b {return c;}
    }
    return INVALID;
}

// Keep the extra sample if it cannot be removed. Transfer its position
// along the interval to the paired edge. The two incident triangles
// of that edge share one synthetic endpoint and complementary weights.
fn insert_sample(v:u32,ends:vec2u,n:u32)->u32 {
    let a=ends.x;
    let b=ends.y;
    let x=partner(a);
    let y=partner(b);
    let forward=directed(x,y);
    let backward=directed(y,x);
    if forward==INVALID || backward==INVALID {return INCOMPLETE;}
    let d=pos(b)-pos(a);
    var t=dot(pos(v)-pos(a),d)/dot(d,d);
    if !(t>0. && t<1.) {return INCOMPLETE;}
    let p=work[base+a].point;
    let q=work[base+b].point;
    @if(!bench_no_ring && !bench_keep_fraction) {
        // A short edge may be too far from its fitted anchor to retire.
        // Give its two children more even spacing where both donors
        // can reach. Keep the original fraction on protected inputs.
        let side=pos(v)-pos(a);
        if options.protect==0u && options.short_limit>0. &&
                dot(side,side)<=options.short_limit*options.short_limit {
            for (var cut=0.5;cut>=0.125 && cut>t;cut*=0.5) {
                let z=p+cut*(q-p);
                let u=z-pos(v);
                let w=z-((1.-cut)*pos(x)+cut*pos(y));
                if point_supported(z) && max(dot(u,u),dot(w,w))<=options.snap*options.snap {
                    t=cut;
                    break;
                }
            }
        }
    }
    let z=p+t*(q-p);
    let travel=z-pos(v);
    if !point_supported(z) || dot(travel,travel)>options.snap*options.snap {return DISTORTION;}
    // Measure from the actual interpolated donor as well. Rounding the
    // weights and the position can cost more than either endpoint moved.
    let weights=vec2f(1.-t,t);
    let delta=z-(weights.x*pos(x)+weights.y*pos(y));
    let squared=dot(delta,delta);
    if squared>options.snap*options.snap {return DISTORTION;}
    if any(z!=pos(v)) && locked(v,v) {return PROTECTED;}
    let f=source(forward/3u);
    let edge=feature_id(features[f],f,7u^(1u<<(previous(forward)%3u)));
    if edge==INVALID {return INCOMPLETE;}
    let other=3u*n+v;
    let slot=base+other;
    work[base+v].kind=INSERT;
    work[base+v].peer=other;
    work[base+v].point=z;
    work[slot].peer=v;
    work[slot].id=edge;
    work[slot].next=x;
    work[slot].original=vec3f(weights,squared);
    work[slot].point=z;
    @if(bench_single) work[slot].keep=other;
    @if(!bench_single) {
        work[slot].kind=INVALID;
        work[slot].keep=INVALID;
    }
    let a0=atomicExchange(&work[base+3u*n+forward].best,other);
    let b0=atomicExchange(&work[base+3u*n+backward].best,other);
    if a0!=INVALID || b0!=INVALID {return INCOMPLETE;}
    return PENDING;
}

// Match up to seven surplus samples along one edge. The historical
// rounds control only changes placement. The owner of x->y walks
// the other surface. Unrelated or branching walks cannot publish a weld.
@if(bench_rounds) @id(1005) override ROUNDS:u32=0u;
@if(!bench_rounds) const ROUNDS:u32=0u;
@if(!bench_single)
fn chain(forward:u32,n:u32,budget:ptr<function,u32>)->vec2u {
    let x=id(forward);
    let y=id(following(forward));
    if x>=y || !reciprocal(x) || !reciprocal(y) {return vec2u();}
    @if(!bench_no_ring) if !ring_edge(x,y) {return vec2u();}
    let a=partner(x);
    let b=partner(y);
    if neighbor(a,b) {return vec2u();}
    var path:array<u32,9>;
    var params:array<f32,9>;
    path[0]=a;
    let axis=pos(b)-pos(a);
    let length2=dot(axis,axis);
    var last=0u;
    var progress=0.;
    while last<8u {
        let v=path[last];
        let cost=degree(v);
        if cost>*budget {return vec2u(LIMIT,0u);}
        *budget-=cost;
        var found=INVALID;
        var at=0.;
        for (var c=head(v);c!=INVALID;c=next(c)) {
            let u=id(following(c));
            @if(!bench_no_ring) if !ring_edge(v,u) {continue;}
            if u!=b && reciprocal(u) {continue;}
            let t=select(dot(pos(u)-pos(a),axis)/length2,1.,u==b);
            if !(t>progress && (t<1. || u==b)) {continue;}
            if !(dot(normalize(pos(u)-pos(v)),normalize(axis))>=0.98) {continue;}
            // Even the terminal hop must be unique. Incident-list order
            // follows atomic insertion order, which can vary across runs.
            if found!=INVALID {return vec2u();}
            found=u;
            at=t;
        }
        if found==INVALID {return vec2u();}
        last++;
        path[last]=found;
        progress=at;
        if found==b {break;}
    }
    if last<3u || path[last]!=b {return vec2u();}
    let backward=directed(y,x);
    let f=source(forward/3u);
    let edge=feature_id(features[f],f,7u^(1u<<(previous(forward)%3u)));
    if backward==INVALID || edge==INVALID {return vec2u(INCOMPLETE,0u);}

    // Direct transfer uses the original bracket for every point. With
    // rounds, each open bracket splits at its median. Only the following
    // round can use that new anchor. Never project from a moved donor.
    params[last]=1.;
    var open=last-1u;
    for (var round=0u;round<max(1u,ROUNDS) && open!=0u;round++) {
        var lo=0u;
        while lo<last {
            var hi=lo+1u;
            while hi<last && params[hi]==0. {hi++;}
            for (var j=lo+1u;j<hi;j++) {
                if ROUNDS!=0u && j!=(lo+hi)/2u {continue;}
                let start=pos(path[lo]);
                let d=pos(path[hi])-start;
                let local=dot(pos(path[j])-start,d)/dot(d,d);
                let t=params[lo]+local*(params[hi]-params[lo]);
                if !(t>params[lo] && t<params[hi]) {return vec2u(INCOMPLETE,0u);}
                params[j]=t;
                open--;
            }
            lo=hi;
        }
    }
    if open!=0u {return vec2u(INCOMPLETE,0u);}
    let p=work[base+a].point;
    let q=work[base+b].point;
    for (var j=1u;j<last;j++) {
        let v=path[j];
        if atomicExchange(&work[base+v].start,1u)!=0u {return vec2u(INCOMPLETE,0u);}
        let t=params[j];
        if t<=params[j-1u] {return vec2u(INCOMPLETE,0u);}
        let z=p+t*(q-p);
        let travel=z-pos(v);
        let weights=vec2f(1.-t,t);
        let delta=z-(weights.x*pos(x)+weights.y*pos(y));
        let squared=dot(delta,delta);
        if !point_supported(z) || max(squared,dot(travel,travel))>options.snap*options.snap {
            return vec2u(DISTORTION,0u);
        }
        let cost=degree(v)*degree(v);
        if cost>*budget {return vec2u(LIMIT,0u);}
        *budget-=cost;
        if any(z!=pos(v)) && locked(v,v) {return vec2u(PROTECTED,0u);}
        let other=3u*n+v;
        let slot=base+other;
        work[base+v].kind=INSERT;
        work[base+v].peer=other;
        work[base+v].point=z;
        work[slot].peer=v;
        work[slot].id=edge;
        work[slot].next=x;
        work[slot].original=vec3f(weights,squared);
        work[slot].point=z;
        // Synthetic slots reuse kind/keep for next/previous. The
        // opposite uses of the edge share all positions and weights.
        work[slot].kind=select(3u*n+path[j+1u],INVALID,j+1u==last);
        work[slot].keep=select(3u*n+path[j-1u],INVALID,j==1u);
    }
    atomicStore(&work[base+3u*n+forward].best,3u*n+path[1]);
    atomicStore(&work[base+3u*n+backward].best,3u*n+path[last-1u]);
    return vec2u(PENDING,last-1u);
}

@if(!bench_single)
fn advance(mid:u32,x:u32)->u32 {
    let s=base+mid;
    return select(work[s].keep,work[s].kind,x==work[s].next);
}

fn stage_triangle(i:u32,row:u32,ids:vec3u,flat:bool)->bool {
    let old=triangles[source(i)];
    let a=work[base+ids.x].point;
    let b=work[base+ids.y].point;
    let c=work[base+ids.z].point;
    let slot=base+row;
    work[slot].low=min(a,min(b,c));
    work[slot].high=max(a,max(b,c));
    for (var k=0u;k<3u;k++) {work[base+3u*row+k].mapped=ids[k];}
    let updated=source_triangle(a,b,c);
    let normal=abs(old.area);
    let axis=select(select(2u,1u,normal.y>=normal.z),0u,normal.x>=max(normal.y,normal.z));
    let sign=sign_on(old,axis);
    return updated.kind==HIT && sign!=0i && sign_on(updated,axis)==sign &&
           aligned(old,updated,options.turn) && (!flat || aligned(old,updated,options.flat));
}

// Convert a whole-boundary proposal into the same guarded source edits
// as the interval experiment. The moving points are search hints only.
// Fit the final real pairs to both original stars before interpolating.
@if(bench_boundary)
fn whole(n:u32,out:ptr<function,SeamReport>,ctx:WorkgroupContext)->u32 {
    let failure=propose(&work,options.snap,options.short_limit,out,ctx);
    if scratch_max_missing(ctx)!=0u {return LIMIT;}
    var error=PENDING;
    var paired=0u;
    var vetoes=0u;
    var short=0u;
    var inserted=0u;
    for (var v=ctx.index;v<3u*n;v+=WORKGROUP_SIZE) {
        let s=base+v;
        let u=work[s].peer;
        if work[s].keep!=v {short++; continue;}
        // On a stalled round also count any virtual splits which never
        // acquired reciprocal partners. Spare slots belong to samples
        // only after extraction and parameterization have succeeded.
        if failure!=PENDING && (*out).reserved!=0u && work[s].live!=0u && work[s+3u*n].live!=0u {
            inserted++;
            continue;
        }
        if u==INVALID {continue;}
        if u>=3u*n {inserted++; continue;}
        if v>=3u*na {continue;}
        paired++;
        if failure!=PENDING {continue;}
        let z=project_pair(v,u);
        if !point_supported(z) {error=max(error,DISTORTION); continue;}
        if (any(pos(v)!=z) && locked(v,v)) || (any(pos(u)!=z) && locked(u,u)) {
            vetoes++;
            error=PROTECTED;
            continue;
        }
        work[s].point=z;
        work[base+u].point=z;
        work[s].kind=PAIRED;
        work[base+u].kind=PAIRED;
    }
    (*out).paired=reduce_sum_u32(paired,ctx);
    (*out).short=reduce_sum_u32(short,ctx);
    (*out).inserted=reduce_sum_u32(inserted,ctx);
    storageBarrier();
    if failure!=PENDING {return failure;}
    for (var v=ctx.index;v<3u*n;v+=WORKGROUP_SIZE) {
        let s=base+v;
        let u=work[s].keep;
        if u!=v {
            if !contractible(v,u) || !seam_smooth(v,options.turn) || work[base+u].keep!=u {
                error=max(error,INCOMPLETE);
            }
            if locked(v,v) || locked(v,u) || locked(u,u) {vetoes++; error=PROTECTED;}
            work[s].kind=SHORT;
            continue;
        }
        let peer=work[s].peer;
        if peer==INVALID || peer<3u*n {continue;}
        let j=base+peer;
        let x=work[j].next;
        let y=work[j].mapped;
        let forward=directed(x,y);
        let backward=directed(y,x);
        if peer!=3u*n+v || work[j].peer!=v || forward==INVALID || backward==INVALID ||
                work[base+x].keep!=x || work[base+y].keep!=y {
            error=max(error,INCOMPLETE);
            continue;
        }
        // A zipper split must still lie between retained real pairs.
        // Both projected endpoints are immutable during interpolation.
        @if(!bench_curve) if work[base+x].peer>=3u*n || work[base+y].peer>=3u*n {
            error=max(error,INCOMPLETE);
            continue;
        }
        let f=source(forward/3u);
        let edge=feature_id(features[f],f,7u^(1u<<(previous(forward)%3u)));
        let ends=bracket(&work,v);
        if ends.y==LIMIT {error=LIMIT;continue;}
        if edge==INVALID || ends.x==INVALID {error=max(error,INCOMPLETE);continue;}
        if ends.x!=0u && atomicExchange(&work[base+3u*n+forward].best,peer)!=INVALID {
            error=max(error,INCOMPLETE);
        }
        if ends.y!=0u && atomicExchange(&work[base+3u*n+backward].best,peer)!=INVALID {
            error=max(error,INCOMPLETE);
        }
        work[j].id=edge;
        work[s].kind=INSERT;
    }
    storageBarrier();
    for (var v=ctx.index;v<3u*n;v+=WORKGROUP_SIZE) {
        let s=base+v;
        if work[s].kind!=INSERT {continue;}
        let j=s+3u*n;
        @if(bench_curve) let z=work[s].point;
        @if(!bench_curve) let a=work[base+work[j].next].point;
        @if(!bench_curve) let b=work[base+work[j].mapped].point;
        @if(!bench_curve) let z=a+work[j].original.y*(b-a);
        if !point_supported(z) {error=max(error,DISTORTION);continue;}
        if any(pos(v)!=z) && locked(v,v) {vetoes++; error=PROTECTED;}
        let d=z-work[j].low;
        work[j].original.z=dot(d,d);
        work[j].point=z;
        work[s].point=z;
    }
    (*out).vetoes=reduce_sum_u32(vetoes,ctx);
    let verdict=reduce_max_u32(error,ctx);
    storageBarrier();
    if scratch_max_missing(ctx)!=0u {return LIMIT;}
    return verdict;
}

fn match_pair(m:u32,ctx:WorkgroupContext)->SeamReport {
    let r=prior[m];
    var out:SeamReport;
    out.candidates=r.count;
    out.status=NO_CANDIDATE;
    let cap=arrayLength(&work)/(6u*arrayLength(&prior));
    base=6u*m*cap;
    let job=r.job;
    if r.status!=CANDIDATES || job.a==job.b || options.snap==0. || r.count==0u ||
            !pair_current(job,&descs) {return out;}
    let a=descs[job.a].capture;
    let b=descs[job.b].capture;
    na=a.faces;
    start_a=a.base;
    start_b=b.base;
    // Use uniform descriptor reads for decisions before collectives.
    // Module-private state is per invocation for WGSL uniformity.
    let n=a.faces+b.faces;
    out.faces_a=a.faces;
    out.faces_b=b.faces;
    if n>min(cap,MAX_ROWS) || r.count>262144u ||
            a.source.vertices>3u*a.faces || b.source.vertices>3u*b.faces {out.status=LIMIT;return out;}
    @if(bench_boundary || !bench_no_ring) {
        begin_boundary(base,na,n);
        @if(bench_curve) if r.count>3u*n {out.status=LIMIT;return out;}
    }
    @if(!bench_no_ring) {
        // One bit per box candidate in the unused zip valence field.
        // The certifier initializes its own valences after matching.
        let words=(r.count+31u)/32u;
        if words>6u*n {out.status=LIMIT;return out;}
        for (var j=ctx.index;j<words;j+=WORKGROUP_SIZE) {
            atomicStore(&work[base+j].valence,0u);
        }
    }
    for (var v=ctx.index;v<3u*n;v+=WORKGROUP_SIZE) {
        let slot=base+v;
        // The second half holds one possible split per incident face
        // and synthetic vertex IDs local to this job.
        atomicStore(&work[slot+3u*n].best,INVALID);
        work[slot+3u*n].peer=INVALID;
        atomicStore(&work[slot].head,INVALID);
        atomicStore(&work[slot].best,INVALID);
        atomicStore(&work[slot].degree,0u);
        atomicStore(&work[slot].touched,0u);
        work[slot].peer=INVALID;
        @if(!bench_single) atomicStore(&work[slot].start,0u);
        work[slot].keep=v;
        work[slot].kind=0u;
    }
    storageBarrier();
    var error=0u;
    for (var i=ctx.index;i<n;i+=WORKGROUP_SIZE) {
        let t=triangles[source(i)];
        let p=array(t.a,t.b,t.c);
        let ids=features[source(i)].vertices;
        for (var k=0u;k<3u;k++) {
            let c=3u*i+k;
            let v=ids[k]+select(0u,3u*na,i>=na);
            if ids[k]>=select(a.source.vertices,b.source.vertices,i>=na) {error=LIMIT;continue;}
            work[base+c].id=v;
            work[base+c].original=p[k];
            work[base+c].next=atomicExchange(&work[base+v].head,c);
            if atomicAdd(&work[base+v].degree,1u)>=MAX_FAN {error=LIMIT;}
        }
    }
    storageBarrier();
    let invalid=reduce_max_u32(error,ctx);
    if scratch_max_missing(ctx)!=0u || invalid!=0u {out.status=LIMIT;return out;}
    @if(!bench_boundary)
    // Cache the tie break per source vertex, outside the candidate loop.
    for (var v=ctx.index;v<3u*n;v+=WORKGROUP_SIZE) {
        if head(v)==INVALID {continue;}
        var anchor=head(v);
        for (var c=head(v);c!=INVALID;c=next(c)) {anchor=min(anchor,c);}
        let normal=normalize(triangles[source(anchor/3u)].area);
        var cosine=1.;
        for (var c=head(v);c!=INVALID;c=next(c)) {
            cosine=min(cosine,dot(normal,normalize(triangles[source(c/3u)].area)));
        }
        work[base+v].queue=select(u32(cosine>=0.98),2u,degree(v)==4u && cosine>=0.9999);
    }
    storageBarrier();
    var hits=0u;
    for (var p=ctx.index;p<r.count;p+=WORKGROUP_SIZE) {
        let ids=pairs[r.base+p];
        @if(!bench_boundary && bench_no_ring) let hit=discover(ids.x,na+ids.y);
        @if(bench_boundary || !bench_no_ring) let hit=observe(&work,p,ids,
            triangles[source(ids.x)],triangles[start_b+ids.y],
            features[source(ids.x)],features[start_b+ids.y],r.units);
        @if(!bench_no_ring) if hit==1u {
            @if(!bench_inner) vote(ids.x,na+ids.y,false);
            atomicOr(&work[base+p/32u].valence,1u<<(p%32u));
        }
        if hit==2u {error=INCOMPLETE;}
        hits+=u32(hit==1u);
    }
    out.contacts=reduce_sum_u32(hits,ctx);
    let failed=reduce_max_u32(error,ctx);
    storageBarrier();
    if scratch_max_missing(ctx)!=0u {out.status=LIMIT;return out;}
    if failed!=0u || out.contacts==0u {
        @if(bench_match_trace || bench_ring_probe) {out.reserved=1u;}
        out.status=INCOMPLETE;return out;
    }
    @if(bench_band) {
        build_band(&work,base,na,n,&triangles,vec2u(start_a,start_b),ctx);
        @if(bench_reach) if out.contacts!=0u {
            // The reach probe always refuses and emits no geometry.
            out.status=INCOMPLETE;
            let band=selected_band();
            if band.x!=PENDING || scratch_max_missing(ctx)!=0u {return out;}
            let gap=distances(&work,na,n,ctx);
            if scratch_max_missing(ctx)!=0u {return out;}
            // Quantize downward for readback only. Missing and oversize
            // rims have separate sentinels.
            let q=select(vec4u(clamp(10000.*gap,vec4f(),vec4f(65533.))),
                         select(vec4u(65535u),vec4u(65534u),gap<vec4f(-1.)),gap<vec4f());
            out.checks=q.x|(q.y<<16u);
            out.reserved=q.z|(q.w<<16u);
            out.max_move=f32(band.z+1u);
            return out;
        }
    }
    @if(!bench_no_ring) {
        // Finish all incident plane votes before ranking. Replay only
        // the original contacting pairs, without another contact test.
        @if(!bench_global && !bench_band) {
            let decision=elect(&work,&pairs,r,base,na,n,ctx);
            @if(bench_strip_trace) out.reserved=strip_passes();
            if scratch_max_missing(ctx)!=0u || decision!=PENDING {out.status=LIMIT;return out;}
        }
        @if(!bench_inner && bench_global) let sides=chosen_sides(ctx);
        @if(bench_inner || !bench_global) let sides=vec2u();
        @if(!bench_band) let rings=select_rings(&work,sides,ctx);
        @if(bench_band) let rings=selected_band();
        @if(bench_ring_probe) {
            out.checks=16u*reduce_sum_u32(rings.y,ctx);
            @if(bench_band) {out.checks|=rings.z<<20u;}
        }
        let broken=reduce_max_u32(rings.x,ctx);
        storageBarrier();
        if scratch_max_missing(ctx)!=0u {out.status=LIMIT;return out;}
        if broken!=0u {
            @if(bench_match_trace || bench_ring_probe) {out.reserved=2u;}
            out.status=broken;return out;
        }
        // Exterior marks are dead. The chain pass uses start for
        // exclusive claims, including on an elected outer ring.
        for (var v=ctx.index;v<3u*n;v+=WORKGROUP_SIZE) {
            let s=base+v;
            @if(!bench_inner) atomicStore(&work[s].best,INVALID);
            if work[s].live==0u {continue;}
            atomicStore(&work[s].start,0u);
            @if(!bench_no_turn) {
                let incoming=pos(v)-pos(work[s].mapped);
                let outgoing=pos(work[s].successor)-pos(v);
                work[s].changed=u32(dot(normalize(incoming),normalize(outgoing))<0.5);
            }
        }
        storageBarrier();
        for (var p=ctx.index;p<r.count;p+=WORKGROUP_SIZE) {
            if (atomicLoad(&work[base+p/32u].valence)&(1u<<(p%32u)))==0u {continue;}
            let ids=pairs[r.base+p];
            @if(!bench_global && !bench_band) if work[base+3u*n+ids.x].mapped>1u {continue;}
            vote(ids.x,na+ids.y,true);
        }
        storageBarrier();
        @if(!bench_no_bridge) {
            // All votes are now fixed. Reuse the turn flag for one
            // parallel proposal per vertex, then publish mutual pairs.
            for (var v=ctx.index;v<3u*n;v+=WORKGROUP_SIZE) {
                if work[base+v].live!=0u {work[base+v].changed=between_anchors(v);}
            }
            storageBarrier();
            for (var v=ctx.index;v<3u*n;v+=WORKGROUP_SIZE) {
                if work[base+v].live==0u {continue;}
                let u=work[base+v].changed;
                if u!=INVALID && work[base+u].changed==v {atomicStore(&work[base+v].best,u);}
            }
            storageBarrier();
        }
    }
    @if(bench_boundary) {
        let decision=whole(n,&out,ctx);
        if decision!=PENDING {
            @if(bench_ring_probe) {
                // Only after whole() finishes reading its round counter.
                out.reserved=select(9u,10u,out.reserved!=0u);
                if out.checks%16u==2u {out.reserved=2u;}
                if out.checks%16u==3u {out.reserved=3u;}
                if out.checks%16u==11u {out.reserved=11u;}
            }
            out.status=decision;return out;
        }
    }
    @if(!bench_boundary) {
    var count=0u;
    var vetoes=0u;
    // Charge the nested incident-face loops to the lane doing them.
    // Projecting against both stars and comparing both sets of attributes
    // each cost at most the squared sum of the degrees.
    var budget=262144u;
    for (var v=ctx.index;v<3u*na;v+=WORKGROUP_SIZE) {
        if !reciprocal(v) {continue;}
        let u=partner(v);
        let size=degree(v)+degree(u);
        let cost=2u*size*size;
        if cost>budget {error=LIMIT;break;}
        budget-=cost;
        let z=project_pair(v,u);
        if !point_supported(z) {error=DISTORTION;continue;}
        if (any(pos(v)!=z) && locked(v,v)) || (any(pos(u)!=z) && locked(u,u)) {
            vetoes++;
            error=PROTECTED;
            continue;
        }
        work[base+v].point=z;
        work[base+u].point=z;
        work[base+v].peer=u;
        work[base+u].peer=v;
        work[base+v].kind=PAIRED;
        work[base+u].kind=PAIRED;
        count++;
    }
    out.paired=reduce_sum_u32(count,ctx);
    let rejected=reduce_max_u32(error,ctx);
    let locked_pairs=reduce_sum_u32(vetoes,ctx);
    storageBarrier();
    if scratch_max_missing(ctx)!=0u {out.status=LIMIT;return out;}
    if rejected!=0u || out.paired<3u {
        @if(bench_match_trace || bench_ring_probe) {out.reserved=select(3u,4u,rejected!=0u);}
        out.status=max(INCOMPLETE,rejected);
        out.vetoes=locked_pairs;
        return out;
    }
    var inserted=0u;
    @if(!bench_single) {
        for (var c=ctx.index;c<3u*n;c+=WORKGROUP_SIZE) {
            let outcome=chain(c,n,&budget);
            error=max(error,outcome.x);
            inserted+=outcome.y;
        }
        let aborted=reduce_max_u32(error,ctx);
        storageBarrier();
        if scratch_max_missing(ctx)!=0u {out.status=LIMIT;return out;}
        if aborted!=0u {
            @if(bench_match_trace || bench_ring_probe) {out.reserved=5u;}
            out.status=aborted;return out;
        }
    }
    var short=0u;
    var simplified=0u;
    for (var v=ctx.index;v<3u*n;v+=WORKGROUP_SIZE) {
        if head(v)==INVALID || reciprocal(v) {continue;}
        @if(!bench_single) if work[base+v].kind==INSERT {continue;}
        work[base+v].point=pos(v);
        @if(!bench_no_ring) if work[base+v].live==0u {continue;}
        let ends=interval(v);
        if ends.x==INVALID {
            @if(!bench_no_ring) error=max(error,INCOMPLETE);
            continue;
        }
        let u=ends.x;
        // Link, normal and attribute tests, including a possible veto
        // followed by a second attribute check for splitting instead.
        let size=degree(v)+degree(u);
        let cost=4u*size*size;
        if cost>budget {error=LIMIT;break;}
        budget-=cost;
        let d=pos(v)-pos(u);
        let d2=dot(d,d);
        let tiny=options.short_limit>0. && d2<=options.short_limit*options.short_limit;
        let flat=options.simplify>0. && d2<=options.simplify*options.simplify;
        let delta=pos(v)-work[base+u].point;
        if (tiny || flat) && dot(delta,delta)<=options.snap*options.snap && contractible(v,u) &&
                seam_smooth(v,select(options.flat,options.turn,tiny)) {
            if locked(v,v) || locked(v,u) || locked(u,u) {vetoes++;}
            else {
                work[base+v].keep=u;
                work[base+v].kind=select(SIMPLIFY,SHORT,tiny);
                short+=u32(tiny);
                simplified+=u32(!tiny);
                continue;
            }
        }
        let why=insert_sample(v,ends,n);
        if why==PENDING {inserted++;}
        else {error=max(error,why);}
    }
    out.inserted=reduce_sum_u32(inserted,ctx);
    out.short=reduce_sum_u32(short,ctx);
    out.simplified=reduce_sum_u32(simplified,ctx);
    out.vetoes=reduce_sum_u32(vetoes,ctx);
    let incomplete=reduce_max_u32(error,ctx);
    storageBarrier();
    if scratch_max_missing(ctx)!=0u {out.status=LIMIT;return out;}
    if incomplete!=0u {
        @if(bench_match_trace || bench_ring_probe) {out.reserved=6u;}
        out.status=incomplete;return out;
    }
    }
    var travel=0.;
    var dropped=vec2u();
    var added=vec2u();
    var changed=0u;
    @if(!bench_single) var extra=n;
    @if(!bench_single) {
        // Allocate all children in the existing spare half. Charge each
        // directed split separately. Refuse if two edges need the same face.
        var needed=0u;
        for (var i=ctx.index;i<n;i+=WORKGROUP_SIZE) {
            work[base+i+n].live=0u;
            work[base+i+n].changed=0u;
            var splits=0u;
            for (var k=0u;k<3u;k++) {
                let c=3u*i+k;
                var mid=atomicLoad(&work[base+3u*n+c].best);
                if mid==INVALID {continue;}
                if splits!=0u {error=INCOMPLETE;break;}
                while mid!=INVALID && splits<7u {
                    splits++;
                    mid=advance(mid,id(c));
                }
                if mid!=INVALID {error=LIMIT;}
            }
            needed+=splits;
        }
        let allocation=inclusive_scan_sum_total(needed,ctx);
        // ScanTotal also contains each lane's prefix. Broadcast only
        // the common total before branching around later collectives.
        let children=broadcast_u32(allocation.total,0u,ctx);
        let refused=reduce_max_u32(error,ctx);
        storageBarrier();
        if scratch_max_missing(ctx)!=0u || children>n {out.status=LIMIT;return out;}
        if refused!=0u {
            @if(bench_match_trace || bench_ring_probe) {out.reserved=7u;}
            out.status=refused;return out;
        }
        extra+=allocation.through-needed;
    }
    @if(bench_loops) var uncovered=0u;
    for (var i=ctx.index;i<n;i+=WORKGROUP_SIZE) {
        var t:array<vec3f,3>;
        var incident=false;
        var flat=false;
        var ids=vec3u();
        for (var k=0u;k<3u;k++) {
            let c=3u*i+k;
            let v=id(c);
            let w=base+v;
            let u=work[w].keep;
            ids[k]=u;
            work[base+c].mapped=u;
            incident=incident || work[w].kind!=0u;
            flat=flat || work[w].kind==SIMPLIFY;
            t[k]=work[base+u].point;
            let d=t[k]-work[base+c].original;
            travel=max(travel,dot(d,d));
        }
        let slot=base+i;
        @if(bench_single) {
            work[slot+n].live=0u;
            work[slot+n].changed=0u;
        }
        var mid=INVALID;
        var edge=INVALID;
        for (var k=0u;k<3u;k++) {
            let split=atomicLoad(&work[base+3u*n+3u*i+k].best);
            if split==INVALID {continue;}
            if edge!=INVALID {error=max(error,INCOMPLETE);}
            edge=k;
            mid=split;
        }
        atomicStore(&work[base+3u*n+i].touched,edge);
        // Every original contact must be in the changed set. A missed
        // loop or a partial match falls back on the untouched candidates.
        if !incident && atomicLoad(&work[slot].touched)!=0u {
            @if(!bench_loops) error=max(error,INCOMPLETE);
            @if(bench_loops) uncovered++;
        }
        work[slot].changed=u32(incident);
        let alive=ids.x!=ids.y && ids.y!=ids.z && ids.x!=ids.z;
        work[slot].live=u32(alive);
        if !alive {
            dropped[u32(i>=na)]++;
            if edge!=INVALID {error=max(error,INCOMPLETE);}
            continue;
        }
        if !incident {
            work[slot].low=min(t[0],min(t[1],t[2]));
            work[slot].high=max(t[0],max(t[1],t[2]));
            continue;
        }
        changed++;
        if edge!=INVALID {
            @if(!bench_single) {
                let x=id(3u*i+edge);
                let w=ids[(edge+2u)%3u];
                var left=ids[edge];
                var part=0u;
                loop {
                    let right=select(mid,ids[(edge+1u)%3u],mid==INVALID);
                    var child=i;
                    if part!=0u {
                        child=extra;
                        extra++;
                        work[base+child].live=1u+((i<<6u)|part);
                        work[base+child].changed=1u;
                        added[u32(i>=na)]++;
                        changed++;
                    }
                    if !stage_triangle(i,child,vec3u(left,right,w),flat) {error=max(error,DISTORTION);}
                    if mid==INVALID {break;}
                    travel=max(travel,work[base+mid].original.z);
                    left=mid;
                    mid=advance(mid,x);
                    part++;
                }
                atomicStore(&work[base+3u*n+i].touched,edge|(part<<2u));
            }
            @if(bench_single) {
                travel=max(travel,work[base+mid].original.z);
                let w=ids[(edge+2u)%3u];
                let first=vec3u(ids[edge],mid,w);
                let second=vec3u(mid,ids[(edge+1u)%3u],w);
                if !stage_triangle(i,i,first,flat) || !stage_triangle(i,i+n,second,flat) {
                    error=max(error,DISTORTION);
                }
                added[u32(i>=na)]++;
                changed++;
                work[slot+n].live=1u;
                work[slot+n].changed=1u;
            }
        } else if !stage_triangle(i,i,ids,flat) {error=max(error,DISTORTION);}
    }
    @if(bench_loops) {
        let missing=reduce_sum_u32(uncovered,ctx);
        storageBarrier();
        if missing!=0u {
            // Partial plans only support whole matched stars with no
            // retriangulation. A contact spanning the two sets is unsafe.
            if out.inserted+out.short+out.simplified!=0u {error=max(error,INCOMPLETE);}
            for (var p=ctx.index;p<r.count;p+=WORKGROUP_SIZE) {
                let pair=pairs[r.base+p];
                let i=pair.x;
                let j=na+pair.y;
                if work[base+i].changed!=work[base+j].changed &&
                        triangle_contact(triangles[source(i)],triangles[source(j)],vec3u(),vec3u(),false)!=DISJOINT {
                    error=max(error,INCOMPLETE);
                }
            }
            out.reserved=missing;
        }
    }
    let added_a=reduce_sum_u32(added.x,ctx);
    let added_b=reduce_sum_u32(added.y,ctx);
    // Keep the per-operand row bound of the public report as well.
    @if(!bench_single) if added_a>a.faces || added_b>b.faces {
        @if(bench_match_trace || bench_ring_probe) {out.reserved=8u;}
        out.status=LIMIT;return out;
    }
    out.live_a=na+added_a-reduce_sum_u32(dropped.x,ctx);
    out.live_b=b.faces+added_b-reduce_sum_u32(dropped.y,ctx);
    out.changed=reduce_sum_u32(changed,ctx);
    let maximum=reduce_max_f32(travel,ctx);
    out.max_move=sqrt(maximum);
    out.status=reduce_max_u32(error,ctx);
    if scratch_max_missing(ctx)!=0u || maximum>options.snap*options.snap {out.status=LIMIT;}
    if out.status==PENDING && (out.paired<3u || out.changed==0u ||
            added_a+added_b!=2u*out.inserted || n+added_a+added_b-out.live_a-out.live_b!=2u*(out.short+out.simplified)) {
        out.status=INCOMPLETE;
    }
    @if(bench_match_trace || bench_ring_probe) if out.status!=PENDING {out.reserved=8u;}
    return out;
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_match(ctx:WorkgroupContext,@builtin(workgroup_id) group:vec3u) {
    let r=match_pair(group.x,ctx);
    if ctx.index==0u {reports[group.x]=r;}
}
