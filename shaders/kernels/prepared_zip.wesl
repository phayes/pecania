// Certify a whole proposal before allowing it to bypass exact cutting.
// All source self-pairs outside the edited set were already certified.
// The original cross-pair search covered all unchanged cross pairs.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::{reduce_sum_u32,reduce_max_u32};
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;
import nibe_gpu::geom::predicates::orient3d_grid;
import super::super::workgroup::layout::INVALID;
import super::super::workgroup::cleanup::{following,previous};
import super::super::workgroup::prepared::PreparedDesc;
import super::super::workgroup::pair::{PairReport,CANDIDATES,RESOURCE,pair_current};
import super::super::workgroup::projection::{SourceTriangle,source_triangle};
import super::super::workgroup::dyadic::{grid_units,grid_point,span_fits};
import super::super::workgroup::contact::{triangle_contact,ADJACENT,DISJOINT,grid_face,face_units,lower,upper};
import super::super::workgroup::seam::{Slot,SeamReport,MAX_FAN,
    PENDING,MATCHED,TOPOLOGY,CONTACT,LIMIT,NEEDS_RESIDUAL};
import super::super::workgroup::split_face::{FaceSplit,Corner,SPLIT_OK};
import super::super::workgroup::verify_split::{Neighbors,piece_id};

@group(0) @binding(0) var<storage,read> descs: array<PreparedDesc>;
@group(0) @binding(1) var<storage,read_write> candidates: array<PairReport>;
@group(0) @binding(2) var<storage,read> prior: array<SeamReport>;
@group(0) @binding(3) var<storage,read_write> work: array<Slot>;
@group(0) @binding(4) var<storage,read_write> faces: array<FaceSplit>;
@group(0) @binding(5) var<storage,read_write> links: array<Neighbors>;
@group(0) @binding(6) var<storage,read_write> reports: array<SeamReport>;

var<private> base:u32;
var<private> na:u32;
var<private> rows:u32;
@if(!bench_single) var<private> emitted_end:u32;
fn head(v:u32)->u32 {return atomicLoad(&work[base+v].start);}
fn next(c:u32)->u32 {return work[base+c].successor;}
fn id(c:u32)->u32 {return work[base+c].mapped;}
fn peer(v:u32)->u32 {return work[base+v].peer;}
fn point(v:u32)->vec3f {return work[base+v].point;}
fn tri(i:u32)->SourceTriangle {
    let c=3u*i;
    return source_triangle(point(id(c)),point(id(c+1u)),point(id(c+2u)));
}
fn find(v:u32,u:u32)->u32 {
    var result=INVALID;
    for (var c=head(v);c!=INVALID;c=next(c)) {
        if id(following(c))!=u {continue;}
        if result!=INVALID {return INVALID;}
        result=c;
    }
    return result;
}

fn fan(v:u32,n:u32)->bool {
    let start=head(v);
    var c=start;
    for (var i=0u;i<n;i++) {
        c=find(v,id(previous(c)));
        if c==INVALID {return false;}
        if c==start {return i+1u==n;}
    }
    return false;
}

// A sufficient transverse crossing test. Each incident triangle must
// separate the two opposite apexes on the other surface strictly.
// This is run in both directions. Tangencies and reflex ambiguity retry.
fn transverse(t:SourceTriangle,p:vec3f,q:vec3f)->bool {
    let units=min(face_units(t),min(grid_units(p),grid_units(q)));
    let g=grid_face(t,units);
    let x=grid_point(p,units);
    let y=grid_point(q,units);
    if !g.ok || !x.ok || !y.ok ||
        !span_fits(min(lower(g),min(x.xyz,y.xyz)),max(upper(g),max(x.xyz,y.xyz))) {return false;}
    let a=orient3d_grid(g.p[0],g.p[1],g.p[2],x.xyz);
    let b=orient3d_grid(g.p[0],g.p[1],g.p[2],y.xyz);
    return a!=0i && a == -b;
}
fn seam(v:u32,u:u32)->bool {
    let a=peer(v);
    let b=peer(u);
    return a!=INVALID && b!=INVALID && find(a,b)!=INVALID;
}
fn key(v:u32)->vec2u {
    let border=3u*na;
    let synthetic=3u*rows;
    let u=peer(v);
    if v>=synthetic || (u!=INVALID && u>=synthetic) {
        let src=min(v,u);
        let edge=work[base+max(v,u)].id;
        return select(vec2u(src,edge),vec2u(edge,src-border),src>=border);
    }
    if v>=border {return vec2u(u,v-border);}
    return vec2u(v,select(u-border,INVALID,u==INVALID));
}
fn corner(v:u32,w:vec3f)->Corner {
    let pair=key(v);
    return Corner(point(v),pair.x,w,pair.y);
}
fn identifier(i:u32)->u32 {
    @if(!bench_single) return select(piece_id(i,0u),work[base+i].live-1u,i>=rows);
    @if(bench_single) return piece_id(i%rows,i/rows);
}
fn emit(i:u32,m:u32)->bool {
    if i>=rows && work[base+i].live==0u {return true;}
    let address=identifier(i);
    let f=address>>6u;
    let part=address&63u;
    let row=base/6u+f;
    if work[base+i].live==0u {
        if part==0u {
            faces[row].count=0u;
            faces[row].vertices=0u;
            faces[row].status=SPLIT_OK;
            faces[row].reserved=0u;
        }
        return true;
    }
    var adj=vec4u(INVALID);
    var flags=0u;
    for (var k=0u;k<3u;k++) {
        let c=3u*i+k;
        let v=id(c);
        let u=id(following(c));
        let twin=find(u,v);
        if twin==INVALID {return false;}
        adj[k]=identifier(twin/3u);
        if seam(v,u) {
            let a=find(peer(v),peer(u));
            let b=find(peer(u),peer(v));
            if b==INVALID || !transverse(tri(i),point(id(previous(a))),point(id(previous(b)))) {
                return false;
            }
            flags|=1u<<k;
        }
    }
    var edge=atomicLoad(&work[base+3u*rows+f].touched);
    var splits=u32(edge!=INVALID);
    @if(!bench_single) if edge!=INVALID {
        splits=edge>>2u;
        edge=edge&3u;
    }
    var pieces=vec3u(0u,1u,2u);
    if edge!=INVALID {
        let opp=(edge+2u)%3u;
        pieces=vec3u(select(2u+part,edge,part==0u),
                     select(3u+part,(edge+1u)%3u,part==splits),opp);
    }
    if part==0u {
        // Source corner order remains intact even when an incident
        // edge has been split. A surviving slot retains its own donor.
        for (var k=0u;k<3u;k++) {
            let v=work[base+3u*f+k].id;
            var w=vec3f();
            w[k]=1.;
            faces[row].corners[k]=corner(work[base+v].keep,w);
        }
        if edge!=INVALID {
            var mid=id(3u*i+1u);
            for (var j=0u;j<splits;j++) {
                // Swap the same two weights on the reverse use. Recomputing
                // 1-(1-t) here could create a discontinuity on a smooth edge.
                let pair=work[base+mid].original.xy;
                let weights=select(pair.yx,pair,work[base+mid].next==id(3u*i));
                var w=vec3f();
                w[edge]=weights.x;
                w[(edge+1u)%3u]=weights.y;
                faces[row].corners[3u+j]=corner(mid,w);
                @if(!bench_single) mid=select(work[base+mid].keep,work[base+mid].kind,
                                            work[base+mid].next==id(3u*i));
            }
        }
        faces[row].vertices=3u+splits;
        faces[row].count=1u+splits;
        faces[row].status=SPLIT_OK;
        faces[row].reserved=0u;
        @if(bench_loops) if prior[m].reserved!=0u {
            faces[row].reserved=work[base+i].changed;
        }
    }
    faces[row].pieces[part]=vec4u(pieces,flags);
    links[row].links[part]=adj;
    return true;
}
fn ids(i:u32)->vec3u {
    var result=vec3u();
    for (var k=0u;k<3u;k++) {
        let v=id(3u*i+k);
        result[k]=min(v,peer(v));
    }
    return result;
}
fn clean(a:SourceTriangle,av:vec3u,j:u32)->bool {
    let bv=ids(j);
    let adjacent=any(bv==vec3u(av.x)) || any(bv==vec3u(av.y)) || any(bv==vec3u(av.z));
    return triangle_contact(a,tri(j),av,bv,true)==select(DISJOINT,ADJACENT,adjacent);
}

fn check(m:u32,ctx:WorkgroupContext)->SeamReport {
    var r=prior[m];
    @if(bench_ring_probe) {r.checks=0u;}
    @if(bench_reach) {r.max_move=0.;}
    if r.status!=PENDING {return r;}
    let original=candidates[m];
    let cap=arrayLength(&faces)/arrayLength(&reports);
    base=6u*m*cap;
    na=r.faces_a;
    let count=r.faces_a+r.faces_b;
    rows=count;
    let slots=select(count,2u*count,r.inserted!=0u);
    // Child faces are packed in the chain experiment. Vertex IDs still
    // span the original sparse range, including synthetic counterparts.
    @if(!bench_single) let n=count+2u*r.inserted;
    @if(bench_single) let n=slots;
    // candidates is read-write. Make the early return before the
    // first barrier explicitly uniform for all lanes of this pair.
    let invalid=original.status!=CANDIDATES || !pair_current(original.job,&descs) ||
            count>cap || n==0u || n>slots || cap*arrayLength(&reports)>arrayLength(&links) ||
            arrayLength(&work)/6u<arrayLength(&faces);
    if broadcast_u32(u32(invalid),0u,ctx)!=0u {
        r.status=LIMIT;
        return r;
    }
    for (var v=ctx.index;v<3u*slots;v+=WORKGROUP_SIZE) {
        atomicStore(&work[base+v].start,INVALID);
        atomicStore(&work[base+v].valence,0u);
    }
    storageBarrier();
    var moved=0u;
    var fault=0u;
    for (var i=ctx.index;i<n;i+=WORKGROUP_SIZE) {
        let slot=base+i;
        if work[slot].live==0u {continue;}
        moved+=work[slot].changed;
        for (var k=0u;k<3u;k++) {
            let c=3u*i+k;
            let v=id(c);
            work[base+c].successor=atomicExchange(&work[base+v].start,c);
            if atomicAdd(&work[base+v].valence,1u)>=MAX_FAN {fault=LIMIT;}
        }
    }
    let queue=inclusive_scan_sum_total(moved,ctx);
    let total=broadcast_u32(queue.total,0u,ctx);
    let large=reduce_max_u32(fault,ctx);
    let missing=scratch_max_missing(ctx);
    storageBarrier();
    if missing!=0u || large!=0u || total!=r.changed ||
            (total+WORKGROUP_SIZE-1u)/WORKGROUP_SIZE>262144u/n {
        r.status=LIMIT;
        return r;
    }
    @if(!bench_single) emitted_end=n;
    var dst=queue.through-moved;
    for (var i=ctx.index;i<n;i+=WORKGROUP_SIZE) {
        if work[base+i].live!=0u && work[base+i].changed!=0u {
            work[base+dst].queue=i;
            dst++;
        }
        if !emit(i,m) {fault=TOPOLOGY;}
    }
    for (var v=ctx.index;v<3u*slots;v+=WORKGROUP_SIZE) {
        let s=base+v;
        let valence=atomicLoad(&work[s].valence);
        if v<3u*rows {
            if atomicLoad(&work[s].head)==INVALID || work[s].keep!=v {continue;}
        }else if peer(v)==INVALID {continue;}
        if valence<3u || !fan(v,valence) {fault=TOPOLOGY;continue;}
        if peer(v)==INVALID {continue;}
        var edges=0u;
        for (var c=head(v);c!=INVALID;c=next(c)) {
            edges+=u32(seam(v,id(following(c))));
        }
        if edges!=2u {fault=TOPOLOGY;}
    }
    let bad=reduce_max_u32(fault,ctx);
    storageBarrier();
    if bad!=0u {r.status=bad;return r;}

    // Mixed plans go through the full verifier after residual cutting.
    // They may not mask fallback at this stage.
    @if(bench_loops) if r.reserved!=0u {r.status=NEEDS_RESIDUAL;return r;}

    // The old BVHs bound only the old triangles. Check the edited set
    // against actual new boxes on BOTH operands, including edited pairs.
    // Never use a pre-snap box to prune a moved triangle.
    var checks=0u;
    for (var k=ctx.index;k<total;k+=WORKGROUP_SIZE) {
        let i=work[base+k].queue;
        let lo=work[base+i].low;
        let hi=work[base+i].high;
        let a=tri(i);
        let av=ids(i);
        for (var j=0u;j<n;j++) {
            let s=base+j;
            if work[s].live==0u || (j<=i && work[s].changed!=0u) ||
               any(work[s].low>hi) || any(work[s].high<lo) {continue;}
            if checks>=32768u {fault=LIMIT;break;}
            checks++;
            if !clean(a,av,j) {fault=CONTACT;break;}
        }
        if fault!=0u {break;}
    }
    r.checks=reduce_sum_u32(checks,ctx);
    r.status=reduce_max_u32(fault,ctx);
    if scratch_max_missing(ctx)!=0u {r.status=LIMIT;}
    if r.status==PENDING {r.status=MATCHED;}
    return r;
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_zip(ctx:WorkgroupContext,@builtin(workgroup_id) group:vec3u) {
    let m=group.x;
    let r=check(m,ctx);
    storageBarrier();
    @if(!bench_single) if r.status!=MATCHED {
        // Retry replaces all face rows, but writes only the links for
        // live exact pieces. Erase the extra links a failed chain may
        // have published beyond that range. Each packed child owns one.
        for (var i=rows+ctx.index;i<emitted_end;i+=WORKGROUP_SIZE) {
            if work[base+i].live==0u {continue;}
            let address=identifier(i);
            links[base/6u+(address>>6u)].links[address&63u]=vec4u();
        }
    }
    if ctx.index==0u {
        // Only this pair's fallback dispatches see the masked candidate
        // header. They do no cuts, subdivision or verification on a match.
        if r.status==MATCHED {candidates[m].status=RESOURCE;}
        reports[m]=r;
        @if(bench_loops) reports[m].reserved=0u;
        @if(bench_boundary || bench_strip_trace || bench_ring_probe) reports[m].reserved=0u;
    }
}
