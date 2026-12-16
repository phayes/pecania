// Validate the closed, directed link of each vertex
// before returning a one-shot result. No pair-wide evidence is implied.
import workgroup::context::{WorkgroupContext,WORKGROUP_SIZE};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::reduce_max_u32;
import super::construction::{BooleanReport,Origins,INDEXED,NON_MANIFOLD,RESOURCE,WORK_LIMIT,STITCH_MISMATCH};
import super::layout::INVALID;
import super::split_face::Splits;
@if(one_shot && !bench_cells)
import super::boundary_pages::page_row;
@if(one_shot || bench_one_marks)
import super::fragment::{piece_face,piece_local,REVERSED};
@if(bench_fan_fault)
import super::construction::{DIFFERENCE,INTERSECTION,REVERSE_DIFFERENCE,UNION};

alias Scratch=ptr<storage,array<atomic<u32>>,read_write>;
alias Words=ptr<storage,array<u32>,read_write>;
alias Counts=ptr<storage,array<vec2u>,read_write>;

struct Range {
    first:u32,
    heads:u32,
    links:u32,
    corners:u32,
}

fn turn(i:u32, step:u32)->u32 {
    return 3u*(i/3u)+(i+step)%3u;
}

// The outgoing edge of a reversed triangle was the original incoming
// edge. Recover its barrier bit and source without loading any points.
@if(one_shot || bench_one_marks)
fn mark(r:BooleanReport, faces:Splits, origins:Origins, s:Range, i:u32)->u32 {
    let origin=(*origins)[s.first+i/3u];
    let f=piece_face(origin);
    let part=piece_local(origin);
    let edge=select(i%3u,2u-i%3u,(origin&REVERSED)!=0u);
    var row=r.source_base+f;
    @if(one_shot && !bench_cells) {row=page_row(faces,row,origin);}
    let mask=(*faces)[row].pieces[part].w;
    var flag=(mask>>edge)&1u;
    @if(bench_fan_fault)
    if s.first!=0u && r.operation==UNION && i==0u {flag^=1u;}
    return (u32(f>=r.faces_a)<<1u) | flag;
}

// A corner of v represents the link from its preceding to its next
// vertex. Require exactly one successor. A first return to the start
// after precisely degree steps proves there is a single cycle. It
// also forces every predecessor to be unique. Short cycles cannot
// represent a simplicial closed fan.
fn fan(r:BooleanReport, faces:Splits, origins:Origins, ids:Words, temp:Scratch,
       s:Range, v:u32, budget:ptr<function,u32>)->u32 {
    let first=atomicLoad(&(*temp)[s.heads+v]);
    if first==INVALID {return NON_MANIFOLD;}
    var c=first;
    var degree=0u;
    let start=3u*s.first;
    for(var step=0u;step<s.corners;step++){
        let w=(*ids)[start+turn(c,1u)];
        if w==v || w>=r.vertices {return NON_MANIFOLD;}
        var d=first;
        var next=INVALID;
        while d!=INVALID {
            if *budget==0u {return WORK_LIMIT;}
            *budget-=1u;
            if step==0u {degree++;}
            if (*ids)[start+turn(d,2u)]==w {
                if next!=INVALID {return NON_MANIFOLD;}
                next=d;
            }
            d=atomicLoad(&(*temp)[s.links+d]);
        }
        if degree<3u || next==INVALID || next==c {return NON_MANIFOLD;}
        @if(one_shot || bench_one_marks) {
            let a=mark(r,faces,origins,s,c);
            let b=mark(r,faces,origins,s,turn(next,2u));
            // Transverse crossings change operands. All other edges
            // stay on the same operand, including internal diagonals.
            if (a&1u)!=(b&1u) || ((a^b)>>1u)!=(a&1u) {return STITCH_MISMATCH;}
        }
        c=next;
        if c==first {return select(NON_MANIFOLD,0u,step+1u==degree);}
        if step+1u==degree {return NON_MANIFOLD;}
    }
    return NON_MANIFOLD;
}

// Called after the indexer's final storage barrier. It already checked
// 4*capacity scratch, 3*capacity indices, origins and the count slot.
// Reuse its storage as V heads and 3F links. A closed triangular mesh
// has at least three incidences per vertex, hence V <= F.
public fn check_fans(index:u32, mesh:BooleanReport, faces:Splits, origins:Origins, ids:Words,
        temp:Scratch, counts:Counts, ctx:WorkgroupContext)->BooleanReport {
    var r=mesh;
    let first=index*r.capacity;
    var live=0u;
    var failure=0u;
    if r.status==INDEXED {
        if r.vertices>r.faces {failure=NON_MANIFOLD;}
        else {live=r.faces;}
    }
    let s=Range(first,4u*first,4u*first+r.capacity,3u*live);
    @if(bench_fan_pinch) {
        // Two disconnected cubes. Join exactly one vertex without an
        // isolated ID, preserving the reverse of every directed edge.
        if index==1u && live==24u && r.vertices==16u {
            for(var i=ctx.index;i<s.corners;i+=WORKGROUP_SIZE){
                let at=3u*first+i;
                let v=(*ids)[at];
                (*ids)[at]=select(v,0u,v==15u);
            }
            r.vertices=15u;
        }
    }
    for(var v=ctx.index;v<min(live,r.vertices);v+=WORKGROUP_SIZE){
        atomicStore(&(*temp)[s.heads+v],INVALID);
    }
    storageBarrier();
    for(var i=ctx.index;i<s.corners;i+=WORKGROUP_SIZE){
        @if(bench_fan_fault)
        if index==1u && r.operation==INTERSECTION && i==0u {continue;}
        var v=(*ids)[3u*first+i];
        @if(bench_fan_fault)
        if index==1u && r.operation==DIFFERENCE && i==0u {v=r.vertices;}
        if v>=r.vertices {failure=NON_MANIFOLD;continue;}
        let previous=atomicExchange(&(*temp)[s.heads+v],i);
        atomicStore(&(*temp)[s.links+i],previous);
    }
    storageBarrier();
    var budget=262144u;
    @if(bench_fan_fault)
    if index==1u && r.operation==REVERSE_DIFFERENCE {budget=0u;}
    for(var v=ctx.index;v<min(live,r.vertices);v+=WORKGROUP_SIZE){
        failure=max(failure,fan(r,faces,origins,ids,temp,s,v,&budget));
        if failure!=0u {break;}
    }
    let status=reduce_max_u32(failure,ctx);
    let missing=scratch_max_missing(ctx);
    if r.status==INDEXED && (status!=0u || missing!=0u){
        r.status=select(status,RESOURCE,missing!=0u);
        r.vertices=0u;
        r.faces=0u;
        if ctx.index==0u {(*counts)[index]=vec2u();}
    }
    storageBarrier();
    return r;
}
