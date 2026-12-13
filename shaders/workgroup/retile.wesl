// Experimental search on a *single* failed source triangle. All source
// boundary edges and all cut segments are fixed. No new points. The
// completed graph still goes through emit, materialization checks and
// the normal verifier. No partial result escapes the search.
import super::arrangement::{Graph,Patch,VERTICES,PIECES,between,crosses,connect};
import super::projection::{source_triangle,HIT};
import super::contact::{grid_face,face_units,planar};
import nibe_gpu::geom::predicates::orient2d_grid;

alias Mesh=ptr<function,Graph>;
alias Points=ptr<function,array<vec3f,VERTICES>>;
const SUCCESS=1u;
const UNSUPPORTED=2u;
const EXHAUSTED=3u;
const BUDGET=4u;

fn visible(g:Mesh,a:u32,b:u32)->bool {
    if ((*g).edges[a] & (1u<<b))!=0u {return true;}
    return between(g,a,b)==0u && !crosses(g,a,b);
}

// The triple is counterclockwise in exact projection. Rotate it to
// the same first index and winding that emit() will actually use.
fn acceptable(p:Points,a:u32,b:u32,c:u32,axis:u32,sign:i32)->bool {
    let tri=vec3u(a,b,c);
    let i=select(select(2u,1u,b<c),0u,a<min(b,c));
    let j=(i+select(2u,1u,sign>0i))%3u;
    let t=source_triangle((*p)[tri[i]],(*p)[tri[j]],(*p)[tri[3u-i-j]]);
    if t.kind!=HIT {return false;}
    let grid=grid_face(t,face_units(t));
    return grid.ok && orient2d_grid(planar(grid.p[0],axis),planar(grid.p[1],axis),
                                    planar(grid.p[2],axis))==sign;
}

fn tips(g:Mesh,p:Points,a:u32,b:u32,axis:u32,sign:i32)->u32 {
    let left=(*g).left[a*VERTICES+b];
    var mask=left;
    var good=0u;
    while mask!=0u {
        let c=firstTrailingBit(mask);
        mask&=mask-1u;
        if (left & (*g).left[b*VERTICES+c] & (*g).left[c*VERTICES+a])!=0u {continue;}
        if !visible(g,a,c) || !visible(g,b,c) {continue;}
        if acceptable(p,a,b,c,axis,sign) {good|=1u<<c;}
    }
    return good;
}

struct Frame {
    a:u32,
    b:u32,
    remaining:u32,
    undo:u32,
}

// Check all original mandatory edges first. Zero possible tips on a
// required side rules out every triangulation on these points, even
// if the particular thin child had some elective edges.
fn seed(g:Mesh,p:Points,n:u32,axis:u32,sign:i32)->Frame {
    var fewest=VERTICES+1u;
    var best:Frame;
    for (var a=0u;a<n;a++) {
        var mask=(*g).edges[a];
        while mask!=0u {
            let b=firstTrailingBit(mask);
            mask&=mask-1u;
            if (*g).left[a*VERTICES+b]==0u {continue;}
            let good=tips(g,p,a,b,axis,sign);
            if good==0u {return Frame();}
            if countOneBits(good)<fewest {
                fewest=countOneBits(good);
                best=Frame(a,b,good,0u);
            }
        }
    }
    return best;
}

// A directed edge is occupied when its left triangle is already fixed.
// Each remaining side must eventually be filled. Backtracking records
// only the triangle tip and which two edges were new to this step.
fn retile(g:Mesh,domain:ptr<function,Patch>,p:Points,axis:u32,sign:i32,expected:u32)->u32 {
    let n=(*domain).n;
    for (var a=0u;a<n;a++) {
        var free=(*g).edges[a] & ~(*g).barriers[a];
        while free!=0u {
            let b=firstTrailingBit(free);
            free&=free-1u;
            if ((*domain).masks[a] | (*domain).masks[b])==7u {
                (*g).edges[a]&=~(1u<<b);
            }
        }
    }
    var stack:array<Frame,PIECES>;
    var covered:array<u32,VERTICES>;
    stack[0]=seed(g,p,n,axis,sign);
    if stack[0].remaining==0u {return UNSUPPORTED;}
    @if(bench_retile_undo) let original=(*g).edges;
    var depth=0u;
    for (var step=0u;step<256u;step++) {
        @if(bench_retile_tiny) if step==1u {return BUDGET;}
        let a=stack[depth].a;
        let b=stack[depth].b;
        let choices=stack[depth].remaining;
        if choices==0u {
            if depth==0u {return EXHAUSTED;}
            depth--;
            let f=stack[depth];
            let c=f.undo&31u;
            covered[f.a]&=~(1u<<f.b);
            covered[f.b]&=~(1u<<c);
            covered[c]&=~(1u<<f.a);
            if (f.undo&32u)!=0u {
                (*g).edges[f.b]&=~(1u<<c);
                (*g).edges[c]&=~(1u<<f.b);
            }
            if (f.undo&64u)!=0u {
                (*g).edges[c]&=~(1u<<f.a);
                (*g).edges[f.a]&=~(1u<<c);
            }
            @if(bench_retile_undo) if step==1u {
                for (var i=0u;i<n;i++) {
                    if covered[i]!=0u || original[i]!=(*g).edges[i] {return EXHAUSTED;}
                }
            }
            continue;
        }
        let c=firstTrailingBit(choices);
        stack[depth].remaining=choices&(choices-1u);
        if (covered[b]&(1u<<c))!=0u || (covered[c]&(1u<<a))!=0u {continue;}
        let bc=((*g).edges[b]&(1u<<c))==0u;
        let ca=((*g).edges[c]&(1u<<a))==0u;
        stack[depth].undo=c|(u32(bc)<<5u)|(u32(ca)<<6u);
        connect(g,b,c,false);
        connect(g,c,a,false);
        covered[a]|=1u<<b;
        covered[b]|=1u<<c;
        covered[c]|=1u<<a;
        depth++;
        if depth==expected {return SUCCESS;}
        if depth>=PIECES {return BUDGET;}
        @if(bench_retile_undo) if step==0u {
            // Regression only. Force a dead end and retry the very
            // same tip. Both edge and coverage caches must roll back.
            stack[0].remaining=choices;
            stack[depth]=Frame();
            continue;
        }
        var next=Frame();
        var fewest=VERTICES+1u;
        for (var i=0u;i<n;i++) {
            var mask=(*g).edges[i] & ~covered[i];
            while mask!=0u {
                let j=firstTrailingBit(mask);
                mask&=mask-1u;
                let count=countOneBits((*g).left[i*VERTICES+j]);
                if count!=0u && count<fewest {
                    fewest=count;
                    next=Frame(i,j,0u,0u);
                }
            }
        }
        if fewest<=VERTICES {
            next.remaining=tips(g,p,next.a,next.b,axis,sign);
        }
        stack[depth]=next;
    }
    return BUDGET;
}
