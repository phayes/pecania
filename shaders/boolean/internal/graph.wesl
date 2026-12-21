// Ordering and orientation shared by the full arrangement and cut paths.
import package::boolean::arrangement::{Graph,Patch,TurnGrid,VERTICES};
import package::geom::rational::compare_points;
import package::geom::triangle_frame::triangle_frame;
import package::boolean::internal::turn_filter::certified_turn;

// Both the exact visibility table and the directed repair index
// have one owner. Placement never changes the format of an entry.
public fn entry(g:ptr<function,Graph>,i:u32)->u32 {
    return (*g).left[i];
}

public fn store_entry(g:ptr<function,Graph>,i:u32,v:u32) {
    (*g).left[i]=v;
}

public fn preview(g: ptr<function,TurnGrid>, i: u32) -> vec2i {
    return (*g).xy[i];
}

public fn preview_turn(grid: ptr<function,TurnGrid>, i: u32,j: u32,k: u32) -> i32 {
    let a = preview(grid,i);
    let b = preview(grid,j);
    let c = preview(grid,k);
    return certified_turn(a,b,c);
}

// Lexicographic 3D order is common to every overlapping face. It
// also orders any collinear chain regardless of the projection axis.
public fn order_points(p: ptr<function,Patch>, g: ptr<function,Graph>,
                       grid: ptr<function,TurnGrid>) -> bool {
    return rank_points(p,g,grid,0xffffffffu);
}

// With the ear schedule only edge nodes need a rank until a
// stored child fails. The exact comparison on ties is unchanged.
@if(boundary_order)
public fn order_subset(p: ptr<function,Patch>, g: ptr<function,Graph>,
                       grid: ptr<function,TurnGrid>, subset:u32) -> bool {
    let n=(*p).n;
    if n==0u || n>VERTICES {return false;}
    return rank_points(p,g,grid,subset & (0xffffffffu >> (32u-n)));
}

fn rank_points(p: ptr<function,Patch>, g: ptr<function,Graph>,
               grid: ptr<function,TurnGrid>, subset:u32) -> bool {
    @if(boundary_order) var pending=subset;
    @if(boundary_order) let n=min((*p).n,countOneBits(pending));
    @if(!boundary_order) let n=(*p).n;
    for (var pos=0u;pos<n;pos++) {
        @if(boundary_order) let i=firstTrailingBit(pending);
        @if(boundary_order) {pending &= pending-1u;}
        @if(!boundary_order) let i=pos;
        var j = pos;
        while j > 0u {
            let k = (*g).order[j-1u];
            // Nearest rounding is monotone. Equal x previews still need
            // exact comparison, including the y and z tie breakers.
            if (*grid).enabled && (*grid).x[k] != (*grid).x[i] {
                if (*grid).x[k] < (*grid).x[i] { break; }
                (*g).order[j] = k;
                j--;
                continue;
            }
            let cmp = compare_points((*p).exact[k],(*p).exact[i]);
            if cmp == 0i { return false; }
            if cmp < 0i { break; }
            (*g).order[j] = k;
            j--;
        }
        (*g).order[j] = i;
    }
    for (var i = 0u; i < n; i++) { (*g).rank[(*g).order[i]] = i; }
    return true;
}

// A permutation-independent score for this triple. It only ranks
// diagonals. All children still have to pass the original predicates.
public fn quality(p: ptr<function,array<vec3f,VERTICES>>, i: u32, j: u32, k: u32) -> f32 {
    let a = min(i,min(j,k));
    let c = max(i,max(j,k));
    let frame = triangle_frame((*p)[a],(*p)[i+j+k-a-c],(*p)[c]);
    if frame.unit == 0.0 { return 0.0; }
    let longest = max(dot(frame.ab,frame.ab),max(dot(frame.ac,frame.ac),dot(frame.bc,frame.bc)));
    return dot(frame.area,frame.area)/(longest*longest);
}
