// The open transverse case. Each boundary interval lies in one cell
// and every cut path is traversed twice, in opposite directions.
// Recover the original lexicographic diagonals without a table of
// all triples. Any unsupported cell falls back to the full arrangement.

import package::boolean::arrangement::{Patch,Graph,Pieces,TurnGrid,VERTICES,PIECES};
import package::boolean::internal::graph::{entry,store_entry,order_points,quality,preview,preview_turn};
import package::geom::rational::projected_turn;
@if(boundary_order)
import package::boolean::internal::graph::order_subset;

@if(boundary_order && !ranked_ears)
const_assert false;

public struct Cell {
    axis: u32,
    sign: i32,
    ring: array<u32,VERTICES>,
    sorted: array<u32,PIECES>,
    heads: array<u32,VERTICES>,
    count: u32,
}

public fn turn(p: ptr<function,Patch>, grid: ptr<function,TurnGrid>, cell: ptr<function,Cell>,
        i: u32, j: u32, k: u32) -> i32 {
    if ((*p).masks[i] | (*p).masks[j] | (*p).masks[k]) != 7u {
        return 0i;
    }
    let fast = preview_turn(grid,i,j,k);
    if fast != 0i { return fast*(*cell).sign; }
    let s = projected_turn((*p).exact[i],(*p).exact[j],(*p).exact[k],(*cell).axis);
    return s*(*cell).sign;
}

fn visible_chord(p: ptr<function,Patch>, g: ptr<function,Graph>, grid: ptr<function,TurnGrid>,
        cell: ptr<function,Cell>, bits: u32, pivot: u32, tip: u32) -> bool {
    return clear_segment(p,g,grid,cell,bits,pivot,tip);
}

fn after(bits: u32, i: u32) -> u32 {
    let high = bits & (0xfffffffeu << i);
    return firstTrailingBit(select(bits,high,high != 0u));
}

// The pivot is the least vertex. Every collinear vertex before the
// tip therefore blocks the open segment. Test the remaining boundary
// edges for proper intersection. The caller has checked the pivot wedge.
// Each projected preview differs from its exact point by at most
// one cell per axis. Strict separation by more than two rules out
// a crossing or touch. Two points beyond the tip in lexicographic
// order cannot reach the chord either.
fn clear_segment(p: ptr<function,Patch>, g: ptr<function,Graph>, grid: ptr<function,TurnGrid>,
                 cell: ptr<function,Cell>, bits: u32, pivot: u32, tip: u32) -> bool {
    let i = (*cell).ring[pivot];
    let j = (*cell).ring[tip];
    let a = preview(grid,i);
    let b = preview(grid,j);
    let low = min(a,b)-vec2i(2);
    let high = max(a,b)+vec2i(2);
    let rank = (*g).rank[j];
    // The wedge tests excluded collinearity with either neighbor
    // of the pivot. Every other potentially obstructing vertex has
    // at least one edge not incident to the pivot or the tip.
    var pos = after(bits,pivot);
    var x = (*cell).ring[pos];
    for (var step = 0u; step < VERTICES; step++) {
        pos = after(bits,pos);
        if pos == pivot { return true; }
        let y = (*cell).ring[pos];
        let u = preview(grid,x);
        let v = preview(grid,y);
        if x != j && y != j && min((*g).rank[x],(*g).rank[y]) < rank &&
           all(min(u,v) <= high) && all(max(u,v) >= low) {
            let sx = turn(p,grid,cell,i,j,x);
            let sy = turn(p,grid,cell,i,j,y);
            if (sx == 0i && (*g).rank[x] < rank) || (sy == 0i && (*g).rank[y] < rank) { return false; }
            if sx*sy < 0i && turn(p,grid,cell,x,y,i)*turn(p,grid,cell,x,y,j) < 0i { return false; }
        }
        x = y;
    }
    return false;
}

// The general emitter orders triples by increasing (min, middle, max)
// then winds the two larger indices to agree with the parent.
public fn append(cell: ptr<function,Cell>, a: u32, b: u32, c: u32) -> bool {
    let low = min(a,min(b,c));
    let high = max(a,max(b,c));
    let mid = a+b+c-low-high;
    let second = select(select(a,c,low == b),b,low == a);
    let key = (low << 11u) | (mid << 6u) | (high << 1u) | u32(second == high);
    var n = (*cell).count;
    if n == PIECES { return false; }
    // The lower 16 bits contain the three indices and winding.
    // The upper bits hold the next one-based index in the bucket
    // for this minimum corner. Never shift unrelated triangles.
    var link = (*cell).heads[low];
    var prior = 0u;
    for (var step = 0u; step < n && link != 0u; step++) {
        let item = (*cell).sorted[link-1u];
        if (item & 65535u) >= key { break; }
        prior = link;
        link = item >> 16u;
    }
    (*cell).sorted[n] = key | (link << 16u);
    if prior == 0u { (*cell).heads[low] = n+1u; }
    else { (*cell).sorted[prior-1u] = ((*cell).sorted[prior-1u] & 65535u) | ((n+1u) << 16u); }
    (*cell).count++;
    return true;
}

// A subpolygon is an ordered subset of the original ring. All legal
// chords from its lowest-ranked vertex come before any other chord.
// They cannot cross each other, so splitting on any one of them keeps
// the reference triangulation. With no legal chord the pivot is an ear
// in every triangulation. Each split preserves sum(size - 2).
fn fill(p: ptr<function,Patch>, g: ptr<function,Graph>, grid: ptr<function,TurnGrid>,
        cell: ptr<function,Cell>, size: u32) -> bool {
    // Track exactly the same subset in ring order and in rank
    // order. The latter's lowest bit selects its extreme vertex.
    var stack: array<vec2u,VERTICES>;
    var by_rank: array<u32,VERTICES>;
    var ranks = 0u;
    for (var k = 0u; k < size; k++) {
        let rank = (*g).rank[(*cell).ring[k]];
        by_rank[rank] = k;
        ranks |= 1u << rank;
    }
    stack[0] = vec2u(0xffffffffu >> (32u-size),ranks);
    var top = 1u;
    for (var step = 0u; step < 2u*VERTICES && top > 0u; step++) {
        top--;
        let bits = stack[top].x;
        let order = stack[top].y;
        let least = firstTrailingBit(order);
        let pivot = by_rank[least];
        let v = (*cell).ring[pivot];
        let next = after(bits,pivot);
        let below = bits & ((1u << pivot)-1u);
        let prev = firstLeadingBit(select(bits,below,below != 0u));
        let a = (*cell).ring[next];
        let b = (*cell).ring[prev];
        if turn(p,grid,cell,v,a,b) <= 0i { return false; }
        let head = vec2u(1u << pivot,1u << least);
        var arc = head | vec2u(1u << next,1u << (*g).rank[a]);
        var pos = after(bits,next);
        // For a quadrilateral all sides already touch one of the
        // two chord endpoints. Both wedge signs are the two children.
        var divided = false;
        for (var k = 0u; k < size && pos != prev; k++) {
            let c = (*cell).ring[pos];
            let tip = vec2u(1u << pos,1u << (*g).rank[c]);
            if turn(p,grid,cell,v,a,c) > 0i && turn(p,grid,cell,v,c,b) > 0i &&
                visible_chord(p,g,grid,cell,bits,pivot,pos) {
                if top+1u >= VERTICES { return false; }
                stack[top] = arc | tip;
                stack[top+1u] = (vec2u(bits,order) & ~arc) | head;
                top += 2u;
                divided = true;
                break;
            }
            arc |= tip;
            pos = after(bits,pos);
        }
        if !divided {
            if !append(cell,v,a,b) { return false; }
            if countOneBits(bits) > 3u {
                stack[top] = vec2u(bits,order) & ~head;
                top++;
            }
        }
    }
    return top == 0u;
}

// An ear is a consecutive triple
// with a strict turn and no other active vertex in the closed
// triangle. Crossings and vertices on the diagonal must not slip
// through an approximate priority. Only turn() decides the signs.

@if(ranked_ears && (!path_split || !deferred_quality))
const_assert false;

@if(ranked_ears)
fn before(bits: u32,i: u32) -> u32 {
    let below = bits & ((1u << i)-1u);
    return firstLeadingBit(select(bits,below,below != 0u));
}

@if(ranked_ears)
fn blocker(p: ptr<function,Patch>, grid: ptr<function,TurnGrid>,
           cell: ptr<function,Cell>, a: u32, b: u32, c: u32, others: u32) -> u32 {
    let x = preview(grid,a);
    let y = preview(grid,b);
    let z = preview(grid,c);
    let low = min(x,min(y,z))-vec2i(2i);
    let high = max(x,max(y,z))+vec2i(2i);
    var rest = others;
    while rest != 0u {
        let i = firstTrailingBit(rest);
        rest &= rest-1u;
        let v = (*cell).ring[i];
        let q = preview(grid,v);
        if any(q < low) || any(q > high) { continue; }
        if turn(p,grid,cell,c,a,v) >= 0i && turn(p,grid,cell,a,b,v) >= 0i &&
           turn(p,grid,cell,b,c,v) >= 0i { return i; }
    }
    return 32u;
}

@if(ranked_ears)
fn ear_priority(grid: ptr<function,TurnGrid>, cell: ptr<function,Cell>,
                a: u32,b: u32,c: u32) -> f32 {
    let x = preview(grid,(*cell).ring[a]);
    let u = preview(grid,(*cell).ring[b])-x;
    let v = preview(grid,(*cell).ring[c])-x;
    let d = (u.x*v.y-u.y*v.x)*(*cell).sign;
    let span = max(dot(u,u),max(dot(v,v),dot(u-v,u-v)));
    return f32(d)/f32(max(span,1i));
}

@if(ranked_ears)
fn fill_ears(p: ptr<function,Patch>, grid: ptr<function,TurnGrid>,
             cell: ptr<function,Cell>, size: u32) -> bool {
    var bits = 0xffffffffu >> (32u-size);
    // Rank with projected preview cells. Both dimensions fit in
    // [0,32767]. Scores may be tied or inaccurate without changing
    // the acceptance criteria. A negative score only delays a tip.
    @if(!one_shot)
    var priorities: array<f32,VERTICES>;
    // Scan all 32 possible tips in eight vectors. The determinant is
    // bounded by the longest squared edge, so -2 is below every score.
    // Removed and blocked tips stay inactive until marked dirty again.
    @if(one_shot)
    var grouped: array<vec4f,8>;
    @if(one_shot) {
        for (var i=0u; i<8u; i++) { grouped[i]=vec4f(-2.0); }
    }
    var wake: array<u32,VERTICES>;
    var ready = 0u;
    var dirty = bits;
    for (var count = size; count > 3u; count--) {
        @if(ranked_ears) if count == 4u { dirty = bits; }
        dirty &= bits;
        ready |= dirty;
        while dirty != 0u {
            let i = firstTrailingBit(dirty);
            dirty &= dirty-1u;
            let a = before(bits,i);
            let c = after(bits,i);
            var priority = ear_priority(grid,cell,a,i,c);
            @if(ranked_ears) if count == 4u {
                priority = min(priority,ear_priority(grid,cell,a,c,after(bits,c)));
            }
            @if(!one_shot) { priorities[i]=priority; }
            @if(one_shot) { grouped[i>>2u][i&3u]=priority; }
        }
        var found = false;
        while ready != 0u {
            var tip = firstTrailingBit(ready);
            @if(one_shot) {
                let lo=max(max(grouped[0],grouped[1]),max(grouped[2],grouped[3]));
                let hi=max(max(grouped[4],grouped[5]),max(grouped[6],grouped[7]));
                let m=max(lo,hi);
                let best=vec4f(max(max(m.x,m.y),max(m.z,m.w)));
                // First group, then first component. This preserves the
                // ascending scalar scan's exact tie order, including zero.
                var j=tip>>2u;
                while j<7u && !any(grouped[j]==best) {j++;}
                let matches=select(vec4u(),vec4u(1u,2u,4u,8u),grouped[j]==best);
                tip=4u*j+firstTrailingBit(matches.x|matches.y|matches.z|matches.w);
                grouped[j][tip&3u]=-2.0;
            }
            @if(!one_shot) {
                var rest = ready & (ready-1u);
                while rest != 0u {
                    let j = firstTrailingBit(rest);
                    rest &= rest-1u;
                    if priorities[j] > priorities[tip] { tip = j; }
                }
            }
            let flag = 1u << tip;
            ready &= ~flag;
            let left = before(bits,tip);
            let right = after(bits,tip);
            let a = (*cell).ring[left];
            let b = (*cell).ring[tip];
            let c = (*cell).ring[right];
            if turn(p,grid,cell,a,b,c) <= 0i { continue; }
            let near = (1u << left) | (1u << right);
            let stopped = blocker(p,grid,cell,a,b,c,bits & ~(near | flag));
            if stopped < 32u {
                wake[stopped] |= flag;
                continue;
            }
            if !append(cell,a,b,c) { return false; }
            bits &= ~flag;
            // A retained blocker still rules out this same ear.
            // Recheck the two changed triples and any tips whose
            // blocker disappeared. Stale notifications are harmless.
            dirty = near | wake[tip];
            found = true;
            break;
        }
        if !found { return false; }
    }
    let i = firstTrailingBit(bits);
    let a = (*cell).ring[i];
    let b = (*cell).ring[after(bits,i)];
    let c = (*cell).ring[before(bits,i)];
    return turn(p,grid,cell,a,b,c) > 0i && append(cell,a,b,c);
}

// Selected transverse boundaries already have a successor at every live
// corner. A three- or four-corner ring needs no general priority queue.
// Test both stored diagonals with the same exact turn and tie rules.
@if(one_shot)
fn small_ring(p:ptr<function,Patch>,grid:ptr<function,TurnGrid>,
              cell:ptr<function,Cell>,size:u32)->bool {
    let a=(*cell).ring[0];
    let b=(*cell).ring[1];
    let c=(*cell).ring[2];
    if size==3u {
        return turn(p,grid,cell,a,b,c)>0i && append(cell,a,b,c);
    }
    let d=(*cell).ring[3];
    let ac=min(ear_priority(grid,cell,0u,1u,2u),ear_priority(grid,cell,2u,3u,0u));
    let bd=min(ear_priority(grid,cell,3u,0u,1u),ear_priority(grid,cell,1u,2u,3u));
    for(var trial=0u;trial<2u;trial++){
        if (ac>bd)==(trial==0u) {
            if turn(p,grid,cell,a,b,c)>0i && turn(p,grid,cell,c,d,a)>0i {
                return append(cell,a,b,c) && append(cell,c,d,a);
            }
        } else {
            if turn(p,grid,cell,d,a,b)>0i && turn(p,grid,cell,b,c,d)>0i {
                return append(cell,d,a,b) && append(cell,b,c,d);
            }
        }
    }
    return false;
}

// Consume a retained cycle once. Exhaust paths with an original edge
// first. The rest must be wholly interior and still have to triangulate
// in parent winding. A hole cannot be tiled by positive exact turns.
@if(one_shot)
public fn next_ring(p:ptr<function,Patch>,cell:ptr<function,Cell>,
                    remaining:ptr<function,u32>,starts:u32)->u32 {
    let seeds=(*remaining)&starts;
    let start=firstTrailingBit(select(*remaining,seeds,seeds!=0u));
    var v=start;
    var size=0u;
    loop {
        if v>=(*p).n || ((*remaining)&(1u<<v))==0u || size>=VERTICES {return 0u;}
        if seeds==0u && (*p).masks[v]!=7u {return 0u;}
        (*remaining)&=~(1u<<v);
        (*cell).ring[size]=v;
        size++;
        v=firstTrailingBit((*p).selected[v]);
        if v==start {break;}
    }
    return size;
}

@if(one_shot)
public fn fill_selected(p:ptr<function,Patch>,grid:ptr<function,TurnGrid>,
                  axis:u32,sign:i32,live:u32,starts:u32,pieces:ptr<function,Pieces>)->bool {
    var cell:Cell;
    cell.axis=axis;
    cell.sign=sign;
    var remaining=live;
    while remaining!=0u {
        let size=next_ring(p,&cell,&remaining,starts);
        if size<3u {return false;}
        if size<=4u {
            if !small_ring(p,grid,&cell,size) {return false;}
        } else if !fill_ears(p,grid,&cell,size) {return false;}
    }
    write_pieces(p,&cell,pieces);
    return cell.count!=0u && (*pieces).count==cell.count;
}

// Build the boundary in parent winding, then consume each directed
// boundary edge exactly once. A terminal entered from the boundary
// continues along its constraint. One entered from a cut turns onto
// the next boundary edge. Skip holes, branches and corner contacts.
public fn paths(p: ptr<function,Patch>, g: ptr<function,Graph>, grid: ptr<function,TurnGrid>,
                axis: u32, sign: i32, pieces: ptr<function,Pieces>) -> bool {
    let n = (*p).n;
    // Separately inject an unsupported path before any cell is built.
    if n < 5u || n > VERTICES || !(*grid).enabled { return false; }
    var boundary = 7u;
    for (var i = 0u; i < n; i++) {
        let mask = (*p).masks[i];
        let degree = countOneBits((*p).required[i]);
        if i < 3u {
            if degree != 0u { return false; }
        } else if mask == 7u {
            if degree != 2u { return false; }
        } else {
            if degree != 1u || countOneBits(mask) != 2u { return false; }
            let j = firstTrailingBit((*p).required[i]);
            if j >= n || (mask | (*p).masks[j]) != 7u { return false; }
            boundary |= 1u << i;
            // Each mask lacks exactly the vertex opposite its edge.
        }
    }
    @if(!boundary_order) let ordered=n;
    @if(!boundary_order) if boundary == 7u || !order_points(p,g,grid) { return false; }
    // materialize already rejected rounded coincidences. Identical
    // exact points could not have survived with different rounding.
    // A retry with the original diagonals needs all interior ranks.
    @if(boundary_order)
    let ordered=select(countOneBits(boundary),n,(*p).original_order);
    @if(boundary_order)
    if boundary==7u || !order_subset(p,g,grid,select(boundary,0xffffffffu,(*p).original_order)) {return false;}
    var forward: array<u32,VERTICES>;
    for (var i = 0u; i < 3u; i++) {
        let j = (i+1u)%3u;
        let mask = (1u << i) | (1u << j);
        let limit=ordered;
        let reverse = (*g).rank[i] > (*g).rank[j];
        var a = i;
        for (var k = 0u; k < limit; k++) {
            let b = (*g).order[select(k,limit-1u-k,reverse)];
            if (*p).masks[b] == mask {
                forward[a] = b;
                a = b;
            }
        }
        forward[a] = j;
    }
    var cell: Cell;
    cell.axis = axis;
    cell.sign = sign;
    let expected = 2u*n-2u-countOneBits(boundary);
var open = boundary;
    for (var loop_id = 0u; loop_id < n && open != 0u; loop_id++) {
        let start = firstTrailingBit(open);
        var v = start;
        var edge = true;
        var previous = 0u;
        var used = 0u;
        var size = 0u;
        loop {
            if v >= n || size >= n || (used & (1u << v)) != 0u { return false; }
            used |= 1u << v;
            cell.ring[size] = v;
            size++;
            let u = v;
            if edge {
                if (open & (1u << u)) == 0u { return false; }
                open &= ~(1u << u);
                v = forward[u];
                edge = (*p).required[v] == 0u;
            } else {
                var chain = (*p).required[u];
                if (*p).masks[u] == 7u { chain &= ~(1u << previous); }
                if countOneBits(chain) != 1u { return false; }
                v = firstTrailingBit(chain);
                edge = (boundary & (1u << v)) != 0u;
            }
            previous = u;
            if v == start && edge { break; }
        }
        if size < 3u { return false; }

        @if(ranked_ears) {
            if (*p).original_order {
                if !fill(p,g,grid,&cell,size) { return false; }
            } else if !fill_ears(p,grid,&cell,size) {
                // Only a failed triangulation can benefit from a new
                // order. A structural decline goes to the general graph.
                @if(ranked_ears) { (*p).original_order=true; }
                return false;
            }
        }
        @if(!ranked_ears)
        if !fill(p,g,grid,&cell,size) { return false; }
    }
    if open != 0u || cell.count != expected { return false; }
    write_pieces(p,&cell,pieces);
    return true;
}

public fn write_pieces(p: ptr<function,Patch>, cell: ptr<function,Cell>, pieces: ptr<function,Pieces>) {
    var low = 0u;
    var link = 0u;
    for (var k = 0u; k < (*cell).count; k++) {
        var key = 0u;
        while link == 0u && low < VERTICES {
            link = (*cell).heads[low];
            low++;
        }
        if link == 0u { (*pieces).count = 0u; return; }
        let entry = (*cell).sorted[link-1u];
        key = entry & 65535u;
        link = entry >> 16u;
        let a = key >> 11u;
        let mid = (key >> 6u) & 31u;
        let hi = (key >> 1u) & 31u;
        let b = select(mid,hi,(key & 1u) != 0u);
        let c = mid+hi-b;
        let flags = (((*p).required[a] >> b) & 1u)
                  | ((((*p).required[b] >> c) & 1u) << 1u)
                  | ((((*p).required[c] >> a) & 1u) << 2u);
        (*pieces).triangles[k] = vec4u(a,b,c,flags);
    }
    (*pieces).count = (*cell).count;
}

// Each bit names a diagonal by its two endpoint ranks, lower
// first. A flip can only affect the four sides and new diagonal.
// Revisit those edges even if the changed triangle traverses the
// side from the higher-ranked endpoint.
fn schedule(g: ptr<function,Graph>, i: u32, j: u32) {
    let a = (*g).rank[i];
    let b = (*g).rank[j];
    (*g).edges[min(a,b)] |= 1u << max(a,b);
}

// The path walker leaves the full sign table unused. Reuse each
// directed entry for the incident triangle and its opposite corner.
// Store in parent winding. A zero word denotes the outside.
fn install(g: ptr<function,Graph>, pieces: ptr<function,Pieces>,
           id: u32, i: u32, j: u32, k: u32) {
    schedule(g,i,j);
    schedule(g,j,k);
    schedule(g,k,i);
    let ref_id = (id+1u) << 5u;
    store_entry(g,VERTICES*i+j,ref_id | k);
    store_entry(g,VERTICES*j+k,ref_id | i);
    store_entry(g,VERTICES*k+i,ref_id | j);
    (*pieces).triangles[id] = vec4u(i,j,k,0u);
}

// Same four sweeps, rank order, exact convexity and strict score as
// arrangement::repair. Query only the two incident triangles.
public fn repair_paths(p: ptr<function,Patch>, g: ptr<function,Graph>,
        grid: ptr<function,TurnGrid>, xyz: ptr<function,array<vec3f,VERTICES>>,
        axis: u32, sign: i32, pieces: ptr<function,Pieces>) {
    var cell: Cell;
    cell.axis = axis;
    cell.sign = sign;
    for (var id = 0u; id < (*pieces).count; id++) {
        let v = (*pieces).triangles[id];
        install(g,pieces,id,v.x,v.y,v.z);
    }
    let n = (*p).n;
    for (var sweep = 0u; sweep < 4u; sweep++) {
        var changed = false;
        for (var u = 0u; u < n; u++) {
            let i = (*g).order[u];
            for (var v = u+1u; v < n; v++) {
                // Edges already passed remain queued for the next
                // sweep. Re-read after each flip to see later ranks.
                let remaining = (*g).edges[u] & (0xffffffffu << v);
                if remaining == 0u { break; }
                v = firstTrailingBit(remaining);
                (*g).edges[u] &= ~(1u << v);
                let j = (*g).order[v];
                let a = entry(g,VERTICES*i+j);
                let b = entry(g,VERTICES*j+i);
                if a == 0u || b == 0u || ((*p).required[i] & (1u << j)) != 0u { continue; }
                let k = a & 31u;
                let l = b & 31u;
                if turn(p,grid,&cell,k,l,j) <= 0i || turn(p,grid,&cell,l,k,i) <= 0i { continue; }
                let prior = min(quality(xyz,i,j,k),quality(xyz,j,i,l));
                if min(quality(xyz,k,l,j),quality(xyz,l,k,i)) <= prior { continue; }
                store_entry(g,VERTICES*i+j,0u);
                store_entry(g,VERTICES*j+i,0u);
                install(g,pieces,(a >> 5u)-1u,k,l,j);
                install(g,pieces,(b >> 5u)-1u,l,k,i);
                changed = true;
            }
        }
        if !changed { break; }
    }
    for (var id = 0u; id < (*pieces).count; id++) {
        let v = (*pieces).triangles[id];
        _ = append(&cell,v.x,v.y,v.z);
    }
    write_pieces(p,&cell,pieces);
}
