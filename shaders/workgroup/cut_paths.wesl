@if(!bench_trial_index || bench_index_audit)
import super::arrangement::{entry,store_entry};
@if(bench_device_table)
import super::graph_table::clear_table;
// The open transverse case. Each boundary interval lies in one cell
// and every cut path is traversed twice, in opposite directions.
// Recover the original lexicographic diagonals without a table of
// all triples. Any unsupported cell falls back to the full arrangement.
import super::arrangement::{Patch,Graph,Pieces,TurnGrid,VERTICES,PIECES,order_points,quality,preview,preview_turn};
@if(bench_trial_index)
import super::repair_index::{Index,insert,erase,lookup};
@if(bench_trial_index && !bench_paths_only)
import super::arrangement::{arrange_grid,repair,emit};
import super::rational::projected_turn;
@if(boundary_order)
import super::arrangement::order_subset;
@if(bench_repair_capture)
import super::repair_probe::{begin_repair,observe,flip_step};
@if(bench_chord_capture)
import super::chord_probe::{begin_record,record_query};
@if(bench_short_turns)
import super::rational::short_turn;
@if(bench_half_visibility) enable f16;

@if((boundary_order && ((!ranked_ears && (!bench_ear_retry || !bench_first_only)) || bench_chord_capture || bench_full_repair)) || ((bench_edge_audit || bench_edge_lists) && !boundary_order))
const_assert false;

public struct Cell {
    axis: u32,
    sign: i32,
    ring: array<u32,VERTICES>,
    sorted: array<u32,PIECES>,
    @if(!bench_insertion_order) heads: array<u32,VERTICES>,
    count: u32,
}

public fn turn(p: ptr<function,Patch>, grid: ptr<function,TurnGrid>, cell: ptr<function,Cell>,
        i: u32, j: u32, k: u32) -> i32 {
    @if(bench_path_counts) { (*grid).path_counts.x++; }
    if ((*p).masks[i] | (*p).masks[j] | (*p).masks[k]) != 7u {
        @if(bench_path_counts && !bench_count_zeros) { (*grid).path_counts.y++; }
        return 0i;
    }
    var fast = preview_turn(grid,i,j,k);
    @if(bench_short_turns)
    if fast == 0i {
        fast = short_turn((*p).exact[i],(*p).exact[j],(*p).exact[k],(*cell).axis);
    }
    @if(bench_fine_audit)
    if fast != 0i && fast != projected_turn((*p).exact[i],(*p).exact[j],(*p).exact[k],(*cell).axis) {
        (*grid).mismatch = true;
    }
    if fast != 0i { return fast*(*cell).sign; }
    @if(bench_path_counts) { (*grid).path_counts.z++; }
    let s = projected_turn((*p).exact[i],(*p).exact[j],(*p).exact[k],(*cell).axis);
    @if(bench_path_counts && bench_count_zeros) { (*grid).path_counts.y += u32(s == 0i); }
    return s*(*cell).sign;
}

fn visible_chord(p: ptr<function,Patch>, g: ptr<function,Graph>, grid: ptr<function,TurnGrid>,
        cell: ptr<function,Cell>, bits: u32, pivot: u32, tip: u32) -> bool {
    let ok = clear_segment(p,g,grid,cell,bits,pivot,tip);
    @if(bench_chord_capture) { record_query(bits,pivot,tip,ok,&(*cell).ring); }
    return ok;
}

fn after(bits: u32, i: u32) -> u32 {
    let high = bits & (0xfffffffeu << i);
    return firstTrailingBit(select(bits,high,high != 0u));
}

// Shift only nonnegative 15-bit cell indices. In half precision all
// values and differences are integers between -2047 and 2047.
// A gap of two coarse cells implies an original gap of at least 17.
@if(bench_half_visibility || bench_integer_visibility)
public fn coarse_gap(a: vec2i, b: vec2i, c: vec2i, d: vec2i) -> bool {
    let x = min(a,b) >> vec2u(4u);
    let y = max(c,d) >> vec2u(4u);
    let u = min(c,d) >> vec2u(4u);
    let v = max(a,b) >> vec2u(4u);
    @if(bench_half_visibility) {
        return any(vec2h(x)-vec2h(y) >= vec2h(2.0h)) || any(vec2h(u)-vec2h(v) >= vec2h(2.0h));
    }
    @if(!bench_half_visibility) {
        return any(x-y >= vec2i(2i)) || any(u-v >= vec2i(2i));
    }
}

@if(bench_gap_audit || bench_gap_check)
public fn gap_stats(separated: bool, low: vec2i, high: vec2i, u: vec2i, v: vec2i) -> vec3u {
    let overlap = all(min(u,v) <= high) && all(max(u,v) >= low);
    return vec3u(1u,u32(separated),u32(separated && overlap));
}

// The pivot is the least vertex. Every collinear vertex before the
// tip therefore blocks the open segment. Test the remaining boundary
// edges for proper intersection. The caller has checked the pivot wedge.
// Each projected preview differs from its exact point by at most
// one cell per axis. Strict separation by more than two rules out
// a crossing or touch. Two points beyond the tip in lexicographic
// order cannot reach the chord either.
@if(!bench_full_visibility)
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
        @if(bench_half_visibility || bench_integer_visibility) {
            let separated = coarse_gap(a,b,u,v);
            @if(bench_gap_audit || bench_gap_check) {
                (*grid).stats += gap_stats(separated,low,high,u,v);
            }
            if separated { x = y; continue; }
        }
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

@if(bench_full_visibility)
fn clear_segment(p: ptr<function,Patch>, g: ptr<function,Graph>, grid: ptr<function,TurnGrid>,
                 cell: ptr<function,Cell>, bits: u32, pivot: u32, tip: u32) -> bool {
    let i = (*cell).ring[pivot];
    let j = (*cell).ring[tip];
    var x = i;
    var sx = 0i;
    var pos = after(bits,pivot);
    for (var step = 0u; step < VERTICES; step++) {
        if pos == pivot { return true; }
        let y = (*cell).ring[pos];
        var sy = 0i;
        if pos != tip {
            sy = turn(p,grid,cell,i,j,y);
            if sy == 0i && (*g).rank[y] < (*g).rank[j] { return false; }
        }
        if sx*sy < 0i {
            let a = turn(p,grid,cell,x,y,i);
            let b = turn(p,grid,cell,x,y,j);
            if a*b < 0i { return false; }
        }
        x = y;
        sx = sy;
        pos = after(bits,pos);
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
    @if(bench_insertion_order) {
        while n > 0u && (*cell).sorted[n-1u] > key {
            (*cell).sorted[n] = (*cell).sorted[n-1u];
            n--;
        }
        (*cell).sorted[n] = key;
    }
    @if(!bench_insertion_order) {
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
    }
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
    @if(bench_direct_cells)
    if size == 3u {
        let a = (*cell).ring[0];
        let b = (*cell).ring[1];
        let c = (*cell).ring[2];
        return turn(p,grid,cell,a,b,c) > 0i && append(cell,a,b,c);
    }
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
        @if(bench_direct_cells)
        if countOneBits(bits) == 4u {
            let c = (*cell).ring[pos];
            if turn(p,grid,cell,v,a,c) > 0i && turn(p,grid,cell,v,c,b) > 0i {
                if !append(cell,v,a,c) || !append(cell,v,c,b) { return false; }
            } else {
                if turn(p,grid,cell,a,c,b) <= 0i ||
                    !append(cell,v,a,b) || !append(cell,a,c,b) { return false; }
            }
            continue;
        }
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

// Operation-specific experiment. An ear is a consecutive triple
// with a strict turn and no other active vertex in the closed
// triangle. Crossings and vertices on the diagonal must not slip
// through an approximate priority. Only turn() decides the signs.
@if((bench_first_ear && bench_ear_both) || ((bench_first_ear || bench_ear_both) && !bench_cell_ears))
const_assert false;

@if((bench_shared_trace && (!ranked_ears || bench_contact_reuse)) ||
    (bench_shared_force && !ranked_ears) ||
    (bench_shared_branches && (!bench_shared_trace || !bench_shared_force)))
const_assert false;

@if(ranked_ears && (bench_ear_witness || bench_exact_turns || bench_gap_check || bench_fine_audit || bench_gap_audit ||
    bench_path_counts || bench_paths_trace || bench_thin_trace ||
    (bench_split_trace && (bench_shared_trace || bench_ranked_cost || bench_shared_force)) ||
    bench_turn_audit || bench_force_index || bench_index_audit || bench_chord_capture ||
    bench_repair_capture || bench_cache_audit || bench_full_repair || bench_trial_index))
const_assert false;

@if(ranked_ears && (bench_cell_ears || bench_fine_turns || !path_split ||
    ((bench_first_only || bench_survivors) && !one_shot) ||
    bench_ear_retry || !deferred_quality || bench_paths_only || bench_retile || bench_lex_split || bench_split_cost || bench_ear_exhaust))
const_assert false;

@if(bench_cell_ears && (!bench_first_only || bench_fine_turns))
const_assert false;

@if(bench_cell_ears || ranked_ears)
fn before(bits: u32,i: u32) -> u32 {
    let below = bits & ((1u << i)-1u);
    return firstLeadingBit(select(bits,below,below != 0u));
}

@if(bench_cell_ears || ranked_ears)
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

@if((bench_four_fault && !bench_four_audit) || (bench_edge_fault && !bench_edge_audit) || (bench_edge_retry_fault && !bench_edge_fault))
const_assert false;

@if((bench_four_scores && !ranked_ears && (!bench_cell_ears || bench_first_ear || !bench_ear_both)) || ((bench_four_finish || bench_four_audit) && !bench_four_scores))
const_assert false;

@if((bench_cell_ears && !bench_first_ear) || ranked_ears)
fn ear_priority(grid: ptr<function,TurnGrid>, cell: ptr<function,Cell>,
                a: u32,b: u32,c: u32) -> f32 {
    let x = preview(grid,(*cell).ring[a]);
    let u = preview(grid,(*cell).ring[b])-x;
    let v = preview(grid,(*cell).ring[c])-x;
    let d = (u.x*v.y-u.y*v.x)*(*cell).sign;
    let span = max(dot(u,u),max(dot(v,v),dot(u-v,u-v)));
    return f32(d)/f32(max(span,1i));
}

@if(bench_cell_ears || ranked_ears)
fn fill_ears(p: ptr<function,Patch>, grid: ptr<function,TurnGrid>,
             cell: ptr<function,Cell>, size: u32) -> bool {
    // Inject a real fill decline after entering the dense ring.
    @if(bench_shared_branches) if (*p).n==31u {return false;}
    var bits = 0xffffffffu >> (32u-size);
    // Rank with projected preview cells. Both dimensions fit in
    // [0,32767]. Scores may be tied or inaccurate without changing
    // the acceptance criteria. A negative score only delays a tip.
    @if(!one_shot || bench_cells || bench_four_scores)
    var priorities: array<f32,VERTICES>;
    // Scan all 32 possible tips in eight vectors. The determinant is
    // bounded by the longest squared edge, so -2 is below every score.
    // Removed and blocked tips stay inactive until marked dirty again.
    @if(one_shot && !bench_cells && !bench_four_scores)
    var grouped: array<vec4f,8>;
    @if(one_shot && !bench_cells && !bench_four_scores) {
        for (var i=0u; i<8u; i++) { grouped[i]=vec4f(-2.0); }
    }
    var wake: array<u32,VERTICES>;
    var ready = 0u;
    var dirty = bits;
    for (var count = size; count > 3u; count--) {
        @if(bench_ear_both || ranked_ears) if count == 4u { dirty = bits; }
        dirty &= bits;
        ready |= dirty;
        @if(bench_four_scores)
        if count==4u {
            // Opposite tips describe the same two children. The
            // priority is invariant to cyclic permutations because the
            // determinant and squared lengths are exact small integers.
            let a=firstTrailingBit(bits);
            let b=after(bits,a);
            let c=after(bits,b);
            let d=after(bits,c);
            let ac=min(ear_priority(grid,cell,d,a,b),ear_priority(grid,cell,b,c,d));
            let bd=min(ear_priority(grid,cell,a,b,c),ear_priority(grid,cell,c,d,a));
            priorities[a]=ac;
            priorities[c]=ac;
            priorities[b]=bd;
            priorities[d]=bd;
            @if(bench_four_audit) {
                @if(bench_four_fault) {priorities[a]=2.0;}
                var rest=bits;
                while rest!=0u {
                    let v=firstTrailingBit(rest);
                    rest&=rest-1u;
                    let u=before(bits,v);
                    let w=after(bits,v);
                    if priorities[v]!=min(ear_priority(grid,cell,u,v,w),
                                            ear_priority(grid,cell,u,w,after(bits,w))) {
                        (*p).rank_mismatch=true;
                        return false;
                    }
                }
            }
            @if(bench_four_finish) {
                // Ties go to the first live tip, just like the full
                // scan. Strict opposite sides exclude any blocker.
                let i=(*cell).ring[select(d,a,bd>ac)];
                let j=(*cell).ring[select(a,b,bd>ac)];
                let k=(*cell).ring[select(b,c,bd>ac)];
                let l=(*cell).ring[select(c,d,bd>ac)];
                if turn(p,grid,cell,i,j,k)>0i && turn(p,grid,cell,i,k,l)>0i {
                    if !append(cell,i,j,k) {return false;}
                    // The final triangle starts with the least live bit.
                    if bd>ac {return append(cell,i,k,l);}
                    return append(cell,k,l,i);
                }
            }
            dirty=0u;
        }
        @if(!bench_first_ear)
        while dirty != 0u {
            let i = firstTrailingBit(dirty);
            dirty &= dirty-1u;
            let a = before(bits,i);
            let c = after(bits,i);
            var priority = ear_priority(grid,cell,a,i,c);
            @if(bench_ear_both || ranked_ears) if count == 4u {
                priority = min(priority,ear_priority(grid,cell,a,c,after(bits,c)));
            }
            @if(!one_shot || bench_cells || bench_four_scores) { priorities[i]=priority; }
            @if(one_shot && !bench_cells && !bench_four_scores) { grouped[i>>2u][i&3u]=priority; }
        }
        var found = false;
        while ready != 0u {
            var tip = firstTrailingBit(ready);
            @if(one_shot && !bench_cells && !bench_four_scores) {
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
            @if(!bench_first_ear && (!one_shot || bench_cells || bench_four_scores)) {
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
@if(one_shot && !bench_cells)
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
@if(one_shot && !bench_cells)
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

@if(one_shot && !bench_cells)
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
    @if(bench_shared_branches) if n==5u {return false;}
    @if(bench_table_general) if n>3u {return false;}
    if n < 5u || n > VERTICES || !(*grid).enabled { return false; }
    @if(bench_edge_lists) var edge_points: vec3u;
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
            @if(bench_edge_lists) {edge_points[firstTrailingBit(mask^7u)] |= 1u << i;}
        }
    }
    @if(!boundary_order) let ordered=n;
    @if(!boundary_order) if boundary == 7u || !order_points(p,g,grid) { return false; }
    // materialize already rejected rounded coincidences. Identical
    // exact points could not have survived with different rounding.
    // A retry with the original diagonals needs all interior ranks.
    @if(boundary_order)
    let ordered=select(countOneBits(boundary),n,(*p).original_order);
    @if(bench_edge_lists)
    if boundary==7u || ((*p).original_order && !order_points(p,g,grid)) {return false;}
    @if(boundary_order && !bench_edge_lists)
    if boundary==7u || !order_subset(p,g,grid,select(boundary,0xffffffffu,(*p).original_order)) {return false;}
    @if(bench_chord_capture) { begin_record(p,g,grid,axis); }
    var forward: array<u32,VERTICES>;
    for (var i = 0u; i < 3u; i++) {
        let j = (i+1u)%3u;
        let mask = (1u << i) | (1u << j);
        @if(bench_edge_lists) var limit=ordered;
        @if(!bench_edge_lists) let limit=ordered;
        @if(bench_edge_lists) if !(*p).original_order {
            // The ranked fill never reads ranks. Link singleton points
            // directly and sort just the endpoints and nodes of each
            // multiply cut edge. Every retry restores the full order.
            let points=edge_points[(i+2u)%3u];
            if points==0u {forward[i]=j;continue;}
            if (points & (points-1u))==0u {
                let v=firstTrailingBit(points);
                forward[i]=v;
                forward[v]=j;
                continue;
            }
            limit=2u+countOneBits(points);
            if !order_subset(p,g,grid,points|mask) {return false;}
        }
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
    @if(bench_edge_fault && !bench_edge_retry_fault) {forward[0]=0u;}
    @if(bench_edge_retry_fault) if (*p).original_order {forward[0]=0u;}
    @if(bench_edge_audit) {
        if (*p).rank_mismatch {return false;}
        (*p).rank_mismatch=true;
        if !order_points(p,g,grid) {return false;}
        for (var i=0u;i<3u;i++) {
            let j=(i+1u)%3u;
            let mask=(1u<<i)|(1u<<j);
            var a=i;
            for (var k=0u;k<n;k++) {
                let b=(*g).order[select(k,n-1u-k,(*g).rank[i]>(*g).rank[j])];
                if (*p).masks[b]!=mask {continue;}
                if forward[a]!=b {return false;}
                a=b;
            }
            if forward[a]!=j {return false;}
        }
        (*p).rank_mismatch=false;
    }
    @if(bench_ranked_cost) if (*g).stop==4u {
        (*pieces).count=forward[0];
        return true;
    }
    var cell: Cell;
    cell.axis = axis;
    cell.sign = sign;
    let expected = 2u*n-2u-countOneBits(boundary);
    @if(one_shot || bench_survivors) var skipped = 0u;
    var open = boundary;
    for (var loop_id = 0u; loop_id < n && open != 0u; loop_id++) {
        @if(one_shot || bench_survivors) var votes = 0u;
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
                @if(one_shot || bench_survivors) if !(*p).complete {
                    votes |= select(1u,2u,((*p).selected[u] & chain) != 0u);
                }
                v = firstTrailingBit(chain);
                edge = (boundary & (1u << v)) != 0u;
            }
            previous = u;
            if v == start && edge { break; }
        }
        @if(one_shot || bench_survivors) if !(*p).complete {
            if size < 3u || votes == 0u || votes == 3u { return false; }
            @if(one_shot || bench_first_only) {
                let vertices = used & 7u;
                if ((*p).labels & (vertices << 3u)) != 0u { return false; }
                (*p).labels |= vertices << 3u;
                if votes == 2u { (*p).labels |= vertices; }
            }
            if votes == 1u {
                skipped += size-2u;
                continue;
            }
        }
        if size < 3u { return false; }
        @if(bench_ranked_cost) if (*g).stop==5u {
            (*pieces).count+=size-2u;
            continue;
        }

        @if(bench_team_ears) if (*p).team {
            // Each original corner occurs once. Every added point,
            // including each boundary endpoint, occurs twice. Keep
            // the same child count check as the serial walk.
            if cell.count+size>PIECES {return false;}
            for(var j=0u;j<size;j++){
                let u=cell.ring[j];
                let info=u|((*p).masks[u]<<5u)|(size<<8u);
                (*pieces).triangles[cell.count+j]=vec4u(info,(*p).required[u],vec2u(preview(grid,u)));
            }
            cell.count+=size;
            (*pieces).count+=size-2u;
            continue;
        }
        @if(bench_cell_ears && !bench_ear_retry)
        if !fill_ears(p,grid,&cell,size) { return false; }
        @if(bench_ear_retry || ranked_ears) {
            if (*p).original_order {
                if !fill(p,g,grid,&cell,size) { return false; }
            } else if !fill_ears(p,grid,&cell,size) {
                // Only a failed triangulation can benefit from a new
                // order. A structural decline goes to the general graph.
                @if(ranked_ears) { (*p).original_order=true; }
                return false;
            }
        }
        @if(!bench_cell_ears && !ranked_ears)
        if !fill(p,g,grid,&cell,size) { return false; }
    }
    @if(bench_ranked_cost) {
        if (*g).stop==5u {return open==0u && (*pieces).count==expected;}
        if (*g).stop==6u {(*pieces).count=cell.count;return true;}
    }
    @if(bench_team_ears) if (*p).team {
        if open!=0u || cell.count!=2u*n-3u || (*pieces).count!=expected {return false;}
        (*pieces).count=cell.count;
        return true;
    }
    @if(one_shot || bench_survivors)
    if open != 0u || cell.count == 0u || cell.count+skipped != expected { return false; }
    @if(!one_shot && !bench_survivors)
    if open != 0u || cell.count != expected { return false; }
    write_pieces(p,&cell,pieces);
    return true;
}

public fn write_pieces(p: ptr<function,Patch>, cell: ptr<function,Cell>, pieces: ptr<function,Pieces>) {
    @if(!bench_insertion_order) var low = 0u;
    @if(!bench_insertion_order) var link = 0u;
    for (var k = 0u; k < (*cell).count; k++) {
        @if(bench_insertion_order) let key = (*cell).sorted[k];
        @if(!bench_insertion_order) var key = 0u;
        @if(!bench_insertion_order) {
            while link == 0u && low < VERTICES {
                link = (*cell).heads[low];
                low++;
            }
            if link == 0u { (*pieces).count = 0u; return; }
            let entry = (*cell).sorted[link-1u];
            key = entry & 65535u;
            link = entry >> 16u;
        }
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
@if(!bench_all_diagonals)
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
    @if(!bench_all_diagonals) {
        schedule(g,i,j);
        schedule(g,j,k);
        schedule(g,k,i);
    }
    @if(!bench_trial_index || bench_index_audit) {
        let ref_id = (id+1u) << 5u;
        store_entry(g,VERTICES*i+j,ref_id | k);
        store_entry(g,VERTICES*j+k,ref_id | i);
        store_entry(g,VERTICES*k+i,ref_id | j);
    }
    (*pieces).triangles[id] = vec4u(i,j,k,0u);
}

// For the untimed differential check compare the entire trial index
// with the original directed entries, including absent and retired edges.
@if(bench_index_audit)
fn consistent(g: ptr<function,Graph>, pieces: ptr<function,Pieces>,
              index: ptr<function,Index>, n: u32) -> bool {
    for (var i = 0u; i < n; i++) {
        for (var j = i+1u; j < n; j++) {
            let pair = lookup(index,pieces,i,j);
            if any(pair != vec3u(entry(g,VERTICES*i+j),entry(g,VERTICES*j+i),0u)) {
                return false;
            }
        }
    }
    return true;
}

// Same four sweeps, rank order, exact convexity and strict score as
// arrangement::repair. Query only the two incident triangles.
public fn repair_paths(p: ptr<function,Patch>, g: ptr<function,Graph>,
        grid: ptr<function,TurnGrid>, xyz: ptr<function,array<vec3f,VERTICES>>,
        axis: u32, sign: i32, pieces: ptr<function,Pieces>) {
    var cell: Cell;
    cell.axis = axis;
    cell.sign = sign;
    @if(bench_device_table) {clear_table();}
    @if(bench_repair_capture) { begin_repair((*p).n,pieces); }
    @if(bench_trial_index) var index: Index;
    @if(bench_index_audit || bench_force_index) { (*g).repairs = 1u; }
    for (var id = 0u; id < (*pieces).count; id++) {
        let v = (*pieces).triangles[id];
        install(g,pieces,id,v.x,v.y,v.z);
        @if(bench_trial_index) { insert(&index,id,v.xyz); }
    }
    let n = (*p).n;
    @if(bench_index_audit)
    if !consistent(g,pieces,&index,n) { (*pieces).count = 0u; return; }
    for (var sweep = 0u; sweep < 4u; sweep++) {
        var changed = false;
        for (var u = 0u; u < n; u++) {
            let i = (*g).order[u];
            for (var v = u+1u; v < n; v++) {
                @if(!bench_all_diagonals) {
                    // Edges already passed remain queued for the next
                    // sweep. Re-read after each flip to see later ranks.
                    let remaining = (*g).edges[u] & (0xffffffffu << v);
                    if remaining == 0u { break; }
                    v = firstTrailingBit(remaining);
                    (*g).edges[u] &= ~(1u << v);
                }
                let j = (*g).order[v];
                @if(!bench_trial_index) let a = entry(g,VERTICES*i+j);
                @if(!bench_trial_index) let b = entry(g,VERTICES*j+i);
                @if(bench_trial_index) var pair = lookup(&index,pieces,i,j);
                @if(bench_force_index)
                if (*g).repairs > 1u && pair.x != 0u {
                    // Corrupt an indexed piece after a real flip. Both
                    // membership and byte lookups must reject its winding.
                    (*pieces).triangles[(pair.x >> 5u)-1u] = vec4u();
                    pair = lookup(&index,pieces,i,j);
                    if pair.z == 0u { (*pieces).count = 0u; return; }
                }
                @if(bench_trial_index) let a = pair.x;
                @if(bench_trial_index) let b = pair.y;
                @if(bench_trial_index) if pair.z != 0u {
                    // Start the reference from the immutable patch. The
                    // isolated memory experiment can only refuse.
                    (*pieces).count = 0u;
                    @if(!bench_paths_only && !bench_index_audit) {
                        @if(bench_force_index) let repair_count = (*g).repairs | 0x80000000u;
                        *g = Graph();
                        @if(bench_force_index) { (*g).repairs = repair_count; }
                        let expected = arrange_grid(p,axis,g,grid);
                        if expected == 0u { return; }
                        repair(g,n,xyz);
                        *pieces = emit(g,n,expected);
                    }
                    return;
                }
                @if(bench_repair_capture) { observe(i,j,a,b); }
                if a == 0u || b == 0u || ((*p).required[i] & (1u << j)) != 0u { continue; }
                let k = a & 31u;
                let l = b & 31u;
                if turn(p,grid,&cell,k,l,j) <= 0i || turn(p,grid,&cell,l,k,i) <= 0i { continue; }
                let prior = min(quality(xyz,i,j,k),quality(xyz,j,i,l));
                if min(quality(xyz,k,l,j),quality(xyz,l,k,i)) <= prior { continue; }
                @if(!bench_trial_index || bench_index_audit) {
                    store_entry(g,VERTICES*i+j,0u);
                    store_entry(g,VERTICES*j+i,0u);
                }
                @if(bench_trial_index) {
                    let first = (a >> 5u)-1u;
                    let second = (b >> 5u)-1u;
                    erase(&index,first,vec3u(i,j,k));
                    erase(&index,second,vec3u(j,i,l));
                    insert(&index,first,vec3u(k,l,j));
                    insert(&index,second,vec3u(l,k,i));
                }
                @if(bench_repair_capture) { flip_step(); }
                install(g,pieces,(a >> 5u)-1u,k,l,j);
                install(g,pieces,(b >> 5u)-1u,l,k,i);
                @if(bench_index_audit || bench_force_index) { (*g).repairs++; }
                @if(bench_index_audit)
                if !consistent(g,pieces,&index,n) { (*pieces).count = 0u; return; }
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
