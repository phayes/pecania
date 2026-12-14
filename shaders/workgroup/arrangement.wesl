// A bounded planar straight-line graph inside one original triangle.
// All vertices are given. Adding a diagonal never constructs a new point.
// See docs/corefinement.md for the exact predicates and capacity.
import super::rational::{RationalPoint,compare_points,projected_turn};
import super::layout::INVALID;
@if(bench_device_table)
import super::graph_table::{table_read,table_write,clear_table};
import super::triangle::triangle_frame;
import super::turn_filter::certified_turn;
@if(bench_fine_turns || bench_mixed_turns)
import super::turn_filter::fine_turn;

@if(bench_fine_turns && (bench_packed_preview || bench_half_visibility || bench_integer_visibility || bench_mixed_turns))
const_assert false;

@if((bench_table_striped || bench_table_borrow || bench_table_trace) && !bench_device_table)
const_assert false;

public const WIDE_VERTICES = 32u;
public const WIDE_PIECES = 2u * WIDE_VERTICES - 5u;
const_assert WIDE_VERTICES <= 32u && WIDE_PIECES < 64u;

@if(!wide_split)
public const VERTICES = 24u;
@if(!wide_split)
public const PIECES = 43u;
// 32 bits per adjacency mask. A triangle with 29 interior points can
// contain at most 59 children, within the six-bit piece index.
@if(wide_split)
public const VERTICES = WIDE_VERTICES;
@if(wide_split)
public const PIECES = WIDE_PIECES;

public struct Patch {
    n: u32,
    key: array<vec2u,VERTICES>,
    exact: array<RationalPoint,VERTICES>,
    masks: array<u32,VERTICES>,
    required: array<u32,VERTICES>,
    @if(one_shot || bench_survivors) selected: array<u32,VERTICES>,
    @if(one_shot || bench_survivors) complete: bool,
    @if(one_shot) operation: u32,
    @if(one_shot || bench_first_only) labels: u32,
    @if(bench_ear_retry || ranked_ears) original_order: bool,
    @if(bench_team_ears) team:bool,
    @if(bench_four_audit || bench_edge_audit) rank_mismatch: bool,
    @if(one_shot || bench_cache_rounding) endpoint: array<u32,VERTICES>,
}

fn equal_hit(a: RationalPoint, b: RationalPoint) -> bool {
    // Identical denominators need only equality of the three signed
    // numerators. Independently constructed hits can differ in scale.
    @if(!bench_general_events)
    if all(a.d.words == b.d.words) {
        return all(a.xyz[0].words == b.xyz[0].words) &&
               all(a.xyz[1].words == b.xyz[1].words) &&
               all(a.xyz[2].words == b.xyz[2].words);
    }
    return compare_points(a,b) == 0i;
}

// Corners 0..2 must already occupy their own rows. A cut on an
// original corner replaces its one-sided key with a key on both sides.
public fn include_cut(p: ptr<function,Patch>, key: vec2u, mask: u32, point: RationalPoint) -> u32 {
    var unused: CutIndex;
    return include(p,key,mask,point,&unused,false);
}

// A fresh index belongs to one patch starting with its three original
// corners. Pass it to every insertion until that patch is complete.
// Bits refer to the original insertion order, even on collisions.
public struct CutIndex {
    seen: array<u32,16>,
}

public fn include_indexed(p: ptr<function,Patch>, key: vec2u, mask: u32, point: RationalPoint,
                           index: ptr<function,CutIndex>) -> u32 {
    @if(bench_general_events || bench_linear_keys)
    return include(p,key,mask,point,index,false);
    @if(!bench_general_events && !bench_linear_keys)
    return include(p,key,mask,point,index,true);
}

fn include(p: ptr<function,Patch>, key: vec2u, mask: u32, point: RationalPoint,
           index: ptr<function,CutIndex>, indexed: bool) -> u32 {
    if mask == 0u || mask > 7u || any(key == vec2u(INVALID)) { return INVALID; }
    if countOneBits(mask) == 1u {
        let i = firstTrailingBit(mask);
        let old = (*p).key[i];
        if any((old != vec2u(INVALID)) & (old != key)) { return INVALID; }
        if !equal_hit((*p).exact[i],point) { return INVALID; }
        (*p).key[i] = key;
        return i;
    }
    let n = (*p).n;
    let h = (key.x ^ key.y ^ (key.y >> 4u) ^ (key.x >> 4u)) & 15u;
    var pending = (*index).seen[h];
    for (var i = 3u; i < n; i++) {
        if indexed {
            if pending == 0u { break; }
            i = firstTrailingBit(pending);
            if i < 3u || i >= n { return INVALID; }
            pending &= pending-1u;
        }
        if all((*p).key[i] == key) {
            if (*p).masks[i] != mask || !equal_hit((*p).exact[i],point) { return INVALID; }
            return i;
        }
    }
    if n == VERTICES { return VERTICES; }
    if indexed { (*index).seen[h] |= 1u << n; }
    (*p).key[n] = key;
    (*p).exact[n] = point;
    (*p).masks[n] = mask;
    (*p).n++;
    return n;
}

// One bit per vertex. left[VERTICES*i+j] contains those strictly to the
// left of i -> j. Adjacency and barrier masks are symmetric.
public struct Graph {
    // Placement trials never allocate a second, private table.
    @if(!bench_device_table && (!bench_paths_only || !bench_trial_index))
    left: array<u32,VERTICES*VERTICES>,
    edges: array<u32,VERTICES>,
    barriers: array<u32,VERTICES>,
    order: array<u32,VERTICES>,
    rank: array<u32,VERTICES>,
    @if(!bench_old_graph) before: array<u32,VERTICES>,
    @if(bench_turn_audit) counts: vec2u,
    @if(bench_split_cost || bench_ranked_cost) stop: u32,
    @if(bench_index_audit || bench_force_index) repairs: u32,
}

// Both the exact visibility table and the directed repair index
// have one owner. Placement never changes the format of an entry.
@if(!bench_paths_only || !bench_trial_index)
public fn entry(g:ptr<function,Graph>,i:u32)->u32 {
    @if(bench_device_table) return table_read(i);
    @if(!bench_device_table) return (*g).left[i];
}

@if(!bench_paths_only || !bench_trial_index)
public fn store_entry(g:ptr<function,Graph>,i:u32,v:u32) {
    @if(bench_device_table) { table_write(i,v); }
    @if(!bench_device_table) { (*g).left[i]=v; }
}

@if(!bench_paths_only || !bench_trial_index)
fn add_left(g:ptr<function,Graph>,i:u32,bit:u32) {
    store_entry(g,i,entry(g,i)|bit);
}

// Only split_blocks supplies a grid. Standalone callers can pass
// arbitrary rational constructions to arrange without a rounded preview.
public struct TurnGrid {
    enabled: bool,
    @if(!bench_packed_preview) xy: array<vec2i,VERTICES>,
    @if(bench_packed_preview) packed_xy: array<u32,VERTICES>,
    @if(bench_gap_audit || bench_gap_check) stats: vec3u,
    @if(bench_path_counts) path_counts: vec3u,
    @if(bench_mixed_turns) fine: array<vec2i,VERTICES>,
    @if(bench_fine_audit) mismatch: bool,
    x: array<f32,VERTICES>,
}

// Each final preview cell is in [0,32767] by construction. Pre-shift
// coordinates can be much larger and are never packed.
@if(bench_packed_preview)
public fn pack_preview(q: vec2i) -> u32 {
    return u32(q.x) | (u32(q.y) << 16u);
}

public fn preview(g: ptr<function,TurnGrid>, i: u32) -> vec2i {
    @if(!bench_packed_preview)
    return (*g).xy[i];
    @if(bench_packed_preview) {
        let w = (*g).packed_xy[i];
        return vec2i(i32(w & 65535u),i32(w >> 16u));
    }
}

public fn preview_turn(grid: ptr<function,TurnGrid>, i: u32,j: u32,k: u32) -> i32 {
    let a = preview(grid,i);
    let b = preview(grid,j);
    let c = preview(grid,k);
    @if(bench_fine_turns) return fine_turn(a,b,c);
    @if(!bench_fine_turns) {
        let coarse = certified_turn(a,b,c);
        @if(bench_mixed_turns) if coarse == 0i {
            return fine_turn((*grid).fine[i],(*grid).fine[j],(*grid).fine[k]);
        }
        return coarse;
    }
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
                @if(bench_turn_audit) {
                    let exact = compare_points((*p).exact[k],(*p).exact[i]);
                    if exact != select(1i,-1i,(*grid).x[k] < (*grid).x[i]) { return false; }
                }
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

fn prepare(p: ptr<function,Patch>, g: ptr<function,Graph>, axis: u32,
           grid: ptr<function,TurnGrid>) -> bool {
    let n = (*p).n;
    if !order_points(p,g,grid) { return false; }
    @if(bench_device_table) {clear_table();}
    var prefix = 0u;
    for (var i = 0u; i < n; i++) {
        @if(!bench_old_graph) {
            (*g).before[(*g).order[i]] = prefix;
            prefix |= 1u << (*g).order[i];
        }
        for (var j = i+1u; j < n; j++) {
            for (var k = j+1u; k < n; k++) {
                var s = 0i;
                let boundary = (*grid).enabled &&
                    ((*p).masks[i] | (*p).masks[j] | (*p).masks[k]) != 7u;
                if (*grid).enabled && !boundary {
                    s = preview_turn(grid,i,j,k);
                }
                @if(bench_turn_audit || bench_fine_audit) {
                    let exact = projected_turn((*p).exact[i],(*p).exact[j],(*p).exact[k],axis);
                    if (boundary || s != 0i) && s != exact {
                        @if(bench_fine_audit) { (*grid).mismatch = true; }
                        return false;
                    }
                    @if(bench_turn_audit) { (*g).counts += vec2u(u32(boundary),u32(!boundary && s == 0i)); }
                }
                if !boundary && s == 0i {
                    s = projected_turn((*p).exact[i],(*p).exact[j],(*p).exact[k],axis);
                }
                if s == 0i { continue; }
                let b = select(k,j,s > 0i);
                let c = select(j,k,s > 0i);
                add_left(g,VERTICES*i+b,1u << c);
                add_left(g,VERTICES*b+c,1u << i);
                add_left(g,VERTICES*c+i,1u << b);
            }
        }
    }
    return true;
}

fn connect(g: ptr<function,Graph>, i: u32, j: u32, barrier: bool) {
    (*g).edges[i] |= 1u << j;
    (*g).edges[j] |= 1u << i;
    if barrier {
        (*g).barriers[i] |= 1u << j;
        (*g).barriers[j] |= 1u << i;
    }
}

fn between(g: ptr<function,Graph>, i: u32, j: u32) -> u32 {
    let off_line = entry(g,VERTICES*i+j) | entry(g,VERTICES*j+i);
    @if(!bench_old_graph) let bits = (*g).before[i] ^ (*g).before[j];
    @if(bench_old_graph) var bits = 0u;
    @if(bench_old_graph) {
        let low = min((*g).rank[i],(*g).rank[j]);
        let high = max((*g).rank[i],(*g).rank[j]);
        for (var k = low+1u; k < high; k++) { bits |= 1u << (*g).order[k]; }
    }
    return bits & ~(off_line | (1u << i) | (1u << j));
}

// For each existing edge that straddles the line i-j, see whether
// i and j also straddle the line of that edge. Strict tests suffice
// because an edge through another vertex is never inserted.
fn crosses(g: ptr<function,Graph>, i: u32, j: u32) -> bool {
    var a = entry(g,VERTICES*i+j);
    let b = entry(g,VERTICES*j+i);
    while a != 0u {
        let x = firstTrailingBit(a);
        a &= a-1u;
        var neighbors = (*g).edges[x] & b;
        while neighbors != 0u {
            let y = firstTrailingBit(neighbors);
            neighbors &= neighbors-1u;
            let u = entry(g,VERTICES*x+y);
            let v = entry(g,VERTICES*y+x);
            let straddles = ((u >> i) & (v >> j)) | ((u >> j) & (v >> i));
            if (straddles & 1u) != 0u { return true; }
        }
    }
    return false;
}

// Split a required link at every intervening vertex before adding
// it. This also handles coincident constraints of different lengths.
fn chain(g: ptr<function,Graph>, i: u32, j: u32) -> bool {
    let low = min((*g).rank[i],(*g).rank[j]);
    let high = max((*g).rank[i],(*g).rank[j]);
    let inner = between(g,i,j);
    var a = (*g).order[low];
    for (var k = low+1u; k <= high; k++) {
        let b = (*g).order[k];
        if k != high && (inner & (1u << b)) == 0u { continue; }
        if crosses(g,a,b) { return false; }
        connect(g,a,b,true);
        a = b;
    }
    return true;
}

public struct Pieces {
    // xyz are vertex indices, w has one cut flag per directed edge.
    triangles: array<vec4u,PIECES>,
    count: u32,
}

// Find the empty triangle to the left of edge i -> j.
fn opposite(g: ptr<function,Graph>, i: u32, j: u32) -> u32 {
    let left = entry(g,i*VERTICES+j);
    var possible = (*g).edges[i] & (*g).edges[j] & left;
    while possible != 0u {
        let k = firstTrailingBit(possible);
        possible &= possible-1u;
        if (left & entry(g,j*VERTICES+k) & entry(g,k*VERTICES+i)) == 0u { return k; }
    }
    return INVALID;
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

// Only flip unconstrained interior edges of strictly convex quads
// with a strict increase in the worse squared altitude / side ratio.
// Ignore ties, and stop after at most four sweeps in exact rank order.
public fn repair(g: ptr<function,Graph>, n: u32, p: ptr<function,array<vec3f,VERTICES>>) {
    for (var sweep = 0u; sweep < 4u; sweep++) {
        var changed = false;
        for (var u = 0u; u < n; u++) {
            let i = (*g).order[u];
            for (var v = u+1u; v < n; v++) {
                let j = (*g).order[v];
                if ((*g).edges[i] & ~(*g).barriers[i] & (1u << j)) == 0u { continue; }
                let k = opposite(g,i,j);
                let l = opposite(g,j,i);
                if k == INVALID || l == INVALID { continue; }
                if (entry(g,k*VERTICES+l) & (1u << j)) == 0u ||
                   (entry(g,l*VERTICES+k) & (1u << i)) == 0u { continue; }
                let prior = min(quality(p,i,j,k),quality(p,j,i,l));
                if min(quality(p,k,l,j),quality(p,l,k,i)) <= prior { continue; }
                (*g).edges[i] &= ~(1u << j);
                (*g).edges[j] &= ~(1u << i);
                connect(g,k,l,false);
                changed = true;
            }
        }
        if !changed { break; }
    }
}

// Keep the exact turns and constraints for a possible second emission.
// Supply a zero-initialized graph. Zero expected pieces means failure.
public fn arrange(p: ptr<function,Patch>, axis: u32, g: ptr<function,Graph>) -> u32 {
    var grid: TurnGrid;
    return arrange_grid(p,axis,g,&grid);
}

// A nonempty grid must bound the corresponding exact points and masks
// must be those of the certified source incidences.
public fn arrange_grid(p: ptr<function,Patch>, axis: u32, g: ptr<function,Graph>,
                       grid: ptr<function,TurnGrid>) -> u32 {
    let n = (*p).n;
    if n < 3u || n > VERTICES || axis > 2u { return 0u; }
    if !prepare(p,g,axis,grid) { return 0u; }
    @if(bench_split_cost) if (*g).stop == 3u { return 0u; }
    var boundary = 0u;
    for (var i = 0u; i < n; i++) {
        boundary += u32((*p).masks[i] != 7u);
        for (var j = i+1u; j < n; j++) {
            if (((*p).masks[i] | (*p).masks[j]) != 7u) && between(g,i,j) == 0u {
                connect(g,i,j,false);
            }
        }
    }
    for (var i = 0u; i < n; i++) {
        for (var j = i+1u; j < n; j++) {
            if ((*p).required[i] & (1u << j)) != 0u {
                if !chain(g,i,j) { return 0u; }
            }
        }
    }
    // Complete the graph to a maximal noncrossing straight-line graph.
    @if(bench_split_cost) if (*g).stop == 4u { return 0u; }
    var degree = 0u;
    for (var i = 0u; i < n; i++) { degree += countOneBits((*g).edges[i]); }
    let target_degree = 2u*(3u*n-3u-boundary);
    for (var u = 0u; u < n; u++) {
        @if(!bench_old_graph) if degree == target_degree { break; }
        let i = (*g).order[u];
        for (var v = u+1u; v < n; v++) {
            let j = (*g).order[v];
            if ((*g).edges[i] & (1u << j)) != 0u || between(g,i,j) != 0u { continue; }
            if !crosses(g,i,j) { connect(g,i,j,false); degree += 2u; }
        }
    }
    return 2u*n-2u-boundary;
}

public fn emit(g: ptr<function,Graph>, n: u32, expected: u32) -> Pieces {
    var out: Pieces;
    if expected == 0u { return out; }
    // Emit empty three-cycles, rejecting enclosing cycles even when
    // the enclosed vertices are not neighbors of all three corners.
    let ccw = (entry(g,1) & 4u) != 0u;
    for (var i = 0u; i < n; i++) {
        for (var j = i+1u; j < n; j++) {
            if ((*g).edges[i] & (1u << j)) == 0u { continue; }
            var others = ((*g).edges[i] & (*g).edges[j]) & (0xfffffffeu << j);
            while others != 0u {
                let k = firstTrailingBit(others);
                others &= others-1u;
                let positive = (entry(g,VERTICES*i+j) & (1u << k)) != 0u;
                let x = select(k,j,positive);
                let y = select(j,k,positive);
                if (entry(g,VERTICES*i+x) & entry(g,VERTICES*x+y) & entry(g,VERTICES*y+i)) != 0u { continue; }
                let b = select(y,x,ccw);
                let c = select(x,y,ccw);
                let flags = (((*g).barriers[i] >> b) & 1u)
                          | ((((*g).barriers[b] >> c) & 1u) << 1u)
                          | ((((*g).barriers[c] >> i) & 1u) << 2u);
                if out.count >= PIECES { return Pieces(); }
                out.triangles[out.count] = vec4u(i,b,c,flags);
                out.count++;
            }
        }
    }
    if out.count != expected { return Pieces(); }
    return out;
}

public fn triangulate(p: ptr<function,Patch>, axis: u32) -> Pieces {
    var g: Graph;
    let expected = arrange(p,axis,&g);
    return emit(&g,(*p).n,expected);
}
