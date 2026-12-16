// Exact arrangement and checked materialization of one source face.
import nibe_gpu::geom::predicates::orient2d_grid;
import super::layout::INVALID;
@if(bench_team_ears)
import super::team_slots::{reserve,PENDING};
@if(boundary_order)
import super::arrangement::order_points;
@if(fine_cut_ranges)
import super::cut_ranges::{detail,offsets};
import super::source::{SourceTriangle, source_triangle, HIT};
import super::projection::project_triangle;
@if(deferred_quality)
import super::triangle::point_supported;
import super::prepared::FaceFeatures;
import super::contact::{grid_face,grid_coordinates,face_units,planar,GridFace};
import super::rational::{grid_corner,rounded_point};
@if(one_shot || bench_cache_rounding)
import super::rational::RoundedPoint;
@if(bench_cache_projection)
import super::projection::Projection;
import super::pair::{Candidates,PairReport};
import super::intersection::{CUT_UNRESOLVED,CUT_AREA,CUT_SEGMENT};
import super::cuts::{Cuts,linked,EDGE_ID};
import super::arrangement::{Patch,Graph,TurnGrid,CutIndex,include_indexed,arrange_grid,repair,emit,VERTICES,PIECES};
@if(path_split)
import super::arrangement::Pieces;
@if(bench_packed_preview)
import super::arrangement::pack_preview;
@if(path_split)
import super::cut_paths::paths;
@if(path_split && !bench_full_repair)
import super::cut_paths::repair_paths;
import super::turn_filter::{exponent,truncate_point,cell_shift,cell};
@if(compact_first)
import super::arrangement::{WIDE_VERTICES,WIDE_PIECES};
@if(bench_retile)
import super::retile::retile;

@if(bench_ear_witness && (!bench_ear_retry || !bench_first_only || bench_ear_exhaust))
const_assert false;

@if(bench_ear_exhaust && !bench_ear_retry)
const_assert false;

@if(bench_ear_retry && (!bench_cell_ears || bench_lex_split || bench_retile || !deferred_quality))
const_assert false;

@if(bench_survivors && ((!bench_paths_only && !one_shot) || !path_split || bench_general_events))
const_assert false;

public const SPLIT_OK = 1u;
public const TOO_DENSE = 2u;
public const BAD_CONSTRAINT = 3u;
public const PRECISION = 4u;
public const WEIGHTS = 5u;

// Retiling reads the full graph's sign masks. The path repair uses
// that same allocation for incident triangles instead.
@if(path_split && bench_retile)
const_assert false;

// Diagnostics share one reserved word per face.
@if((bench_first_only && (bench_gap_audit || bench_path_counts)) ||
    (bench_gap_audit && bench_path_counts) || ((bench_first_only || bench_gap_audit || bench_path_counts) &&
    (bench_index_audit || bench_force_index || bench_paths_trace || bench_turn_audit ||
     bench_thin_trace || bench_split_trace || bench_split_cost)))
const_assert false;

@if((bench_gap_audit || bench_gap_check) && (!path_split || bench_full_visibility ||
    (!bench_half_visibility && !bench_integer_visibility)))
const_assert false;

// Isolate the logical index allocation in a benchmark limited to
// open paths. Unsupported geometry must refuse before publication.
@if(bench_paths_only && (!path_split || bench_full_repair || bench_index_audit || bench_split_cost || bench_turn_audit))
const_assert false;

public struct Corner {
    position: vec3f,
    a: u32,
    weights: vec3f,
    b: u32,
}

// Source face and operand are implicit in the slot. Piece w holds
// one barrier bit per directed edge, starting at its first corner.
public struct FaceSplit {
    // Adaptive jobs first run the compact arithmetic in wide storage.
    // A retry can keep each lane's successful prefix in place.
    @if(compact_first) corners: array<Corner,WIDE_VERTICES>,
    @if(compact_first) pieces: array<vec4u,WIDE_PIECES>,
    @if(!compact_first)
    corners: array<Corner,VERTICES>,
    @if(!compact_first)
    pieces: array<vec4u,PIECES>,
    vertices: u32,
    count: u32,
    status: u32,
    reserved: u32,
}

@if(!fused_boolean)
public alias Splits = ptr<storage,array<FaceSplit>,read>;
@if(fused_boolean)
public alias Splits = ptr<storage,array<FaceSplit>,read_write>;

public fn corner_key(c: Corner) -> vec2u {
    return vec2u(c.a,c.b);
}

fn failed(reason: u32) -> FaceSplit {
    var out: FaceSplit;
    out.status = reason;
    return out;
}

// The profiling kernel reads the first failing check on each face.
// Normal jobs retain the public reason and a zero reserved word.
fn precision_failure(check: u32) -> FaceSplit {
    var out = failed(PRECISION);
    @if(bench_split_trace)
    { out.reserved = check; }
    return out;
}

// The marker and the scanner must partition the same candidate rows.
public fn block_stride(count: u32) -> u32 {
    return max(1u,(count+31u)/32u);
}

fn collect(p: ptr<function,Patch>, side: u32, face: u32, r: PairReport,
           ids: Candidates, cuts: Cuts, shared_cell: ptr<function,bool>, blocks: u32) -> u32 {
    // Visit occupied blocks and rows in ascending order, retaining
    // the corner insertion order and first failure of a full scan.
    var lookup: CutIndex;
    @if(!bench_linear_scan) var bits = blocks;
    @if(!bench_linear_scan) var end = 0u;
    @if(fine_cut_ranges) var start=0u;
    @if(fine_cut_ranges) var mask=0u;
    for (var k = 0u; k < r.count; k++) {
        @if(!bench_linear_scan)
        if k == end {
            if bits == 0u { break; }
            let stride = block_stride(r.count);
            k = firstTrailingBit(bits)*stride;
            if k >= r.count { break; }
            end = k+stride;
            @if(fine_cut_ranges) if detail!=0u {
                start=k;
                mask=offsets(firstTrailingBit(bits));
            }
            bits &= bits-1u;
        }
        @if(fine_cut_ranges)
        if detail!=0u {
            // The two hashes can collide independently. Another
            // face may have set only the coarse bit for this row.
            if mask==0u { k=end-1u; continue; }
            k=start+firstTrailingBit(mask);
            mask&=mask-1u;
            if k>=r.count { break; }
        }
        let row = r.base+k;
        if (*ids)[row][side] != face { continue; }
        // Two vertices of a segment are linked by definition. Keep
        // the same key, coordinate, incidence and capacity checks.
        @if(path_split && !bench_general_events)
        if (*cuts)[row].kind == CUT_SEGMENT && (*cuts)[row].count == 2u {
            @if(one_shot || bench_cache_rounding) let first_a=(*p).n;
            let a = (*cuts)[row].vertices[0];
            let i = include_indexed(p,a.key,select(a.on_a,a.on_b,side == 1u),a.point,&lookup);
            if i == VERTICES { return TOO_DENSE; }
            if i == INVALID { return BAD_CONSTRAINT; }
            @if(one_shot || bench_cache_rounding) let first_b=(*p).n;
            let b = (*cuts)[row].vertices[1];
            let j = include_indexed(p,b.key,select(b.on_a,b.on_b,side == 1u),b.point,&lookup);
            if j == VERTICES { return TOO_DENSE; }
            if j == INVALID || i == j { return BAD_CONSTRAINT; }
            @if(one_shot || bench_cache_rounding) {
                // Use only the record which installed p.exact. An
                // equal point from another plane may have a different
                // denominator and must not change a range refusal.
                // start() limits k to fewer than 262144 candidates.
                if i==first_a { (*p).endpoint[i]=2u*k+1u; }
                if j==first_b { (*p).endpoint[j]=2u*k+2u; }
            }
            @if(one_shot || bench_survivors) if !(*p).complete {
                let direction = (*cuts)[row].vertices[2].on_a;
                if direction < 1u || direction > 2u || (*cuts)[row].coplanar != 0u ||
                    ((*p).required[i] & (1u << j)) != 0u { return BAD_CONSTRAINT; }
                @if(one_shot) let op = (*p).operation;
                @if(!one_shot) let op = r.visits ^ 0x53454c00u;
                if op < 1u || op > 4u { return BAD_CONSTRAINT; }
                let inside = (direction == 2u) != (side == 1u);
                let want = op == 2u || (op == 3u && side == 1u) || (op == 4u && side == 0u);
                if inside == want { (*p).selected[i] |= 1u << j; }
                else { (*p).selected[j] |= 1u << i; }
            }
            (*p).required[i] |= 1u << j;
            (*p).required[j] |= 1u << i;
            continue;
        }
        let c = (*cuts)[row];
        @if(one_shot || bench_survivors) if !(*p).complete && c.count != 0u { return BAD_CONSTRAINT; }
        if c.count > 6u || c.kind == CUT_UNRESOLVED { return BAD_CONSTRAINT; }
        if c.kind == CUT_AREA { *shared_cell = true; }
        var indices: array<u32,6>;
        for (var i = 0u; i < c.count; i++) {
            let v = c.vertices[i];
            let mask = select(v.on_a,v.on_b,side == 1u);
            let index = include_indexed(p,v.key,mask,v.point,&lookup);
            if index == VERTICES { return TOO_DENSE; }
            if index == INVALID { return BAD_CONSTRAINT; }
            indices[i] = index;
            for (var j = 0u; j < i; j++) {
                if !linked(c.vertices[j],v,c.kind) { continue; }
                let a = indices[j];
                if a == index { return BAD_CONSTRAINT; }
                (*p).required[a] |= 1u << index;
                (*p).required[index] |= 1u << a;
            }
        }
    }
    return SPLIT_OK;
}

public fn orientation(t: GridFace, axis: u32) -> i32 {
    if !t.ok { return 0i; }
    return orient2d_grid(planar(t.p[0],axis),planar(t.p[1],axis),planar(t.p[2],axis));
}

// A nonzero turn on the requested axis also proves nondegeneracy.
// Keep all three coordinate and span checks, including the dropped axis.
public fn child_turn(t: SourceTriangle, axis: u32) -> i32 {
    return orientation(grid_coordinates(t,face_units(t)),axis);
}

// For exact stored-coordinate predicates only. A nonzero projected turn
// is mandatory at emission. Never project, interpolate or prepare a
// surface from this zero-unit record. Parent frames remain strict.
@if(deferred_quality)
public fn predicate_triangle(a: vec3f, b: vec3f, c: vec3f) -> SourceTriangle {
    if !point_supported(a) || !point_supported(b) || !point_supported(c) { return SourceTriangle(); }
    let span = max(abs(b-a),max(abs(c-a),abs(c-b)));
    let scale = max(span.x,max(span.y,span.z));
    let bits = bitcast<u32>(scale);
    if bits < 0x30800000u || bits > 0x4e800000u { return SourceTriangle(); }
    @if(bench_floor)
    {
        let ab = (b-a)/scale;
        let ac = (c-a)/scale;
        let bc = (c-b)/scale;
        let limit = max(dot(ab,ab),max(dot(ac,ac),dot(bc,bc)))/65536.0;
        let n = cross(ab,ac);
        if dot(n,n) <= limit*limit { return SourceTriangle(); }
    }
    return SourceTriangle(a,0.0,b,HIT,c,vec3f());
}

// A transverse key identifies either a source edge or a face interior.
// For an edge, project onto that segment directly. Masking an interior
// projection and rescaling can slide a crossing along a thin triangle.
// Distances from both ends avoid cancellation near the endpoints.
@if(one_shot && !bench_cells)
public fn donor(t:SourceTriangle,p:vec3f,mask:u32)->vec3f {
    if t.kind!=HIT || !point_supported(p) {return vec3f();}
    var w=vec3f();
    if mask==7u {
        let hit=project_triangle(t,p);
        if hit.status!=HIT {return vec3f();}
        w=hit.barycentric;
    } else {
        if mask>7u || countOneBits(mask)!=2u {return vec3f();}
        let i=firstTrailingBit(mask);
        let j=firstLeadingBit(mask);
        let v=array(t.a,t.b,t.c);
        let e=v[j]-v[i];
        w[i]=max(0.0,dot(e,v[j]-p));
        w[j]=max(0.0,dot(e,p-v[i]));
    }
    let total=w.x+w.y+w.z;
    if !(total>0.0) {return vec3f();}
    return w/total;
}

public fn materialize(out: ptr<function,FaceSplit>, p: ptr<function,Patch>, units: vec3u,
               original: SourceTriangle, cuts:Cuts, base:u32, side:u32, direct:bool, weights:bool) -> u32 {
    for (var i = 0u; i < (*p).n; i++) {
        let key = (*p).key[i];
        if i < 3u {
            let pos = array(original.a,original.b,original.c);
            var w = vec3f();
            w[i] = 1.0;
            (*out).corners[i] = Corner(pos[i],key.x,w,key.y);
            continue;
        }
        @if(!one_shot && !bench_cache_rounding)
        let rounded = rounded_point((*p).exact[i],units);
        @if(one_shot || bench_cache_rounding) let ref_id=(*p).endpoint[i];
        @if(one_shot || bench_cache_rounding) var rounded:RoundedPoint;
        @if(one_shot || bench_cache_rounding) {
            if ref_id==0u {
                rounded=rounded_point((*p).exact[i],units);
            } else {
                let value=(*cuts)[base+(ref_id-1u)/2u].vertices[3u+(ref_id-1u)%2u].point.xyz[0].words;
                rounded=RoundedPoint(bitcast<vec3f>(value.xyz),value.w==1u);
                @if(bench_cache_audit) {
                    let check=rounded_point((*p).exact[i],units);
                    if any(value!=vec4u(bitcast<vec3u>(check.xyz),u32(check.ok))) {return BAD_CONSTRAINT;}
                }
            }
        }
        if !rounded.ok { return PRECISION; }
        for (var j = 0u; j < i; j++) {
            if all((*out).corners[j].position == rounded.xyz) {
                @if(bench_split_trace)
                { (*out).reserved = 1u; }
                return PRECISION;
            }
        }
        @if(one_shot && !bench_cells) if direct {
            var coord=vec3f();
            if weights {
                coord=donor(original,rounded.xyz,(*p).masks[i]);
                if all(coord==vec3f()) {return WEIGHTS;}
            }
            (*out).corners[i] = Corner(rounded.xyz,key.x,coord,key.y);
            continue;
        }
        @if(!bench_cache_projection)
        let h = project_triangle(original,rounded.xyz);
        @if(bench_cache_projection) var h:Projection;
        @if(bench_cache_projection) {
            if ref_id==0u {
                h=project_triangle(original,rounded.xyz);
            } else {
                let value=(*cuts)[base+(ref_id-1u)/2u].vertices[3u+(ref_id-1u)%2u].point.xyz[side+1u].words;
                h.barycentric=bitcast<vec3f>(value.xyz);
                h.status=value.w;
                @if(bench_cache_audit) {
                    let check=project_triangle(original,rounded.xyz);
                    if any(value!=vec4u(bitcast<vec3u>(check.barycentric),check.status)) {return BAD_CONSTRAINT;}
                }
            }
        }
        if h.status != HIT { return WEIGHTS; }
        // Attribute interpolation is approximate. Preserve exact
        // source-edge zeros even if projection moved off that edge.
        let mask = (vec3u((*p).masks[i]) & vec3u(1u,2u,4u)) != vec3u();
        let w = select(vec3f(),h.barycentric,mask);
        let total = w.x+w.y+w.z;
        if !(total > 0.0) { return WEIGHTS; }
        (*out).corners[i] = Corner(rounded.xyz,key.x,w/total,key.y);
    }
    return SPLIT_OK;
}

public fn turn_grid(face: ptr<function,FaceSplit>, axis: u32, grid: ptr<function,TurnGrid>) {
    var scale = vec2u();
    let x = (axis+1u)%3u;
    let y = (axis+2u)%3u;
    for (var i = 0u; i < (*face).vertices; i++) {
        let p = (*face).corners[i].position;
        (*grid).x[i] = p.x;
        scale = max(scale,exponent(vec2f(p[x],p[y])));
    }
    var low = vec2i(0x1000000i);
    var high = -low;
    for (var i = 0u; i < (*face).vertices; i++) {
        let p = (*face).corners[i].position;
        let q = truncate_point(vec2f(p[x],p[y]),scale);
        @if(!bench_packed_preview) { (*grid).xy[i] = q; }
        @if(bench_mixed_turns) { (*grid).fine[i] = q; }
        @if(!bench_fine_turns) {
            low = min(low,q);
            high = max(high,q);
        }
    }
    @if(!bench_fine_turns) let shift = cell_shift(high-low);
    @if(!bench_fine_turns) for (var i = 0u; i < (*face).vertices; i++) {
        @if(!bench_packed_preview)
        { (*grid).xy[i] = cell((*grid).xy[i],low,shift); }
        @if(bench_packed_preview) {
            // Recompute the large intermediate instead of keeping a
            // second full-width array alive just for the conversion.
            let p = (*face).corners[i].position;
            let q = cell(truncate_point(vec2f(p[x],p[y]),scale),low,shift);
            (*grid).packed_xy[i] = pack_preview(q);
        }
    }
    (*grid).enabled = true;
}

// A complete split retains both sides. A new triangulation can
// precede the standard walk only if all stored children satisfy its
// strict first-pass tests. Rebuild in the original order on any
// uncertainty, including a poor frame acceptable for deferred quality.
@if(ranked_ears)
public fn checked_cells(out:ptr<function,FaceSplit>,pieces:ptr<function,Pieces>,
                 axis:u32,sign:i32,defer:bool)->bool {
    if (*pieces).count==0u {return false;}
    for(var i=0u;i<(*pieces).count;i++){
        let v=(*pieces).triangles[i];
        let a=(*out).corners[v.x].position;
        let b=(*out).corners[v.y].position;
        let c=(*out).corners[v.z].position;
        var child=source_triangle(a,b,c);
        @if(one_shot && !bench_cells)
        if defer && child.kind!=HIT {
            // Only the child turn test can use the predicate
            // record. Keep the same range and stored turn as complete Fast.
            child=predicate_triangle(a,b,c);
        }
        if child.kind!=HIT || child_turn(child,axis)!=sign {return false;}
    }
    // Test the worst case. Reject even the final valid child,
    // then verify that every live output matches the original walk.
    @if(bench_shared_force || bench_edge_retry_fault) if (*pieces).count!=0u {
        @if(bench_shared_trace) { (*out).reserved=4u; }
        return false;
    }
    (*out).count=(*pieces).count;
    for(var i=0u;i<(*pieces).count;i++){(*out).pieces[i]=(*pieces).triangles[i];}
    return true;
}

public fn split_face(side: u32, face: u32, t: SourceTriangle, f: FaceFeatures,
                     r: PairReport, ids: Candidates, cuts: Cuts) -> FaceSplit {
    return split_blocks(side,face,t,f,r,ids,cuts,0xffffffffu);
}

// Only when no nonempty cut refers to this face. Keep the original
// guards and write just the live prefix, with exactly the same weights,
// feature IDs and triangle order as split_blocks.
@if(packed_split)
public fn original_row(side: u32, t: SourceTriangle, f: FaceFeatures, units: vec3u,
        output: ptr<storage,array<FaceSplit>,read_write>, row: u32) -> u32 {
    if !grid_face(t,units).ok || any(f.vertices >= vec3u(EDGE_ID)) {
        (*output)[row] = failed(BAD_CONSTRAINT);
        return BAD_CONSTRAINT;
    }
    store_original(side,t,f,output,row,true);
    return SPLIT_OK;
}

// Direct selection has already checked the common grid and bounded all
// three feature IDs. The independent splitter checks them above.
@if(packed_split)
public fn store_original(side:u32,t:SourceTriangle,f:FaceFeatures,
        output:ptr<storage,array<FaceSplit>,read_write>,row:u32,weights:bool) {
    let v = array(t.a,t.b,t.c);
    for (var j = 0u; j < 3u; j++) {
        // The geometry-only path needs the position for its stitch check.
        // Keep the identity weights and donor keys implicit in that case.
        if !weights {
            (*output)[row].corners[j].position = v[j];
            continue;
        }
        var w = vec3f();
        w[j] = 1.0;
        var key = vec2u(INVALID);
        key[side] = f.vertices[j];
        (*output)[row].corners[j] = Corner(v[j],key.x,w,key.y);
    }
    (*output)[row].pieces[0] = vec4u(0u,1u,2u,0u);
    (*output)[row].vertices = 3u;
    (*output)[row].count = 1u;
    (*output)[row].status = SPLIT_OK;
    (*output)[row].reserved = 0u;
}

// Internal to corefinement. All candidates for this face must have
// their blocks marked by corefine() before using the indexed scan.
// Use split_face() for an independent call without that index.
@if(bench_ranked_cost && (!bench_split_subset || !path_split || !ranked_ears || bench_split_cost || fused_boolean || bench_team_ears))
const_assert false;

public fn split_blocks(side: u32, face: u32, t: SourceTriangle, f: FaceFeatures,
                r: PairReport, ids: Candidates, cuts: Cuts, blocks: u32) -> FaceSplit {
    return split_cells(side,face,t,f,r,ids,cuts,blocks,0u);
}

// Zero builds both sides. An explicit operation keeps the selected
// cells only. Neither choice changes the candidate visit count.
public fn split_cells(side: u32, face: u32, t: SourceTriangle, f: FaceFeatures,
                r: PairReport, ids: Candidates, cuts: Cuts, blocks: u32, operation: u32) -> FaceSplit {
    // This diagnostic always returns RESOURCE from corefine.
    // The top bit of visits belongs to the row-complement selector.
    @if(bench_ranked_cost) let stop=(r.visits>>27u)&15u;
    let grid = grid_face(t,r.units);
    if !grid.ok || any(f.vertices >= vec3u(EDGE_ID)) { return failed(BAD_CONSTRAINT); }
    var p: Patch;
    p.n = 3u;
    @if(one_shot) {
        p.operation = operation;
        p.complete = operation == 0u;
    }
    for (var k = 0u; k < 3u; k++) {
        p.key[k] = vec2u(INVALID);
        p.key[k][side] = f.vertices[k];
        p.exact[k] = grid_corner(grid.p[k]);
        p.masks[k] = 1u << k;
    }
    var shared_cell = false;
    let gathered = collect(&p,side,face,r,ids,cuts,&shared_cell,blocks);
    if gathered != SPLIT_OK { return failed(gathered); }
    var out: FaceSplit;
    @if(bench_ranked_cost) if stop==1u {
        out.status=SPLIT_OK;
        out.vertices=p.n;
        return out;
    }
    @if(bench_split_cost)
    if r.visits == 1u {
        out.status = SPLIT_OK;
        out.vertices = p.n;
        return out;
    }
    let status = materialize(&out,&p,r.units,t,cuts,r.base,side,false,true);
    @if(bench_split_trace)
    if status == PRECISION { return precision_failure(1u+out.reserved); }
    if status != SPLIT_OK { return failed(status); }
    out.vertices = p.n;
    out.status = SPLIT_OK;
    @if(bench_split_cost) if r.visits == 2u { return out; }
    @if(bench_ranked_cost) if stop==2u {return out;}
    if p.n == 3u {
        // Preserve source order and avoid wide predicates away from cuts.
        var flags = 0u;
        for (var i = 0u; i < 3u; i++) {
            flags |= ((p.required[i] >> ((i+1u)%3u)) & 1u) << i;
        }
        out.pieces[0] = vec4u(0u,1u,2u,flags);
        out.count = 1u;
        // Experiment only. The stamp records identity in this immutable
        // allocation and row. The verifier must also bind the certificate.
        @if(bench_contact_reuse)
        {
            let source = array(t.a,t.b,t.c);
            var same = flags == 0u;
            for (var k = 0u; k < 3u; k++) {
                let c = out.corners[k];
                same = same && corner_key(c)[side] == f.vertices[k]
                    && corner_key(c)[1u-side] == INVALID
                    && all(bitcast<vec3u>(c.position) == bitcast<vec3u>(source[k]));
            }
            out.reserved = select(0u,select(r.job.epoch_a,r.job.epoch_b,side != 0u),same);
        }
        return out;
    }
    let area = abs(t.area);
    var axis = select(0u,1u,area.y > area.x);
    if area.z > area[axis] { axis = 2u; }
    let sign = orientation(grid,axis);
    if sign == 0i { return precision_failure(3u); }
    // Try a different set of unconstrained diagonals only when the
    // initial patch fails. Coplanar cells must agree across operands.
    var g: Graph;
    @if(bench_split_cost) { g.stop = r.visits; }
    var cells: TurnGrid;
    @if(!bench_exact_turns)
    { turn_grid(&out,axis,&cells); }
    @if(bench_ranked_cost) {
        g.stop=stop;
        if stop==3u {out.reserved=u32(cells.enabled);return out;}
    }
    @if(path_split) var direct: Pieces;
    @if(ranked_ears)
    if !shared_cell {
        @if(bench_shared_trace) { out.reserved=3u; }
        @if(bench_team_ears) {p.team=reserve(p.n);}
        let walked=paths(&p,&g,&cells,axis,sign,&direct);
        @if(bench_team_ears) if p.team {
            // Even a declined walk is pending. Replay from immutable
            // input if any guard failed before all rings were saved.
            out.status=PENDING;
            out.count=select(0u,direct.count,walked);
            out.reserved=axis|(u32(sign<0i)<<2u);
            for(var j=0u;j<out.count;j++){out.pieces[j]=direct.triangles[j];}
            return out;
        }
        if walked {
            @if(bench_ranked_cost) if stop>=4u && stop<=7u {
                out.reserved=direct.count;
                if stop==7u {out.pieces=direct.triangles;}
                return out;
            }
            @if(bench_shared_trace) { out.reserved=2u; }
            if checked_cells(&out,&direct,axis,sign,false) {
                @if(one_shot) {out.reserved=p.labels;}
                @if(bench_shared_trace) { out.reserved=1u; }
                // The stress control also runs the original order and
                // repair on every eligible row, including this success.
                @if(!bench_table_force && !bench_table_single) {return out;}
                @if(bench_table_single) if p.n!=31u {return out;}
            }
            p.original_order=true;
        } else {
            @if(bench_shared_trace) if p.original_order {out.reserved=5u;}
        }
        @if(bench_ranked_cost) if stop!=0u {return out;}
        // The preview and the cut records are immutable. Clear every
        // partially constructed diagonal and triangle before retry.
        g=Graph();
        direct=Pieces();
        @if(one_shot) {p.labels=0u;}
    }
    @if(bench_ranked_cost) if stop!=0u {return out;}
    @if(ranked_ears) let ready = p.original_order && paths(&p,&g,&cells,axis,sign,&direct);
    @if(path_split && !ranked_ears) let ready = !shared_cell && paths(&p,&g,&cells,axis,sign,&direct);
    // An audit disagreement must escape any fallback, including
    // the benchmark that keeps only the selected cells.
    @if(bench_four_audit || bench_edge_audit) if p.rank_mismatch {return failed(7u);}
    @if(bench_gap_check) if cells.stats.z != 0u { return failed(BAD_CONSTRAINT); }
    @if(!path_split) let expected = arrange_grid(&p,axis,&g,&cells);
    @if(bench_fine_audit && bench_paths_only) if cells.mismatch { return failed(7u); }
    @if(bench_paths_only) if !ready { return failed(BAD_CONSTRAINT); }
    @if(one_shot) if !p.complete && !ready {return failed(BAD_CONSTRAINT);}
    @if(path_split && !bench_paths_only) var expected = 0u;
    @if(path_split && !bench_paths_only) if !ready { expected = arrange_grid(&p,axis,&g,&cells); }
    @if(bench_split_cost)
    if r.visits >= 3u && r.visits <= 5u {
        for (var k = 0u; k < p.n; k++) { out.reserved ^= g.edges[k] ^ g.left[VERTICES*k]; }
        return out;
    }
    @if(!bench_retile && !bench_ear_retry) let attempts=2u;
    @if(bench_ear_retry) let attempts=4u;
    @if(bench_retile) let attempts=3u;
    for (var attempt = 0u; attempt < attempts; attempt++) {
        @if(bench_ear_retry) let initial = attempt%2u == 0u;
        @if(!bench_ear_retry) let initial = attempt == 0u;
        // Audit the walk even if it bailed, and the repair on retry.
        // Code 7 is distinct from every ordinary construction refusal.
        @if(bench_fine_audit) if cells.mismatch { return failed(7u); }
        @if(path_split) var pieces = direct;
        @if(path_split && !bench_paths_only) if expected != 0u || !ready { pieces = emit(&g,p.n,expected); }
        @if(!path_split) let pieces = emit(&g,p.n,expected);
        @if(bench_thin_trace)
        var thin = 0u;
        if pieces.count == 0u { return failed(BAD_CONSTRAINT); }
        @if(bench_split_cost) if r.visits == 6u { out.count = pieces.count; return out; }
        var fault = 0u;
        @if((one_shot && !bench_recovery_control) || bench_one_frame) var weak_frame=false;
        @if(bench_split_trace)
        var fixed = 0u;
        @if(bench_split_trace)
        var free = 0u;
        for (var i = 0u; i < pieces.count; i++) {
            let v = pieces.triangles[i];
            let a = out.corners[v.x].position;
            let b = out.corners[v.y].position;
            let c = out.corners[v.z].position;
            let child = source_triangle(a,b,c);
            var reason = 0u;
            if child.kind != HIT {
                reason = 4u;
                // Preserve the usual repair schedule before relaxing shape.
                @if(deferred_quality && !bench_lex_split)
                let last = !initial || shared_cell || p.n < 5u;
                @if(deferred_quality && bench_lex_split)
                let last = true;
                @if(deferred_quality)
                if last {
                    let raw = predicate_triangle(a,b,c);
                    if raw.kind == HIT && child_turn(raw,axis) == sign {
                        reason = 0u;
                        @if((one_shot && !bench_recovery_control) || bench_one_frame) {weak_frame=true;}
                        @if(bench_thin_trace) { thin++; }
                    }
                }
                @if(bench_split_trace)
                {
                    // Test the stored coordinates without projecting onto this row.
                    let raw = SourceTriangle(a,0.0,b,HIT,c,vec3f());
                    let turn = orientation(grid_face(raw,face_units(raw)),axis);
                    if turn != sign { reason = select(6u,5u,turn == 0i); }
                }
            } else if child_turn(child,axis) != sign {
                reason = 7u;
            }
            if reason != 0u {
                if fault == 0u { fault = reason; }
                @if(bench_split_trace)
                {
                    var mandatory = v.w;
                    for (var e = 0u; e < 3u; e++) {
                        if (p.masks[v[e]] | p.masks[v[(e+1u)%3u]]) != 7u {
                            mandatory |= 1u << e;
                        }
                    }
                    if mandatory == 7u { fixed++; } else { free++; }
                }
                @if(!bench_split_trace)
                { break; }
            }
            out.pieces[i] = v;
        }
        @if(bench_table_force) if initial && !shared_cell && p.n>=5u {fault=7u;}
        @if(bench_table_single) if initial && !shared_cell && p.n==31u {fault=7u;}
        @if(bench_ear_exhaust) if p.n == 31u { fault = 7u; }
        // Send the first accepted selection through repair and retry.
        @if(bench_edge_retry_fault && bench_ear_retry) if attempt<2u {fault=7u;}
        if fault == 0u {
            // Test the frame guard after the usual attempts. Never
            // choose different diagonals just to pass this experiment.
            @if(bench_one_frame && !one_shot) if weak_frame {return failed(4u);}
            @if(one_shot && (!bench_recovery_control || bench_one_frame)) if !p.complete && weak_frame {return failed(4u);}
            out.count = pieces.count;
            @if(one_shot || bench_first_only) { out.reserved = p.labels; }
            // Record the successful attempt beside the three votes
            // without disturbing any live corner or triangle.
            @if(bench_ear_witness) { out.reserved |= attempt << 6u; }
            @if(bench_index_audit || bench_force_index)
            { out.reserved = g.repairs; }
            @if(bench_gap_audit) {
                if cells.stats.z != 0u || cells.stats.x > 65535u { return failed(BAD_CONSTRAINT); }
                out.reserved = cells.stats.x | (cells.stats.y << 16u);
            }
            @if(bench_path_counts) {
                let counts = cells.path_counts;
                if any(counts > vec3u(16383u,511u,511u)) { return failed(BAD_CONSTRAINT); }
                out.reserved = counts.x | (counts.y << 14u) | (counts.z << 23u);
            }
            @if(bench_paths_trace)
            { out.reserved = u32(ready)*(1u+attempt); }
            @if(bench_turn_audit)
            { out.reserved = g.counts.x | (g.counts.y << 16u); }
            @if(bench_thin_trace)
            { out.reserved = thin; }
            @if(bench_retile && bench_split_trace) if attempt==2u {out.reserved=1u;}
            return out;
        }
        @if(!bench_lex_split)
        if initial && !shared_cell && p.n >= 5u {
            var xyz: array<vec3f,VERTICES>;
            for (var i = 0u; i < p.n; i++) { xyz[i] = out.corners[i].position; }
            @if(path_split && !bench_full_repair) if ready {
                @if(boundary_order)
                if !p.original_order && !order_points(&p,&g,&cells) {return failed(BAD_CONSTRAINT);}
                // The forced dense failure must enter repair with a
                // complete inverse permutation, even on the first pass.
                @if(bench_ear_exhaust && boundary_order)
                if p.n==31u {
                    for (var v=0u; v<p.n; v++) {
                        if g.rank[v]>=p.n || g.order[g.rank[v]]!=v {return failed(BAD_CONSTRAINT);}
                    }
                }
                repair_paths(&p,&g,&cells,&xyz,axis,sign,&direct);
                continue;
            }
            @if(path_split && bench_full_repair) if ready {
                expected = arrange_grid(&p,axis,&g,&cells);
                if expected == 0u { return failed(BAD_CONSTRAINT); }
            }
            @if(!bench_paths_only) {
                repair(&g,p.n,&xyz);
                continue;
            }
        }
        @if(bench_ear_retry)
        if attempt == 1u {
            // Both the first triangulation and its repair failed on
            // stored positions. Retry only this face. Keep immutable
            // corners, turns and input constraints. Rebuild all votes,
            // ranks, repair state and child triangles from scratch.
            p.labels = 0u;
            p.original_order = true;
            g = Graph();
            direct = Pieces();
            let rebuilt=paths(&p,&g,&cells,axis,sign,&direct);
            @if(bench_edge_audit || bench_four_audit) if p.rank_mismatch {return failed(7u);}
            if !rebuilt { return failed(BAD_CONSTRAINT); }
            continue;
        }
        var rejected = precision_failure(fault);
        @if(bench_ear_exhaust) { rejected.reserved = attempt+1u; }
        @if(bench_retile) {
            // A shared cell is excluded. Failure after successful
            // retiling is a distinct diagnostic invariant violation.
            var attempt_code=select(5u,6u,attempt==2u);
            if !shared_cell && attempt<2u {
                var xyz:array<vec3f,VERTICES>;
                for (var j=0u;j<p.n;j++) {xyz[j]=out.corners[j].position;}
                attempt_code=retile(&g,&p,&xyz,axis,sign,expected);
                if attempt_code==1u {
                    // Faces with four corners skipped the greedy retry.
                    attempt=1u;
                    continue;
                }
            }
            @if(bench_split_trace) {rejected.vertices=attempt_code;}
        }
        @if(bench_split_trace)
        { rejected.reserved |= (fixed << 8u) | (free << 16u); }
        return rejected;
    }
    return failed(PRECISION);
}
