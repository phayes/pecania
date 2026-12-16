// Exact arrangement and checked materialization of one source face.
import nibe_gpu::geom::predicates::orient2d_grid;
import super::layout::INVALID;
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
@if(one_shot)
import super::rational::RoundedPoint;
import super::pair::{Candidates,PairReport};
import super::intersection::{CUT_UNRESOLVED,CUT_AREA,CUT_SEGMENT};
import super::cuts::{Cuts,linked,EDGE_ID};
import super::arrangement::{Patch,Graph,TurnGrid,CutIndex,include_indexed,arrange_grid,repair,emit,VERTICES,PIECES};
@if(path_split)
import super::arrangement::Pieces;
@if(path_split)
import super::cut_paths::paths;
@if(path_split)
import super::cut_paths::repair_paths;
import super::turn_filter::{exponent,truncate_point,cell_shift,cell};
@if(compact_first)
import super::arrangement::{WIDE_VERTICES,WIDE_PIECES};

public const SPLIT_OK = 1u;
public const TOO_DENSE = 2u;
public const BAD_CONSTRAINT = 3u;
public const PRECISION = 4u;
public const WEIGHTS = 5u;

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

// The marker and the scanner must partition the same candidate rows.
public fn block_stride(count: u32) -> u32 {
    return max(1u,(count+31u)/32u);
}

fn collect(p: ptr<function,Patch>, side: u32, face: u32, r: PairReport,
           ids: Candidates, cuts: Cuts, shared_cell: ptr<function,bool>, blocks: u32) -> u32 {
    // Visit occupied blocks and rows in ascending order, retaining
    // the corner insertion order and first failure of a full scan.
    var lookup: CutIndex;
    var bits = blocks;
    var end = 0u;
    @if(fine_cut_ranges) var start=0u;
    @if(fine_cut_ranges) var mask=0u;
    for (var k = 0u; k < r.count; k++) {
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
        @if(path_split)
        if (*cuts)[row].kind == CUT_SEGMENT && (*cuts)[row].count == 2u {
            let a = (*cuts)[row].vertices[0];
            let i = include_indexed(p,a.key,select(a.on_a,a.on_b,side == 1u),a.point,&lookup);
            if i == VERTICES { return TOO_DENSE; }
            if i == INVALID { return BAD_CONSTRAINT; }
            let b = (*cuts)[row].vertices[1];
            let j = include_indexed(p,b.key,select(b.on_a,b.on_b,side == 1u),b.point,&lookup);
            if j == VERTICES { return TOO_DENSE; }
            if j == INVALID || i == j { return BAD_CONSTRAINT; }
            (*p).required[i] |= 1u << j;
            (*p).required[j] |= 1u << i;
            continue;
        }
        let c = (*cuts)[row];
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
    return SourceTriangle(a,0.0,b,HIT,c,vec3f());
}

// A transverse key identifies either a source edge or a face interior.
// For an edge, project onto that segment directly. Masking an interior
// projection and rescaling can slide a crossing along a thin triangle.
// Distances from both ends avoid cancellation near the endpoints.
@if(one_shot)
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
        @if(!one_shot)
        let rounded = rounded_point((*p).exact[i],units);
        @if(one_shot) let ref_id=(*p).endpoint[i];
        @if(one_shot) var rounded:RoundedPoint;
        @if(one_shot) {
            // A retry can start before the two endpoints were paired.
            // Use the exact row installed by collect in that case.
            if !direct || ref_id==0u {
                rounded=rounded_point((*p).exact[i],units);
            } else {
                let value=(*cuts)[base+(ref_id-1u)/2u].vertices[3u+(ref_id-1u)%2u].point.xyz[0].words;
                rounded=RoundedPoint(bitcast<vec3f>(value.xyz),value.w==1u);
            }
        }
        if !rounded.ok { return PRECISION; }
        for (var j = 0u; j < i; j++) {
            if all((*out).corners[j].position == rounded.xyz) {
                return PRECISION;
            }
        }
        @if(one_shot) if direct {
            var coord=vec3f();
            if weights {
                coord=donor(original,rounded.xyz,(*p).masks[i]);
                if all(coord==vec3f()) {return WEIGHTS;}
            }
            (*out).corners[i] = Corner(rounded.xyz,key.x,coord,key.y);
            continue;
        }
        let h = project_triangle(original,rounded.xyz);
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
        (*grid).xy[i] = q;
        low = min(low,q);
        high = max(high,q);
    }
    let shift = cell_shift(high-low);
    for (var i = 0u; i < (*face).vertices; i++) {
        (*grid).xy[i] = cell((*grid).xy[i],low,shift);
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
        @if(one_shot)
        if defer && child.kind!=HIT {
            // Only the child turn test can use the predicate
            // record. Keep the same range and stored turn as complete Fast.
            child=predicate_triangle(a,b,c);
        }
        if child.kind!=HIT || child_turn(child,axis)!=sign {return false;}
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
public fn split_blocks(side: u32, face: u32, t: SourceTriangle, f: FaceFeatures,
                r: PairReport, ids: Candidates, cuts: Cuts, blocks: u32) -> FaceSplit {
    let grid = grid_face(t,r.units);
    if !grid.ok || any(f.vertices >= vec3u(EDGE_ID)) { return failed(BAD_CONSTRAINT); }
    var p: Patch;
    p.n = 3u;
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
    let status = materialize(&out,&p,r.units,t,cuts,r.base,side,false,true);
    if status != SPLIT_OK { return failed(status); }
    out.vertices = p.n;
    out.status = SPLIT_OK;
    if p.n == 3u {
        // Preserve source order and avoid wide predicates away from cuts.
        var flags = 0u;
        for (var i = 0u; i < 3u; i++) {
            flags |= ((p.required[i] >> ((i+1u)%3u)) & 1u) << i;
        }
        out.pieces[0] = vec4u(0u,1u,2u,flags);
        out.count = 1u;
        return out;
    }
    let area = abs(t.area);
    var axis = select(0u,1u,area.y > area.x);
    if area.z > area[axis] { axis = 2u; }
    let sign = orientation(grid,axis);
    if sign == 0i { return failed(PRECISION); }
    // Try a different set of unconstrained diagonals only when the
    // initial patch fails. Coplanar cells must agree across operands.
    var g: Graph;
    var cells: TurnGrid;
    turn_grid(&out,axis,&cells);
    @if(path_split) var direct: Pieces;
    @if(ranked_ears)
    if !shared_cell {
        let walked=paths(&p,&g,&cells,axis,sign,&direct);
        if walked {
            if checked_cells(&out,&direct,axis,sign,false) {
                return out;
            }
            p.original_order=true;
        }
        // The preview and the cut records are immutable. Clear every
        // partially constructed diagonal and triangle before retry.
        g=Graph();
        direct=Pieces();
    }
    @if(ranked_ears) let ready = p.original_order && paths(&p,&g,&cells,axis,sign,&direct);
    @if(path_split && !ranked_ears) let ready = !shared_cell && paths(&p,&g,&cells,axis,sign,&direct);
    @if(!path_split) let expected = arrange_grid(&p,axis,&g,&cells);
    @if(path_split) var expected = 0u;
    @if(path_split) if !ready { expected = arrange_grid(&p,axis,&g,&cells); }
    for (var attempt = 0u; attempt < 2u; attempt++) {
        let initial = attempt == 0u;
        @if(path_split) var pieces = direct;
        @if(path_split) if expected != 0u || !ready { pieces = emit(&g,p.n,expected); }
        @if(!path_split) let pieces = emit(&g,p.n,expected);
        if pieces.count == 0u { return failed(BAD_CONSTRAINT); }
        var valid = true;
        for (var i = 0u; i < pieces.count; i++) {
            let v = pieces.triangles[i];
            let a = out.corners[v.x].position;
            let b = out.corners[v.y].position;
            let c = out.corners[v.z].position;
            let child = source_triangle(a,b,c);
            if child.kind != HIT {
                valid = false;
                // Preserve the usual repair schedule before relaxing shape.
                @if(deferred_quality)
                let last = !initial || shared_cell || p.n < 5u;
                @if(deferred_quality)
                if last {
                    let raw = predicate_triangle(a,b,c);
                    if raw.kind == HIT && child_turn(raw,axis) == sign {
                        valid = true;
                    }
                }
            } else if child_turn(child,axis) != sign {
                valid = false;
            }
            if !valid { break; }
            out.pieces[i] = v;
        }
        if valid {
            out.count = pieces.count;
            return out;
        }
        if initial && !shared_cell && p.n >= 5u {
            var xyz: array<vec3f,VERTICES>;
            for (var i = 0u; i < p.n; i++) { xyz[i] = out.corners[i].position; }
            @if(path_split) if ready {
                @if(boundary_order)
                if !p.original_order && !order_points(&p,&g,&cells) {return failed(BAD_CONSTRAINT);}
                repair_paths(&p,&g,&cells,&xyz,axis,sign,&direct);
                continue;
            }
            repair(&g,p.n,&xyz);
            continue;
        }
        return failed(PRECISION);
    }
    return failed(PRECISION);
}
