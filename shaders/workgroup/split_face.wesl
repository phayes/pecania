// Exact arrangement and checked materialization of one source face.
import nibe_gpu::geom::predicates::orient2d_grid;
import super::layout::INVALID;
import super::projection::{SourceTriangle,project_triangle,source_triangle,HIT};
import super::prepared::FaceFeatures;
import super::contact::{grid_face,face_units,planar,GridFace};
import super::rational::{grid_corner,rounded_point};
import super::pair::{Candidates,PairReport};
import super::intersection::CUT_UNRESOLVED;
import super::cuts::{Cuts,linked,EDGE_ID};
import super::arrangement::{Patch,include_cut,triangulate,VERTICES,PIECES};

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
    corners: array<Corner,VERTICES>,
    pieces: array<vec4u,PIECES>,
    vertices: u32,
    count: u32,
    status: u32,
    reserved: u32,
}

public alias Splits = ptr<storage,array<FaceSplit>,read>;

public fn corner_key(c: Corner) -> vec2u {
    return vec2u(c.a,c.b);
}

fn failed(reason: u32) -> FaceSplit {
    var out: FaceSplit;
    out.status = reason;
    return out;
}

fn collect(p: ptr<function,Patch>, side: u32, face: u32, r: PairReport,
           ids: Candidates, cuts: Cuts) -> u32 {
    for (var k = 0u; k < r.count; k++) {
        let row = r.base+k;
        if (*ids)[row][side] != face { continue; }
        let c = (*cuts)[row];
        if c.count > 6u || c.kind == CUT_UNRESOLVED { return BAD_CONSTRAINT; }
        var indices: array<u32,6>;
        for (var i = 0u; i < c.count; i++) {
            let v = c.vertices[i];
            let mask = select(v.on_a,v.on_b,side == 1u);
            let index = include_cut(p,v.key,mask,v.point);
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

fn orientation(t: GridFace, axis: u32) -> i32 {
    if !t.ok { return 0i; }
    return orient2d_grid(planar(t.p[0],axis),planar(t.p[1],axis),planar(t.p[2],axis));
}

fn materialize(out: ptr<function,FaceSplit>, p: ptr<function,Patch>, units: vec3u,
               original: SourceTriangle) -> u32 {
    for (var i = 0u; i < (*p).n; i++) {
        let key = (*p).key[i];
        if i < 3u {
            let pos = array(original.a,original.b,original.c);
            var w = vec3f();
            w[i] = 1.0;
            (*out).corners[i] = Corner(pos[i],key.x,w,key.y);
            continue;
        }
        let rounded = rounded_point((*p).exact[i],units);
        if !rounded.ok { return PRECISION; }
        for (var j = 0u; j < i; j++) {
            if all((*out).corners[j].position == rounded.xyz) { return PRECISION; }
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

public fn split_face(side: u32, face: u32, t: SourceTriangle, f: FaceFeatures,
                     r: PairReport, ids: Candidates, cuts: Cuts) -> FaceSplit {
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
    let gathered = collect(&p,side,face,r,ids,cuts);
    if gathered != SPLIT_OK { return failed(gathered); }
    var out: FaceSplit;
    let status = materialize(&out,&p,r.units,t);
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
    if sign == 0i { return failed(PRECISION); }
    let pieces = triangulate(&p,axis);
    if pieces.count == 0u { return failed(BAD_CONSTRAINT); }
    for (var i = 0u; i < pieces.count; i++) {
        let v = pieces.triangles[i];
        let a = out.corners[v.x].position;
        let b = out.corners[v.y].position;
        let c = out.corners[v.z].position;
        let child = source_triangle(a,b,c);
        if child.kind != HIT || orientation(grid_face(child,face_units(child)),axis) != sign {
            return failed(PRECISION);
        }
        out.pieces[i] = v;
    }
    out.count = pieces.count;
    return out;
}
