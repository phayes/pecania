//! Find the intersection points of two independent triangles. See [cut
//! constructions](../../docs/cut_constructions.md).
import nibe_gpu::geom::predicates::orient2d_grid;
import nibe_gpu::geom::predicates::orient3d_grid;
import nibe_gpu::math::integer::wide::{sign_i128,I128};
import package::geom::contact::{GridFace,compatible,face_axis,grid_face,planar};
import package::geom::source::SourceTriangle;
import package::geom::rational::{
    RationalPoint,grid_corner,plane_value,line_value,edge_crossing,compare_points,
};

public const NO_CUT = 1u;
public const CUT_POINT = 2u;
public const CUT_SEGMENT = 3u;
public const CUT_AREA = 4u;
public const CUT_UNRESOLVED = 5u;

/// Bit i indicates a strictly positive barycentric coordinate. A single
/// bit denotes an original vertex, two an edge, three a face interior.
public struct CutVertex {
    point: RationalPoint,
    on_a: u32,
    on_b: u32,
    /// Set by the batch pass when source IDs are available.
    key: vec2u,
}

/// Lexicographic order. For a coplanar area use common edge masks to
/// find neighbors along its boundary, not the order in this array.
public struct TriangleCut {
    vertices: array<CutVertex,6>,
    count: u32,
    kind: u32,
    coplanar: u32,
}

fn unresolved() -> TriangleCut {
    var out: TriangleCut;
    out.kind = CUT_UNRESOLVED;
    return out;
}

fn insert_vertex(out: ptr<function,TriangleCut>, v: CutVertex) -> bool {
    var i = 0u;
    let n = (*out).count;
    while i < n {
        let prev = (*out).vertices[i];
        let cmp = compare_points(prev.point,v.point);
        if cmp == 0i { return prev.on_a == v.on_a && prev.on_b == v.on_b; }
        if cmp > 0i { break; }
        i++;
    }
    if n >= 6u { return false; }
    for (var j = n; j > i; j--) {
        (*out).vertices[j] = (*out).vertices[j-1u];
    }
    (*out).vertices[i] = v;
    (*out).count = n+1u;
    return true;
}

fn disjoint(s: vec3i) -> bool {
    return all(s < vec3i()) || all(s > vec3i());
}

fn mask(s: vec3i) -> u32 {
    if any(s < vec3i()) && any(s > vec3i()) { return 0u; }
    return u32(s.x != 0i) | (u32(s.y != 0i) << 1u) | (u32(s.z != 0i) << 2u);
}

fn corner_mask(t: GridFace, p: vec3i, axis: u32) -> u32 {
    var s: vec3i;
    for (var i = 0u; i < 3u; i++) {
        s[i] = orient2d_grid(planar(t.p[(i+1u)%3u],axis),
                             planar(t.p[(i+2u)%3u],axis),planar(p,axis));
    }
    return mask(s);
}

// For a line crossing the plane, these signed volumes are proportional
// to the opposite barycentric coordinates, with the same scale factor.
fn piercing_mask(t: GridFace, a: vec3i, b: vec3i) -> u32 {
    var s: vec3i;
    for (var i = 0u; i < 3u; i++) {
        s[i] = orient3d_grid(a,b,t.p[(i+1u)%3u],t.p[(i+2u)%3u]);
    }
    return mask(s);
}

fn edge_mask(i: u32) -> u32 {
    return 7u ^ (1u << ((i+2u)%3u));
}

// Emit original vertices and strict crossings of the opposing plane.
// An edge lying in the other plane is covered by vertex tests and
// the reverse pass unless the entire pair is coplanar.
fn pierce(out: ptr<function,TriangleCut>, u: GridFace, v: GridFace, reverse: bool) -> bool {
    let axis = face_axis(v.p[0],v.p[1],v.p[2]);
    for (var i = 0u; i < 3u; i++) {
        let p = u.p[i];
        let q = u.p[(i+1u)%3u];
        let a = plane_value(v.p[0],v.p[1],v.p[2],p);
        var hit: CutVertex;
        if sign_i128(a) == 0i {
            let m = corner_mask(v,p,axis);
            if m == 0u { continue; }
            hit = CutVertex(grid_corner(p),1u << i,m,vec2u(0xffffffffu));
        } else {
            let b = plane_value(v.p[0],v.p[1],v.p[2],q);
            if sign_i128(a)*sign_i128(b) != -1i { continue; }
            let m = piercing_mask(v,p,q);
            if m == 0u { continue; }
            hit = CutVertex(edge_crossing(p,q,a,b),edge_mask(i),m,vec2u(0xffffffffu));
        }
        if reverse { hit = CutVertex(hit.point,hit.on_b,hit.on_a,hit.key); }
        if !insert_vertex(out,hit) { return false; }
    }
    return true;
}

// Strict crossings only. A vertex on an edge or a collinear overlap
// contributes original vertices already included by pierce.
fn overlay(out: ptr<function,TriangleCut>, u: GridFace, v: GridFace) -> bool {
    let axis = face_axis(u.p[0],u.p[1],u.p[2]);
    for (var i = 0u; i < 3u; i++) {
        let p = u.p[i];
        let q = u.p[(i+1u)%3u];
        let a = planar(p,axis);
        let b = planar(q,axis);
        for (var j = 0u; j < 3u; j++) {
            let c = planar(v.p[j],axis);
            let d = planar(v.p[(j+1u)%3u],axis);
            if orient2d_grid(a,b,c)*orient2d_grid(a,b,d) != -1i { continue; }
            let s = line_value(c,d,a);
            let t = line_value(c,d,b);
            if sign_i128(s)*sign_i128(t) != -1i { continue; }
            let hit = CutVertex(edge_crossing(p,q,s,t),edge_mask(i),edge_mask(j),vec2u(0xffffffffu));
            if !insert_vertex(out,hit) { return false; }
        }
    }
    return true;
}

// At a transverse endpoint exactly one triangle edge pierces a
// face interior. The forward cell enters the cut from the edge's
// preceding vertex, so its side is the sign there. A and B keep
// opposite sides of the same directed segment. Return the side for
// A when the cut starts at this endpoint (1 outside, 2 inside).
@if(one_shot)
fn entering(v: CutVertex, a: vec3i, b: vec3i) -> u32 {
    let edge_a = v.on_b == 7u;
    if edge_a == (v.on_a == 7u) { return 0u; }
    let mask = select(v.on_b,v.on_a,edge_a);
    if mask >= 7u || countOneBits(mask) != 2u { return 0u; }
    let opposite = firstTrailingBit(7u ^ mask);
    let signs = select(b,a,edge_a);
    let before = signs[(opposite+1u)%3u];
    if before*signs[(opposite+2u)%3u] != -1i { return 0u; }
    return select(1u,2u,(before < 0i) == edge_a);
}

/// Choose the same units for every pair whose coordinates will be
/// compared. Units, operand slots and face IDs live with the caller.
public fn triangle_cut(a: SourceTriangle, b: SourceTriangle, units: vec3u) -> TriangleCut {
    let u = grid_face(a,units);
    let v = grid_face(b,units);
    if !compatible(u,v) { return unresolved(); }
    var out: TriangleCut;
    out.kind = NO_CUT;
    var s: vec3i;
    var t: vec3i;
    for (var i = 0u; i < 3u; i++) {
        s[i] = orient3d_grid(u.p[0],u.p[1],u.p[2],v.p[i]);
        t[i] = orient3d_grid(v.p[0],v.p[1],v.p[2],u.p[i]);
    }
    if disjoint(s) || disjoint(t) { return out; }
    out.coplanar = u32(all(s == vec3i()));
    if !pierce(&out,u,v,false) { return unresolved(); }
    if !pierce(&out,v,u,true) { return unresolved(); }
    if out.coplanar != 0u {
        if !overlay(&out,u,v) { return unresolved(); }
    }
    if out.count == 1u { out.kind = CUT_POINT; }
    if out.count == 2u { out.kind = CUT_SEGMENT; }
    @if(one_shot) if out.kind == CUT_SEGMENT && out.coplanar == 0u {
        let start = entering(out.vertices[0],t,s);
        let end = entering(out.vertices[1],t,s);
        // Save the vote outside the two live endpoints. A missing or
        // contradictory vote sends the job through the complete split.
        if start+end == 3u { out.vertices[2].on_a = start; }
    }
    if out.count > 2u {
        if out.coplanar == 0u { return unresolved(); }
        out.kind = CUT_AREA;
    }
    return out;
}
