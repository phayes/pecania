// Exact incidence tests on the stored corners. See docs/triangle_contact.md.
import nibe_gpu::geom::predicates::{orient2d_grid, orient3d_grid};
import nibe_gpu::geom::triangle::triangle_segment_crossing_grid;
import super::dyadic::{grid_point, grid_units, span_fits};
import super::projection::{HIT, SourceTriangle};

public const DISJOINT = 1u;
public const ADJACENT = 2u;
public const CONTACT = 3u;
public const COPLANAR_CONTACT = 4u;
public const UNRESOLVED = 5u;

public struct GridFace {
    p: array<vec3i,3>,
    ok: bool,
}

public fn face_units(t: SourceTriangle) -> vec3u {
    return min(grid_units(t.a),min(grid_units(t.b),grid_units(t.c)));
}

// Drop a coordinate axis without flattening the triangle into a line.
// The orientation in the remaining coordinates need only be consistent.
public fn face_axis(a: vec3i, b: vec3i, c: vec3i) -> u32 {
    if orient2d_grid(a.yz,b.yz,c.yz) != 0i { return 0u; }
    if orient2d_grid(a.zx,b.zx,c.zx) != 0i { return 1u; }
    if orient2d_grid(a.xy,b.xy,c.xy) != 0i { return 2u; }
    return 3u;
}

public fn planar(p: vec3i, axis: u32) -> vec2i {
    if axis == 0u { return p.yz; }
    if axis == 1u { return p.zx; }
    return p.xy;
}

// Separate unsupported coordinates from a proved zero-area face.
public fn grid_coordinates(t: SourceTriangle, units: vec3u) -> GridFace {
    let a = grid_point(t.a,units);
    let b = grid_point(t.b,units);
    let c = grid_point(t.c,units);
    if t.kind != HIT || !a.ok || !b.ok || !c.ok { return GridFace(); }
    let p = array(a.xyz,b.xyz,c.xyz);
    if !span_fits(min(p[0],min(p[1],p[2])),max(p[0],max(p[1],p[2]))) { return GridFace(); }
    return GridFace(p,true);
}

public fn grid_face(t:SourceTriangle, units:vec3u) -> GridFace {
    let g=grid_coordinates(t,units);
    if !g.ok { return g; }
    return GridFace(g.p,face_axis(g.p[0],g.p[1],g.p[2])!=3u);
}

public fn lower(t: GridFace) -> vec3i { return min(t.p[0],min(t.p[1],t.p[2])); }
public fn upper(t: GridFace) -> vec3i { return max(t.p[0],max(t.p[1],t.p[2])); }

public fn compatible(a: GridFace,b: GridFace) -> bool {
    return a.ok && b.ok && span_fits(min(lower(a),lower(b)),max(upper(a),upper(b)));
}

fn sides(a: GridFace, b: GridFace) -> vec3i {
    var result: vec3i;
    for (var i = 0u; i < 3u; i++) {
        result[i] = orient3d_grid(a.p[0],a.p[1],a.p[2],b.p[i]);
    }
    return result;
}

fn separated(s: vec3i) -> bool {
    return all(s < vec3i()) || all(s > vec3i());
}

// Each ID triple must be distinct within that face. With shared_ids
// true both triples refer to the same validated capture and mesh.
// Otherwise ignore IDs and include all contact. No rounding fallback.
public fn triangle_contact(a: SourceTriangle, b: SourceTriangle, av: vec3u, bv: vec3u,
                           shared_ids: bool) -> u32 {
    let units = min(face_units(a),face_units(b));
    let u = grid_face(a,units);
    let v = grid_face(b,units);
    if !compatible(u,v) { return UNRESOLVED; }
    var shared_count = 0u;
    var ai = 0u;
    var bi = 0u;
    if shared_ids {
        for (var i = 0u; i < 3u; i++) {
            if !any(av == vec3u(bv[i])) { bi = i; }
            if !any(bv == vec3u(av[i])) {
                ai = i;
                continue;
            }
            shared_count++;
            for (var j = 0u; j < 3u; j++) {
                if av[i] == bv[j] && any(u.p[i] != v.p[j]) { return UNRESOLVED; }
            }
        }
    }
    if shared_count == 3u { return COPLANAR_CONTACT; }
    if shared_count == 2u {
        let p = u.p[(ai + 1u) % 3u];
        let q = u.p[(ai + 2u) % 3u];
        let r = u.p[ai];
        let s = v.p[bi];
        if orient3d_grid(p,q,r,s) != 0i { return ADJACENT; }
        let axis = face_axis(p,q,r);
        let x = planar(p,axis);
        let y = planar(q,axis);
        let first = orient2d_grid(x,y,planar(r,axis));
        let second = orient2d_grid(x,y,planar(s,axis));
        return select(ADJACENT,COPLANAR_CONTACT,first == second);
    }
    let side = sides(u,v);
    if separated(side) || separated(sides(v,u)) { return DISJOINT; }
    let contact = select(CONTACT,COPLANAR_CONTACT,all(side == vec3i()));
    // For one common vertex only an opposite edge can establish
    // *additional* intersection. Check both directions for containment.
    for (var k = 0u; k < 6u; k++) {
        let i = k % 3u;
        let j = (i+1u) % 3u;
        var edge = u;
        var face = v;
        var ids = av;
        var others = bv;
        if k >= 3u { edge = v; face = u; ids = bv; others = av; }
        if shared_count == 1u && (any(others == vec3u(ids[i])) || any(others == vec3u(ids[j]))) {
            continue;
        }
        if triangle_segment_crossing_grid(face.p[0],face.p[1],face.p[2],
                                          edge.p[i],edge.p[j]) >= 0i {
            return contact;
        }
    }
    return select(DISJOINT,ADJACENT,shared_count != 0u);
}
