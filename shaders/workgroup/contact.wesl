// Exact incidence tests on the stored corners. See docs/triangle_contact.md.
import nibe_gpu::geom::predicates::orient2d_grid;
// Wide Verified uses the six-point guard only for paired plane
// signs. Every vertex or edge test checks its own four points.
@if(!bench_narrow && !local_contact_signs)
import nibe_gpu::geom::predicates::orient3d_grid;
@if(bench_narrow || local_contact_signs)
import super::local_span::orient as orient3d_grid;
@if(bench_narrow_pair || local_contact_signs)
import super::local_span::{fits,choose};
@if(bench_segment_contacts)
import nibe_gpu::geom::triangle::triangle_segment_crossing_grid;
import super::dyadic::{grid_point, grid_units, span_fits};
import super::projection::{HIT, SourceTriangle};
@if(bench_narrow_stats)
import super::local_span::jump;

@if((bench_narrow19 || bench_narrow_pair || bench_narrow_stats || bench_narrow_guard) && !bench_narrow)
const_assert false;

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

fn sides(a: GridFace, b: GridFace, small:bool) -> vec3i {
    var result: vec3i;
    for (var i = 0u; i < 3u; i++) {
        @if(bench_narrow_pair || local_contact_signs)
        {result[i]=choose(a.p[0],a.p[1],a.p[2],b.p[i],small);}
        @if(!bench_narrow_pair && !local_contact_signs)
        {result[i] = orient3d_grid(a.p[0],a.p[1],a.p[2],b.p[i]);}
    }
    return result;
}

fn separated(s: vec3i) -> bool {
    return all(s < vec3i()) || all(s > vec3i());
}

// Edges entering and leaving the other plane, including a section
// consisting of a vertex or a complete edge. A change through zero can
// give two choices for one end. Either describes the same endpoint.
@if(!bench_segment_contacts)
fn cuts_at(s: vec3i) -> vec2u {
    let t = s.yzx;
    let up = (s <= vec3i()) & (t >= vec3i()) & (t > s);
    let down = (s >= vec3i()) & (t <= vec3i()) & (t < s);
    return vec2u(select(select(2u,1u,up.y),0u,up.x),
                 select(select(2u,1u,down.y),0u,down.x));
}

// A nondegenerate coplanar projection has a separating axis exactly
// when one boundary line strictly excludes the other triangle.
@if(!bench_segment_contacts)
fn excludes(a: GridFace, b: GridFace, axis: u32) -> bool {
    let v = planar(b.p[0],axis);
    let w = planar(b.p[1],axis);
    let z = planar(b.p[2],axis);
    let winding = orient2d_grid(planar(a.p[0],axis),planar(a.p[1],axis),planar(a.p[2],axis));
    for (var i = 0u; i < 3u; i++) {
        let p = planar(a.p[i],axis);
        let q = planar(a.p[(i+1u)%3u],axis);
        if orient2d_grid(p,q,v) == -winding && orient2d_grid(p,q,w) == -winding &&
           orient2d_grid(p,q,z) == -winding { return true; }
    }
    return false;
}

// An additional point exists exactly when the two cones at o share a
// ray. For rank three the signed minors span the one-dimensional null
// space of [a-o, b-o, o-c, o-d]. Include zeros for boundary contacts.
@if(!bench_segment_contacts)
fn vertex_contact(o: vec3i, a: vec3i, b: vec3i, c: vec3i, d: vec3i) -> u32 {
    @if(bench_narrow_stats) {jump(0u);}
    let sc = orient3d_grid(o,a,b,c);
    let sd = orient3d_grid(o,a,b,d);
    if sc*sd > 0i { return ADJACENT; }
    if sc != 0i || sd != 0i {
        let sa = orient3d_grid(o,c,d,a);
        let sb = orient3d_grid(o,c,d,b);
        let q = vec4i(sb,-sa,-sd,sc);
        return select(ADJACENT,CONTACT,all(q >= vec4i()) || all(q <= vec4i()));
    }
    // Coplanar sectors of angle below pi intersect iff an endpoint
    // direction of either sector belongs to the other closed sector.
    let axis = face_axis(o,a,b);
    let p = planar(o,axis);
    let u = planar(a,axis);
    let v = planar(b,axis);
    let w = planar(c,axis);
    let z = planar(d,axis);
    let ab = orient2d_grid(p,u,v);
    let cd = orient2d_grid(p,w,z);
    let ac = orient2d_grid(p,u,w);
    let ad = orient2d_grid(p,u,z);
    let bc = orient2d_grid(p,v,w);
    let bd = orient2d_grid(p,v,z);
    let overlap = (ac*ab >= 0i && bc*ab <= 0i) || (ad*ab >= 0i && bd*ab <= 0i)
               || (ac*cd <= 0i && ad*cd >= 0i) || (bc*cd <= 0i && bd*cd >= 0i);
    return select(ADJACENT,COPLANAR_CONTACT,overlap);
}

// Compare the two oriented intervals along normal(A) x normal(B).
// A's rising edge is its lower end, B's rising edge its upper end.
// Reversing both gives the other inequality. See triangle_contact.md.
@if(!bench_segment_contacts)
fn interval_contact(a: GridFace, b: GridFace) -> u32 {
    @if(bench_narrow_pair || local_contact_signs) let small=fits(min(lower(a),lower(b)),max(upper(a),upper(b)));
    @if(!bench_narrow_pair && !local_contact_signs) let small=false;
    let sb = sides(a,b,small);
    if separated(sb) { return DISJOINT; }
    if all(sb == vec3i()) {
        let axis = face_axis(a.p[0],a.p[1],a.p[2]);
        return select(COPLANAR_CONTACT,DISJOINT,excludes(a,b,axis) || excludes(b,a,axis));
    }
    let sa = sides(b,a,small);
    if separated(sa) { return DISJOINT; }
    let i = cuts_at(sa);
    let j = cuts_at(sb);
    if orient3d_grid(a.p[i.x],a.p[(i.x+1u)%3u],b.p[j.x],b.p[(j.x+1u)%3u]) < 0i ||
       orient3d_grid(a.p[i.y],a.p[(i.y+1u)%3u],b.p[j.y],b.p[(j.y+1u)%3u]) > 0i {
        return DISJOINT;
    }
    return CONTACT;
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
    @if(!bench_segment_contacts) var apex_pair = vec2u();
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
                if av[i] == bv[j] {
                    if any(u.p[i] != v.p[j]) { return UNRESOLVED; }
                    @if(!bench_segment_contacts) { apex_pair = vec2u(i,j); }
                }
            }
        }
    }
    if shared_count == 3u { return COPLANAR_CONTACT; }
    if shared_count == 2u {
        let p = u.p[(ai + 1u) % 3u];
        let q = u.p[(ai + 2u) % 3u];
        let r = u.p[ai];
        let s = v.p[bi];
        @if(bench_narrow_stats) {jump(4u);}
        if orient3d_grid(p,q,r,s) != 0i { return ADJACENT; }
        let axis = face_axis(p,q,r);
        let x = planar(p,axis);
        let y = planar(q,axis);
        let first = orient2d_grid(x,y,planar(r,axis));
        let second = orient2d_grid(x,y,planar(s,axis));
        return select(ADJACENT,COPLANAR_CONTACT,first == second);
    }
    @if(!bench_segment_contacts)
    if shared_count == 1u {
        let i = apex_pair.x;
        let j = apex_pair.y;
        return vertex_contact(u.p[i],u.p[(i+1u)%3u],u.p[(i+2u)%3u],
                              v.p[(j+1u)%3u],v.p[(j+2u)%3u]);
    }
    @if(!bench_segment_contacts) return interval_contact(u,v);
    @if(bench_segment_contacts) {
        @if(bench_narrow_pair || local_contact_signs) let small=fits(min(lower(u),lower(v)),max(upper(u),upper(v)));
        @if(!bench_narrow_pair && !local_contact_signs) let small=false;
        let side = sides(u,v,small);
        if separated(side) || separated(sides(v,u,small)) { return DISJOINT; }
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
}
