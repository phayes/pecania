//! Find the closest point on a triangle or a bounded list of triangles.
//! Independent lane queries, no bindings or workgroup state. See
//! [projection](../../docs/projection.md).
import package::geom::source::{HIT, EMPTY, BAD_INPUT, LIMIT, RESOURCE, SourceTriangle, Surface};
import package::mesh::layout::{INVALID, attribute_rows_fit};
import package::geom::triangle_frame::point_supported;

/// Barycentric weights correspond to the original corner order. Only a
/// HIT has a point. The local face ID is INVALID on every other result.
public struct Projection {
    point: vec3f,
    distance_squared: f32,
    barycentric: vec3f,
    face: u32,
    status: u32,
}

fn refused(status: u32) -> Projection {
    return Projection(vec3f(), 0.0, vec3f(), INVALID, status);
}

// Recover the other two weights from position along the longest edge.
// This prevents independent area errors on a narrow face from shifting
// the result in its well-conditioned, long direction.
fn interior(edge: vec3f, other: vec3f, along: f32, opposite: f32) -> vec3f {
    let next = (along - opposite * dot(edge, other)) / dot(edge,edge);
    return vec3f(1.0 - opposite - next, next, opposite);
}

// All edge functions are in power-of-two-scaled triangle coordinates.
// Test the three vertex regions, then each edge's outer half-plane and
// its closed segment. Interior weights are signed subtriangle areas.
fn weights(t: SourceTriangle, p: vec3f) -> vec3f {
    let a = (p - t.a) / t.unit;
    let b = (p - t.b) / t.unit;
    let c = (p - t.c) / t.unit;
    let ab = (t.b - t.a) / t.unit;
    let bc = (t.c - t.b) / t.unit;
    let ca = (t.a - t.c) / t.unit;

    // Distances along each directed edge, measured from either end
    // and multiplied by edge length. Clamping to a corner preserves
    // the exact input coordinates even on translated surfaces.
    let starts = vec3f(dot(ab,a), dot(bc,b), dot(ca,c));
    let ends = -vec3f(dot(ab,b), dot(bc,c), dot(ca,a));
    if starts.x <= 0.0 && ends.z <= 0.0 { return vec3f(1,0,0); }
    if starts.y <= 0.0 && ends.x <= 0.0 { return vec3f(0,1,0); }
    if starts.z <= 0.0 && ends.y <= 0.0 { return vec3f(0,0,1); }

    let w = vec3f(dot(t.area, cross(bc,b)), dot(t.area, cross(ca,c)), dot(t.area, cross(ab,a)));
    if w.z <= 0.0 && min(starts.x, ends.x) >= 0.0 {
        let denominator = starts.x + ends.x;
        if denominator == 0.0 { return vec3f(); }
        return vec3f(ends.x, starts.x, 0.0) / denominator;
    }
    if w.x <= 0.0 && min(starts.y, ends.y) >= 0.0 {
        let denominator = starts.y + ends.y;
        if denominator == 0.0 { return vec3f(); }
        return vec3f(0.0, ends.y, starts.y) / denominator;
    }
    if w.y <= 0.0 && min(starts.z, ends.z) >= 0.0 {
        let denominator = starts.z + ends.z;
        if denominator == 0.0 { return vec3f(); }
        return vec3f(starts.z, 0.0, ends.z) / denominator;
    }
    // Do not extrapolate if rounding left a gap between the regions.
    if any(w < vec3f()) || all(w == vec3f()) { return vec3f(); }
    let square = dot(t.area,t.area);
    let ab2 = dot(ab,ab);
    let bc2 = dot(bc,bc);
    let ca2 = dot(ca,ca);
    if ab2 >= max(bc2,ca2) { return interior(ab,-ca,starts.x,w.z/square); }
    if bc2 >= ca2 { return interior(bc,-ab,starts.y,w.x/square).zxy; }
    return interior(ca,-bc,starts.z,w.y/square).yzx;
}

// Bound the local displacement before adding the absolute coordinate.
// On Metal, reassociating anchor + (u*x + v*y) as (anchor + u*x) + v*y
// can lose both increments on a translated face.
fn anchored(origin: vec3f, u: vec3f, v: vec3f, x: f32, y: f32) -> vec3f {
    let delta = clamp(u*x + v*y, min(vec3f(),min(u,v)), max(vec3f(),max(u,v)));
    return origin + delta;
}

// The largest weight determines the anchor, so an exact unit weight
// returns the corresponding corner with no coordinate cancellation.
fn interpolate(t: SourceTriangle, w: vec3f) -> vec3f {
    if w.x >= max(w.y,w.z) { return anchored(t.a,t.b-t.a,t.c-t.a,w.y,w.z); }
    if w.y >= w.z { return anchored(t.b,t.c-t.b,t.a-t.b,w.z,w.x); }
    return anchored(t.c,t.a-t.c,t.b-t.c,w.x,w.y);
}

// A roundoff disagreement between region tests can leave a gap at
// a projected corner or along a side. Compare all three segments in
// the plane. Otherwise the common perpendicular distance can erase
// the difference between sides on a thin face.
fn closest_side(t: SourceTriangle, p: vec3f) -> vec3f {
    let corners = array(t.a, t.b, t.c);
    var best = vec3f();
    var distance = bitcast<f32>(0x7f7fffffu);
    for (var i = 0u; i < 3u; i++) {
        let j = (i+1u)%3u;
        let axis = (corners[j] - corners[i]) / t.unit;
        let delta = (p - corners[i]) / t.unit;
        let u = clamp(dot(axis,delta) / dot(axis,axis), 0.0, 1.0);
        var w = vec3f();
        w[i] = 1.0 - u;
        w[j] = u;
        let r = cross(t.area, p - interpolate(t,w));
        if dot(r,r) < distance {
            distance = dot(r,r);
            best = w;
        }
    }
    return best;
}

fn project(t: SourceTriangle, p: vec3f, face: u32) -> Projection {
    if t.kind == EMPTY { return refused(EMPTY); }
    if t.kind != HIT { return refused(BAD_INPUT); }
    var w = weights(t,p);
    if any(w < vec3f()) || any(w > vec3f(1)) || all(w == vec3f()) {
        w = closest_side(t,p);
    }
    if !all(w >= vec3f()) || !all(w <= vec3f(1)) || all(w == vec3f()) {
        return refused(BAD_INPUT);
    }
    let point = interpolate(t,w);
    let delta = point - p;
    return Projection(point, dot(delta,delta), w, face, HIT);
}

/// A single prepared triangle has local ID zero.
public fn project_triangle(t: SourceTriangle, p: vec3f) -> Projection {
    if !point_supported(p) { return refused(BAD_INPUT); }
    return project(t,p,0u);
}

/// Project an offset relative to the prepared triangle's first corner.
/// Return point in that same frame. Subtract the origin before forming
/// fractional samples. A difference of supported coordinates can reach 2^31.
public fn project_relative(t: SourceTriangle, offset: vec3f) -> Projection {
    let bits = bitcast<vec3u>(offset) & vec3u(0x7fffffffu);
    if any(bits > vec3u(0x4f000000u)) { return refused(BAD_INPUT); }
    var local = t;
    local.a = vec3f();
    local.b = t.b - t.a;
    local.c = t.c - t.a;
    return project(local,offset,0u);
}

/// Check the complete range before scanning. Face IDs are relative to
/// base. Keep the first face at an equal computed squared distance.
/// A bad row anywhere refuses the query, even after an exact hit.
public fn project_point(surface: Surface, base: u32, count: u32, limit: u32, p: vec3f) -> Projection {
    if count > limit { return refused(LIMIT); }
    if !attribute_rows_fit(base,count,arrayLength(surface)) { return refused(RESOURCE); }
    if !point_supported(p) { return refused(BAD_INPUT); }
    var best = refused(EMPTY);
    for (var i = 0u; i < count; i++) {
        let hit = project((*surface)[base + i], p, i);
        if hit.status == EMPTY { continue; }
        if hit.status != HIT { return refused(BAD_INPUT); }
        if best.status != HIT || hit.distance_squared < best.distance_squared { best = hit; }
    }
    return best;
}
