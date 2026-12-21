//! Check vertex motion, face orientation and attributes before an edit.

import nibe_gpu::geom::predicates::{orient3d_grid,orient2d_grid};
import package::geom::source::{SourceTriangle,HIT};
import package::geom::contact::{grid_face,face_units,planar};
import package::geom::internal::dyadic::span_fits;

public struct Attributes { words: array<u32,16> }
public struct Options {
    snap: f32, short_limit: f32, simplify: f32, flat: f32,
    turn: f32, uv: f32, normal: f32, protect: u32,
    data: array<Attributes>,
}

/// Supported positive limits must stay normal when squared.
/// A rejected offer leaves the vertex where it was.
public fn within_travel(p:vec3f,q:vec3f,d2:f32,limit:f32) -> bool {
    if !(d2>0. && d2<=limit*limit) { return false; }
    // Leave eight f32 epsilons for rounding the differences, squares, sums
    // and limit. Resolve an axis-aligned tie only with exact subtraction (Sterbenz).
    if d2<=limit*limit*(1.-1./1048576.) { return true; }
    let different=bitcast<vec3u>(p)!=bitcast<vec3u>(q);
    if u32(different.x)+u32(different.y)+u32(different.z)!=1u { return false; }
    let axis=select(select(2u,1u,different.y),0u,different.x);
    let a=p[axis];
    let b=q[axis];
    let exact=a==0. || b==0. || ((a<0.)==(b<0.) && max(abs(a),abs(b))<=2.*min(abs(a),abs(b)));
    return exact && abs(a-b)<=limit;
}

public fn aligned(a: SourceTriangle, b: SourceTriangle, cosine: f32) -> bool {
    if a.kind!=HIT || b.kind!=HIT { return false; }
    if cosine < 1. { return dot(normalize(a.area),normalize(b.area))>=cosine; }
    // Exact zero-angle policy. A dot product can round to one.
    let units = min(face_units(a),face_units(b));
    let x = grid_face(a,units);
    let y = grid_face(b,units);
    if !x.ok || !y.ok || dot(a.area,b.area)<=0. { return false; }
    let lo = min(x.p[0],min(x.p[1],x.p[2]));
    let hi = max(x.p[0],max(x.p[1],x.p[2]));
    for (var i=0u; i<3u; i++) {
        if !span_fits(min(lo,y.p[i]),max(hi,y.p[i])) ||
            orient3d_grid(x.p[0],x.p[1],x.p[2],y.p[i])!=0i { return false; }
    }
    return true;
}

public fn sign_on(t: SourceTriangle, axis: u32) -> i32 {
    let g = grid_face(t,face_units(t));
    if !g.ok { return 0i; }
    return orient2d_grid(planar(g.p[0],axis),planar(g.p[1],axis),planar(g.p[2],axis));
}

public struct Sample {
    group: u32,
    uv: vec2f,
    normal: vec3f,
}
public fn sample_at(a: Attributes,w: vec3f,flip: bool) -> Sample {
    var s: Sample;
    s.group = a.words[0];
    for (var j=0u; j<3u; j++) {
        let k = 7u+3u*j;
        s.uv += w[j]*bitcast<vec2f>(vec2u(a.words[1u+2u*j],a.words[2u+2u*j]));
        s.normal += w[j]*bitcast<vec3f>(vec3u(a.words[k],a.words[k+1u],a.words[k+2u]));
    }
    if flip { s.normal = -s.normal; }
    return s;
}
public fn agrees(a: Sample,b: Sample,uv: f32,normal: f32) -> bool {
    let d = a.uv-b.uv;
    // Distinct UVs may have a squared distance that underflows to zero.
    let same_uv = select(dot(d,d)<=uv*uv,all(a.uv==b.uv),uv==0.);
    if a.group!=b.group || !same_uv ||
       dot(a.normal,a.normal)<1e-20 || dot(b.normal,b.normal)<1e-20 { return false; }
    if all(a.normal==b.normal) { return true; }
    return normal < 1. && dot(normalize(a.normal),normalize(b.normal))>=normal;
}
