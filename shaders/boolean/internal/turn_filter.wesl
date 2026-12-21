// Certified orientation of rational points using only the bits of their
// nearest-even previews. See [Boolean turn filter](../../../docs/boolean_turn_filter.md) for the bound.
// Coordinates must be exact zero or rounded to a normal binary32 value.

import package::geom::rational::determinant;

public fn exponent(p: vec2f) -> vec2u {
    return (bitcast<vec2u>(p) >> vec2u(23u)) & vec2u(255u);
}

// In units of the largest ULP on each axis, truncating towards zero
// loses at most one unit including the prior rounding. A shift of 24
// or more drops all bits.
public fn truncate_point(p: vec2f, scale: vec2u) -> vec2i {
    let bits = bitcast<vec2u>(p);
    let e = exponent(p);
    let m = (bits & vec2u(0x7fffffu)) | vec2u(0x800000u);
    let q = vec2i(m >> min(scale-e,vec2u(24u)));
    let signed_q = select(q,-q,(bits >> vec2u(31u)) != vec2u());
    return select(signed_q,vec2i(),e == vec2u());
}

// Translate and coarsen again to integers in [0,32767]. The discarded
// integer remainder plus one old unit is at most one new unit.
public fn cell_shift(span: vec2i) -> vec2u {
    return vec2u(17u)-min(vec2u(17u),countLeadingZeros(vec2u(span)));
}

public fn cell(q: vec2i, low: vec2i, shift: vec2u) -> vec2i {
    return vec2i(vec2u(q-low) >> shift);
}

// Before coarsening all differences fit in 25 magnitude bits. The
// determinant fits i64 and the error in a single signed word. Compare
// the two-word result with [-bound,bound] without narrowing it.
public fn fine_turn(a: vec2i, b: vec2i, c: vec2i) -> i32 {
    let u = b-a;
    let v = c-a;
    let error = abs(u)+abs(v)+abs(b-c);
    let bound = u32(error.x+error.y+6i);
    let det = determinant(u,v).words;
    if (det.y == 0u && det.x <= bound) ||
       (det.y == 0xffffffffu && det.x >= 0u-bound) { return 0i; }
    return select(1i,-1i,(det.y >> 31u) != 0u);
}

// The linear terms in the determinant error have the three opposite
// edge vectors as coefficients. Six products of coordinate errors bound the rest.
// Zero means the orientation is unknown. It does not prove collinearity.
public fn certified_turn(a: vec2i, b: vec2i, c: vec2i) -> i32 {
    let u = b-a;
    let v = c-a;
    let error = abs(u)+abs(v)+abs(b-c);
    let det = u.x*v.y-u.y*v.x;
    if abs(det) <= error.x+error.y+6i { return 0i; }
    return select(-1i,1i,det > 0i);
}
