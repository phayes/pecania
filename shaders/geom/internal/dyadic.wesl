// Lossless power-of-two frames for Nibe's grid predicates. See
// [triangle contact](../../../docs/triangle_contact.md). Use the same frame for all points of a test.
// Units are biased by 150, so exponent 127 denotes a step of 2^-23.
// 512 is a sentinel for an axis with no nonzero coordinate.
const FRACTION = vec3u(0x007fffffu);
const HIDDEN = vec3u(0x00800000u);

public fn grid_units(p: vec3f) -> vec3u {
    let word = bitcast<vec3u>(p) & vec3u(0x7fffffffu);
    let base = word >> vec3u(23);
    let mantissa = (word & FRACTION) | HIDDEN;
    return select(base + countTrailingZeros(mantissa),vec3u(512u),word == vec3u());
}

private struct GridPoint {
    xyz: vec3i,
    ok: bool,
}

// Reject an invalid word, a caller-supplied step that would lose
// bits, or more than 31 magnitude bits. Before any subtraction
// check the span of the complete test with span_fits.
public fn grid_point(p: vec3f, units: vec3u) -> GridPoint {
    let bits = bitcast<vec3u>(p);
    let word = bits & vec3u(0x7fffffffu);
    let base = word >> vec3u(23);
    let mantissa = (word & FRACTION) | HIDDEN;
    let trim = countTrailingZeros(mantissa);
    let zero = word == vec3u();
    let ok = all(zero | ((base > vec3u()) & (word <= vec3u(0x4e800000u))
                  & (base + trim >= units) & (base + vec3u(23u) - units < vec3u(31u))));
    if !ok { return GridPoint(); }
    let shift = select(base + trim - units,vec3u(),zero);
    let magnitude = vec3i((mantissa >> trim) << shift);
    let signed_value = select(magnitude,-magnitude,(bits >> vec3u(31u)) != vec3u());
    return GridPoint(select(signed_value,vec3i(),zero),true);
}

// Unsigned subtraction gives the actual span even across zero.
// Requires ordered endpoints with at most 31 magnitude bits.
// A signed difference is legal only after this test succeeds.
public fn span_fits(low: vec3i, high: vec3i) -> bool {
    return all((bitcast<vec3u>(high)-bitcast<vec3u>(low)) <= vec3u(0x7fffffffu));
}
