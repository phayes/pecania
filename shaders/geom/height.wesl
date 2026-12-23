//! Measure the vertical error of an interpolated height at an integer sample.
//! Projected x and y use the grid predicate domain. Height may use the full
//! signed i32 range.
import package::geom::grid::{grid_span_ok, area2_grid};
import package::mesh::layout::INVALID;
import nibe_gpu::math::integer::wide::{
    I64, I128, i64_from_i32, sub_i64, neg_i64, sign_i64,
    mul_wide_i64, add_i128, neg_i128, sign_i128, cmp_i128,
    mul_wide_i128_i64, add_i192, sign_i192,
};

public const HEIGHT_OUTSIDE = 0u;
public const HEIGHT_SPAN = 1u;
public const HEIGHT_DEGENERATE = 2u;
public const HEIGHT_VERTEX = 3u;
public const HEIGHT_EDGE = 4u;
public const HEIGHT_FACE = 5u;

/// The absolute error is numerator / denominator, unreduced. Valid only
/// for VERTEX, EDGE or FACE. slot identifies a corner or the oriented
/// edge starting there. It is INVALID on a face interior or refusal.
public struct HeightError {
    numerator: I128,
    denominator: I64,
    site: u32,
    slot: u32,
}

public fn height_located(e: HeightError) -> bool {
    return e.site == HEIGHT_FACE || e.site == HEIGHT_EDGE || e.site == HEIGHT_VERTEX;
}

fn weighted_error(weight: I64, h: i32, sample: i32) -> I128 {
    // Height differences may require 33 signed bits.
    return mul_wide_i64(weight, sub_i64(i64_from_i32(h), i64_from_i32(sample)));
}

/// a,b,c are triangle corners in order. p is a sample. Same result for
/// either winding, with the slot relative to the supplied corner order.
public fn height_error_grid(a: vec3i, b: vec3i, c: vec3i, p: vec3i) -> HeightError {
    var out: HeightError;
    out.slot = INVALID;
    if !grid_span_ok(a.xy,b.xy,c.xy,p.xy) { out.site = HEIGHT_SPAN; return out; }
    let area = area2_grid(a.xy,b.xy,c.xy);
    let sign = sign_i64(area);
    if sign == 0 { out.site = HEIGHT_DEGENERATE; return out; }
    let wa = area2_grid(p.xy,b.xy,c.xy);
    let wb = area2_grid(p.xy,c.xy,a.xy);
    let wc = area2_grid(p.xy,a.xy,b.xy);
    let sides = vec3(sign_i64(wa), sign_i64(wb), sign_i64(wc));
    if any(sides == vec3(-sign)) { return out; }
    out.site = HEIGHT_FACE;
    for (var i = 0u; i < 3u; i++) {
        if sides[i] == 0 {
            out.site = HEIGHT_EDGE;
            out.slot = (i + 1u) % 3u;
        }
    }
    for (var i = 0u; i < 3u; i++) {
        if sides[(i+1u)%3u] == 0 && sides[(i+2u)%3u] == 0 {
            out.site = HEIGHT_VERTEX;
            out.slot = i;
        }
    }
    // In the closed triangle, the absolute weights sum to |area| < 2^62.
    // The absolute numerator is < 2^94 including every partial sum.
    out.denominator = area;
    if sign < 0 { out.denominator = neg_i64(area); }
    out.numerator = add_i128(add_i128(weighted_error(wa,a.z,p.z),
        weighted_error(wb,b.z,p.z)), weighted_error(wc,c.z,p.z));
    if sign_i128(out.numerator) < 0 { out.numerator = neg_i128(out.numerator); }
    return out;
}

/// Require height_located for both samples before comparing. A refused
/// sample has no error ratio and must be excluded from the reduction.
/// Return -1, 0 or 1. Each cross product can require up to 156 magnitude
/// bits. Do not truncate to 128 bits.
public fn height_error_cmp(a: HeightError, b: HeightError) -> i32 {
    let x = mul_wide_i128_i64(a.numerator,b.denominator);
    let y = mul_wide_i128_i64(neg_i128(b.numerator),a.denominator);
    return sign_i192(add_i192(x,y));
}

/// Strict comparison, in the same integer units as the elevations.
/// A sample exactly at the tolerance is accepted.
public fn height_error_over(e: HeightError, tolerance: u32) -> bool {
    let bound = mul_wide_i64(e.denominator, I64(vec2u(tolerance,0u)));
    return height_located(e) && cmp_i128(e.numerator, bound) > 0;
}
