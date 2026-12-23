//! Construct and compare intersection points in homogeneous grid coordinates.
//! See [cut constructions](../../docs/cut_constructions.md).
//! All components are in a common power-of-two frame. Only constructors
//! from original corners and proper edge crossings satisfy these bounds.
import nibe_gpu::math::integer::wide::{
    I64,I128,U64,U128,add_i128,add_u128,sub_i64,sub_u128,cmp_u128,cmp_i128,
    mul_wide_i32,mul_wide_i64,mul_wide_u32,mul_wide_u64,mul_wide_i128_i64,
    i64_from_i32,i128_from_i64,neg_i128,sign_i128,
};

public struct RationalPoint {
    xyz: array<I128,3>,
    d: I128,
}

public fn grid_corner(p: vec3i) -> RationalPoint {
    var r: RationalPoint;
    for (var i = 0u; i < 3u; i++) {
        r.xyz[i] = i128_from_i64(i64_from_i32(p[i]));
    }
    r.d = i128_from_i64(i64_from_i32(1i));
    return r;
}

fn magnitude(a: I128) -> I128 {
    if sign_i128(a) < 0i { return neg_i128(a); }
    return a;
}

/// Both inputs must be differences with magnitude below 2^31 per axis.
public fn determinant(u: vec2i, v: vec2i) -> I64 {
    return sub_i64(mul_wide_i32(u.x,v.y),mul_wide_i32(u.y,v.x));
}

/// Signed homogeneous distances. The span on each axis is below 2^31.
public fn plane_value(a: vec3i, b: vec3i, c: vec3i, p: vec3i) -> I128 {
    let u = b-a;
    let v = c-a;
    let w = p-a;
    let x = mul_wide_i64(determinant(u.yz,v.yz),i64_from_i32(w.x));
    let y = mul_wide_i64(determinant(u.zx,v.zx),i64_from_i32(w.y));
    let z = mul_wide_i64(determinant(u.xy,v.xy),i64_from_i32(w.z));
    return add_i128(add_i128(x,y),z);
}

public fn line_value(a: vec2i, b: vec2i, p: vec2i) -> I128 {
    return i128_from_i64(determinant(b-a,p-a));
}

/// Requires opposite nonzero signs. No common factor reduction needed.
/// Each product and sum is below 2^126 in magnitude, including negatives.
public fn edge_crossing(a: vec3i, b: vec3i, at_a: I128, at_b: I128) -> RationalPoint {
    let u = magnitude(at_b);
    let v = magnitude(at_a);
    var r: RationalPoint;
    for (var i = 0u; i < 3u; i++) {
        let x = mul_wide_i128_i64(u,i64_from_i32(a[i]));
        let y = mul_wide_i128_i64(v,i64_from_i32(b[i]));
        r.xyz[i] = add_i128(I128(x.low),I128(y.low));
    }
    r.d = add_i128(u,v);
    return r;
}

struct Product {
    low: U128,
    high: U128,
}

// Multiply using four 64-bit chunks and carry the middle 128 bits.
fn product(a: vec4u, b: vec4u) -> Product {
    let l = mul_wide_u64(U64(a.xy),U64(b.xy)).words;
    let x = mul_wide_u64(U64(a.xy),U64(b.zw));
    let y = mul_wide_u64(U64(a.zw),U64(b.xy));
    let h = mul_wide_u64(U64(a.zw),U64(b.zw));
    let s = add_u128(x,y);
    let m = add_u128(s,U128(vec4u(l.zw,0u,0u)));
    let carry = u32(cmp_u128(s,x) < 0i) + u32(cmp_u128(m,s) < 0i);
    let hi = add_u128(h,U128(vec4u(m.words.zw,carry,0u)));
    return Product(U128(vec4u(l.xy,m.words.xy)),hi);
}

private fn compare_axis(a: RationalPoint, b: RationalPoint, i: u32) -> i32 {
    let u = a.xyz[i];
    let v = b.xyz[i];
    if all(a.d.words == b.d.words) { return cmp_i128(u,v); }
    let sign = sign_i128(u);
    let other = sign_i128(v);
    if sign != other { return select(-1i,1i,sign > other); }
    if sign == 0i { return 0i; }
    let left = product(magnitude(u).words,b.d.words);
    let right = product(magnitude(v).words,a.d.words);
    let high = cmp_u128(left.high,right.high);
    if high != 0i { return high*sign; }
    return cmp_u128(left.low,right.low)*sign;
}

/// Equal iff all three rational coordinates agree, regardless of scale.
public fn compare_points(a: RationalPoint, b: RationalPoint) -> i32 {
    for (var i = 0u; i < 3u; i++) {
        let order = compare_axis(a,b,i);
        if order != 0i { return order; }
    }
    return 0i;
}

// Highest set bit in a nonzero 128-bit magnitude. Division uses
// values below 2^126. The short-turn range check accepts all 128 bits.
fn top(a: vec4u) -> u32 {
    let k = countLeadingZeros(a);
    if a.w != 0u { return 127u-k.w; }
    if a.z != 0u { return 95u-k.z; }
    if a.y != 0u { return 63u-k.y; }
    return 31u-k.x;
}

fn normalize_words(a: vec4u, shift: u32) -> U128 {
    var r = a;
    switch shift / 32u {
        case 1u: { r = vec4u(0u,a.xyz); }
        case 2u: { r = vec4u(0u,0u,a.xy); }
        case 3u: { r = vec4u(0u,0u,0u,a.x); }
        default: {}
    }
    let bits = shift % 32u;
    if bits == 0u { return U128(r); }
    return U128((r << vec4u(bits)) | (vec4u(0u,r.xyz) >> vec4u(32u-bits)));
}

// One significand step in the normalized numerator. The denominator
// has at most 95 significant bits and its leading bit is now at 125.
// Thus this right shift discards only zeros. A candidate of at most
// 2^24 times the step is below 2^127.
fn step_product(step: U128, q: u32) -> U128 {
    let a = mul_wide_u32(step.words.x,q).words;
    let b = mul_wide_u32(step.words.y,q).words;
    let c = mul_wide_u32(step.words.z,q).words;
    return add_u128(U128(vec4u(a.x,b.x,c.x,step.words.w*q)),
                    U128(vec4u(0u,a.y,b.y,c.y)));
}

fn certified_significand(n: U128, d: U128) -> u32 {
    let step = U128((d.words >> vec4u(23u)) | (vec4u(d.words.yzw,0u) << vec4u(9u)));
    // The floating quotient only proposes an integer. Accuracy and
    // rounding mode can affect the work, never the returned bits.
    let estimate = round((f32(n.words.w)/f32(d.words.w))*8388608.0);
    var q = u32(clamp(estimate,8388608.0,16777216.0));
    // Correct at most two steps in either direction before falling
    // back to integer long division.
    let trial = step_product(step,q);
    let below = cmp_u128(trial,n) <= 0i;
    var gap: U128;
    if below { gap = sub_u128(n,trial); }
    else { gap = sub_u128(trial,n); }
    let direction = select(0xffffffffu,1u,below);
    for (var count = 0u; count < 2u; count++) {
        if cmp_u128(gap,step) < 0i { break; }
        gap = sub_u128(gap,step);
        q += direction;
    }
    if cmp_u128(gap,step) >= 0i { return 0u; }
    // q lies on the same side of the exact quotient as the guess.
    // The remainder is less than one step. Resolve midpoint ties
    // against the low bit on that side, also for negative inputs.
    let cmp = cmp_u128(add_u128(gap,gap),step);
    if cmp > 0i || (cmp == 0i && (q & 1u) != 0u) { q += direction; }
    return q;
}

fn divide_significand(n: U128, divisor: U128) -> u32 {
    var rem = sub_u128(n,divisor);
    var value = 1u;
    for (var bit = 0u; bit < 23u; bit++) {
        rem = add_u128(rem,rem);
        value *= 2u;
        if cmp_u128(rem,divisor) >= 0i {
            rem = sub_u128(rem,divisor);
            value++;
        }
    }
    let cmp = cmp_u128(add_u128(rem,rem),divisor);
    if cmp > 0i || (cmp == 0i && (value & 1u) != 0u) { value++; }
    return value;
}

// Pass the exponent plus 150 as `unit` (see internal/dyadic.wesl).
// Returns the bit pattern of a normal f32 or exact zero. A result of
// 0xffffffff means the value is out of range.
fn round_bits(n: I128, d: I128, unit: u32) -> u32 {
    let sign = sign_i128(n);
    if sign == 0i { return 0u; }
    let a = magnitude(n).words;
    let k = top(a);
    let j = top(d.words);
    if k > 125u || j > 94u || unit > 180u { return 0xffffffffu; }
    var power = i32(unit) - 150i + i32(k) - i32(j);
    var rem = normalize_words(a,125u-k);
    let divisor = normalize_words(d.words,125u-j);
    if cmp_u128(rem,divisor) < 0i {
        rem = add_u128(rem,rem);
        power--;
    }
    if power < -126i { return 0xffffffffu; }
    var value = certified_significand(rem,divisor);
    if value == 0u { value = divide_significand(rem,divisor); }
    if value == 0x1000000u { value >>= 1u; power++; }
    if power > 127i { return 0xffffffffu; }
    return (u32(sign < 0i) << 31u) | (u32(power+127i) << 23u) | (value & 0x7fffffu);
}

public struct RoundedPoint {
    xyz: vec3f,
    ok: bool,
}

/// A preview only. A mesh needs additional embedding checks.
public fn rounded_point(r: RationalPoint, units: vec3u) -> RoundedPoint {
    if sign_i128(r.d) <= 0i || top(r.d.words) > 94u { return RoundedPoint(); }
    var bits: vec3u;
    for (var i = 0u; i < 3u; i++) {
        bits[i] = round_bits(r.xyz[i],r.d,units[i]);
        if bits[i] == 0xffffffffu { return RoundedPoint(); }
    }
    return RoundedPoint(bitcast<vec3f>(bits),true);
}

/// Compare cuts even when they came from different triangle pairs.
/// A rounded collision must never be treated as an exact tie.
public const ORDER_OK = 1u;
public const ORDER_RANGE = 2u;
public const ORDER_COLLISION = 3u;

public struct CutOrder {
    order: i32,
    status: u32,
}

public fn ordered_output(a: RationalPoint, b: RationalPoint, units: vec3u) -> CutOrder {
    if sign_i128(a.d) <= 0i || sign_i128(b.d) <= 0i { return CutOrder(0i,ORDER_RANGE); }
    let order = compare_points(a,b);
    let p = rounded_point(a,units);
    let q = rounded_point(b,units);
    if !p.ok || !q.ok { return CutOrder(order,ORDER_RANGE); }
    if order != 0i && all(bitcast<vec3u>(p.xyz) == bitcast<vec3u>(q.xyz)) { return CutOrder(order,ORDER_COLLISION); }
    return CutOrder(order,ORDER_OK);
}

// Signed products in two's complement. Multiplying the bit patterns of
// negative factors contributes one spurious multiple of 2^128 each.
fn signed_product(a: I128, b: I128) -> Product {
    var p = product(a.words,b.words);
    if (a.words.w >> 31u) != 0u { p.high = sub_u128(p.high,U128(b.words)); }
    if (b.words.w >> 31u) != 0u { p.high = sub_u128(p.high,U128(a.words)); }
    return p;
}

fn carry(c: bool) -> U128 {
    return U128(vec4u(u32(c),0u,0u,0u));
}

fn minor(a: RationalPoint, b: RationalPoint, i: u32, j: u32) -> Product {
    // Swap the axes for the second product, then subtract it from the first.
    // The loop lets both products share the compiled multiplication code.
    var products: array<Product,2>;
    for (var k = 0u; k < 2u; k++) {
        let first = select(i,j,k == 1u);
        let second = select(j,i,k == 1u);
        products[k] = signed_product(a.xyz[first],b.xyz[second]);
    }
    let p = products[0];
    let q = products[1];
    let borrow = carry(cmp_u128(p.low,q.low) < 0i);
    return Product(sub_u128(p.low,q.low),sub_u128(sub_u128(p.high,q.high),borrow));
}

struct I384 {
    l: U128,
    m: U128,
    h: U128,
}

// Multiply a signed minor by the positive opposite denominator.
fn term(p: Product, d: I128) -> I384 {
    let halves = array(p.low.words,p.high.words);
    var products: array<Product,2>;
    for (var k = 0u; k < 2u; k++) { products[k] = product(halves[k],d.words); }
    let x = products[0];
    let y = products[1];
    let mid = add_u128(x.high,y.low);
    var high = add_u128(y.high,carry(cmp_u128(mid,x.high) < 0i));
    if (p.high.words.w >> 31u) != 0u { high = sub_u128(high,U128(d.words)); }
    return I384(x.low,mid,high);
}

fn sum(a: I384, b: I384) -> I384 {
    let low = add_u128(a.l,b.l);
    let m = add_u128(a.m,b.m);
    let mid = add_u128(m,carry(cmp_u128(low,a.l) < 0i));
    let c = carry(cmp_u128(m,a.m) < 0i || cmp_u128(mid,m) < 0i);
    return I384(low,mid,add_u128(add_u128(a.h,b.h),c));
}

/// Sign of the projected homogeneous determinant. Use the cyclic
/// projection from contact::planar. Six terms below 2^347 each.
public fn projected_turn(a: RationalPoint, b: RationalPoint, c: RationalPoint, axis: u32) -> i32 {
    let i = (axis+1u)%3u;
    let j = (axis+2u)%3u;
    // For each pair (a,b), (b,c) and (c,a), multiply its minor by the
    // remaining point's denominator. This gives all three terms a common
    // denominator, so the sign of their sum tells us which way we turn.
    let points = array(a,b,c);
    var r: I384;
    for (var k = 0u; k < 3u; k++) {
        let next = (k+1u)%3u;
        let last = (k+2u)%3u;
        r = sum(r,term(minor(points[k],points[next],i,j),points[last].d));
    }
    if (r.h.words.w >> 31u) != 0u { return -1i; }
    return i32(any((r.l.words | r.m.words | r.h.words) != vec4u()));
}
