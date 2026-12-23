//! Capture a triangle’s positions and geometry for later queries.
import package::geom::triangle_frame::{point_supported, triangle_frame};

public const HIT = 1u;
public const EMPTY = 2u;
public const BAD_INPUT = 3u;
public const LIMIT = 4u;
public const RESOURCE = 5u;

/// Prepare once per original face, in source face order. Never edit the
/// resulting rows in place. The zero row is invalid. Storage stride 64.
public struct SourceTriangle {
    a: vec3f,
    unit: f32,
    b: vec3f,
    kind: u32,
    c: vec3f,
    area: vec3f,
}

public alias Surface = ptr<storage, array<SourceTriangle>, read>;

// Build a more accurate area vector once, before querying the triangle.
// Rounding a scaled corner on a 1/1024 grid leaves a small remainder.
// Use two grid levels and keep the final fractional part. Differences
// of the integral parts are bounded by 2048 and 1024 respectively.
// Products of those integers, even the sums of the mixed determinants,
// fit the 24-bit f32 significand. No fused operations are required.
struct Parts { hi: vec3f, mid: vec3f, lo: vec3f }
const RADIX = 1024.0f;

fn parts(p: vec3f, unit: f32) -> Parts {
    let x = p * (RADIX / unit);
    let hi = round(x);
    let tail = (x - hi) * RADIX;
    let mid = round(tail);
    return Parts(hi, mid, tail - mid);
}

fn difference(a: Parts, b: Parts) -> Parts {
    return Parts(a.hi - b.hi, a.mid - b.mid, a.lo - b.lo);
}

fn projection_area(a: vec3f, b: vec3f, c: vec3f, unit: f32) -> vec3f {
    let origin = parts(a,unit);
    let u = difference(parts(b,unit), origin);
    let v = difference(parts(c,unit), origin);
    let leading = cross(u.hi,v.hi);
    let middle = cross(u.hi,v.mid) + cross(u.mid,v.hi);
    let carry = round(middle / RADIX);
    let tail = cross(u.hi,v.lo) + cross(u.lo,v.hi)
        + cross(u.mid+u.lo,v.mid+v.lo) / RADIX;
    let remainder = (middle - carry*RADIX) + tail;
    return ((leading + carry) + remainder / RADIX) / (RADIX * RADIX);
}

// Compare rounded products directly. A fused multiply-subtract might
// otherwise leave a nonzero remainder even for identical products.
fn zero_cross(u: vec3f, v: vec3f) -> bool {
    return all(u.yzx * v.zxy == u.zxy * v.yzx);
}

/// Omit collapsed and collinear faces. Refuse an unsupported nonzero
/// triangle rather than quietly choosing a more distant surface.
public fn source_triangle(a: vec3f, b: vec3f, c: vec3f) -> SourceTriangle {
    var t: SourceTriangle;
    t.kind = BAD_INPUT;
    if !point_supported(a) || !point_supported(b) || !point_supported(c) { return t; }
    let frame = triangle_frame(a, b, c);
    if frame.unit == 0.0 {
        if all(a == b) || all(a == c) || all(b == c) {
            t.kind = EMPTY;
        } else {
            let span = max(abs(b-a), max(abs(c-a),abs(c-b)));
            let scale = bitcast<u32>(max(span.x,max(span.y,span.z)));
            if scale >= 0x30800000u && scale <= 0x4e800000u && zero_cross(b-a,c-a)
                && zero_cross(c-b,a-b) && zero_cross(a-c,b-c) {
                t.kind = EMPTY;
            }
        }
        return t;
    }
    let area = projection_area(a,b,c,frame.unit);
    return SourceTriangle(a, frame.unit, b, HIT, c, area);
}
