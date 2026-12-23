//! Scale triangle edges and compare face orientations before and after an
//! edit.
//! Requires finite inputs and finite edge differences. The edge vectors
//! are divided by unit, the area vector by unit squared. unit == 0 means
//! the scale or the shortest relative altitude failed the test.
import nibe_gpu::geom::triangle::triangle_area_vector;

/// Use before subtracting corners, including for non-finite input.
public fn point_supported(p: vec3f) -> bool {
    let bits = bitcast<vec3u>(p) & vec3u(0x7fffffffu);
    return all(bits <= vec3u(0x4e800000u)); // 2^30
}

public struct TriangleFrame {
    ab: vec3f,
    ac: vec3f,
    bc: vec3f,
    area: vec3f,
    unit: f32,
}

public fn triangle_frame(a: vec3f, b: vec3f, c: vec3f) -> TriangleFrame {
    let span = max(abs(b - a), max(abs(c - a), abs(c - b)));
    let scale = max(span.x, max(span.y, span.z));
    // Restrict the largest component to [2^-30, 2^30]. Normalize by
    // a power of two before taking any products or squared lengths.
    let bits = bitcast<u32>(scale);
    if bits < 0x30800000u || bits > 0x4e800000u { return TriangleFrame(); }
    let unit = bitcast<f32>(bits & 0x7f800000u);
    let inverse = bitcast<f32>(0x7f000000u - (bits & 0x7f800000u)); // 2^(-exponent)
    let ab = (b - a) * inverse;
    let ac = (c - a) * inverse;
    let bc = (c - b) * inverse;
    let squares = vec3f(dot(ab, ab), dot(ac, ac), dot(bc, bc));
    let longest = max(squares.x, max(squares.y, squares.z));
    // Cross the two shorter edges for a common denominator.
    var area_vec: vec3f;
    if longest == squares.x {
        area_vec = triangle_area_vector(vec3f(), ac, bc);
    } else if longest == squares.y {
        area_vec = triangle_area_vector(vec3f(), ab, bc);
    } else {
        area_vec = triangle_area_vector(vec3f(), ab, ac);
    }
    // Decide before sqrt, which may round an exact tie upwards.
    let squared = dot(area_vec, area_vec);
    let threshold = longest * (1.0 / 4096.0);
    if !(squared > threshold * threshold) { return TriangleFrame(); }
    return TriangleFrame(ab, ac, bc, area_vec, unit);
}

// The cross product loses relative precision on thin triangles. Budget
// eight f32 epsilons of the longest squared side for each scaled area
// vector. This is a conservative filter, not an exact sign predicate.
fn area_uncertainty(t: TriangleFrame) -> f32 {
    let longest = max(dot(t.ab,t.ab),max(dot(t.ac,t.ac),dot(t.bc,t.bc)));
    return longest * (1.0 / 1048576.0);
}

/// Reject an unresolved triangle or a turn too close to 90 degrees to
/// distinguish reliably. Scales may differ between the two frames.
public fn orientation_agrees(a: TriangleFrame, b: TriangleFrame) -> bool {
    if a.unit == 0.0 || b.unit == 0.0 { return false; }
    let ea = area_uncertainty(a);
    let eb = area_uncertainty(b);
    let margin = ea * length(b.area) + eb * length(a.area) + ea * eb;
    return dot(a.area,b.area) > margin;
}

/// Returns true if moving the first corner of triangle `(old, b, c)` to `proposed`
/// keeps the turn below 90 degrees with room for rounding error. Returns false for
/// uncertain, thin or flat triangles and for nonfinite coordinates or magnitudes above
/// 2^30.
public fn preserves_orientation(old: vec3f, proposed: vec3f, b: vec3f, c: vec3f) -> bool {
    if !point_supported(old) || !point_supported(proposed)
        || !point_supported(b) || !point_supported(c) { return false; }
    return orientation_agrees(triangle_frame(old, b, c), triangle_frame(proposed, b, c));
}
