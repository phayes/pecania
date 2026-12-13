// A common scale and area test for cotangents and endpoint placement.
// Requires finite inputs and finite edge differences. The edge vectors
// are divided by unit, the area vector by unit squared. unit == 0 means
// the scale or the shortest relative altitude failed the test.
import nibe_gpu::geom::triangle::triangle_area_vector;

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
