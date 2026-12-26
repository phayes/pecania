//! Estimate merge costs and reject moves that turn triangles too far. Both simplifiers use the
//! same limits and weights.

// Provenance: ported from meshoptimizer's src/simplifier.cpp, MIT.
// See THIRD_PARTY_NOTICES.

/// Penalty for moving away from an open edge of the mesh.
public const BORDER_WEIGHT = 10.0;
/// Penalty per side of a seam, where adjacent triangles use different vertices at the same
/// positions.
public const SEAM_WEIGHT = 0.5;
/// Slightly favor shorter moves where a flat surface gives many moves the same cost.
public const POINT_WEIGHT = 1e-7;
/// Maximum absolute value of a component after applying its weight.
public const MAX_ATTRIBUTE = 1073741824.0;
/// Keep all positions fixed if the longest side of the job's bounding box is this short or
/// shorter.
public const MIN_EXTENT = 1e-30;
// Treat heights within 2^-22 of the mesh size as rounding noise.
const THINNEST = 0.0000002384185791015625;

/// Returns true when the triangle is too narrow to reliably tell which way it faces. First scale
/// the mesh so its longest bounding box side has length one.
public fn is_thin(a: vec3f, b: vec3f, c: vec3f) -> bool {
    let longest = max(length(b - a), max(length(c - a), length(c - b)));
    return length(cross(b - a, c - a)) <= THINNEST * longest;
}

/// Returns true if moving the third corner from `old` to `moved` turns the triangle by about 76
/// degrees or more. Also rejects moves when either triangle is too thin to determine its facing
/// direction. Use the same scale as [`is_thin`].
public fn flips(a: vec3f, b: vec3f, old: vec3f, moved: vec3f) -> bool {
    let before = cross(b - a, old - a);
    let after = cross(b - a, moved - a);
    let areas = vec2f(dot(before, before), dot(after, after));
    // Test both heights using squared lengths to avoid square roots.
    let edge = dot(b - a, b - a);
    let longest = vec2f(
        max(edge, max(dot(old - a, old - a), dot(old - b, old - b))),
        max(edge, max(dot(moved - a, moved - a), dot(moved - b, moved - b))),
    );
    if any(areas <= THINNEST * THINNEST * longest) { return true; }
    // Take the square roots first so the product of two small squares cannot round to zero.
    return dot(before, after) <= 0.25 * sqrt(areas.x) * sqrt(areas.y);
}

/// Converts the error limit from position units to squared distance on the unit-sized mesh. The
/// longest side of the input bounding box gives `extent`.
public fn cost_limit(max_error: f32, extent: f32) -> f32 {
    let relative = min(min(max_error, 1e15) / max(extent, MIN_EXTENT), 1e15);
    return relative * relative;
}
