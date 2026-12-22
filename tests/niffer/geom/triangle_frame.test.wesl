import pecania::geom::triangle_frame::preserves_orientation;

@expects(1u)
fn test_rejects_flat_reversed_and_perpendicular() -> u32 {
    let origin = vec3f();
    let b = vec3f(0, 1, 0);
    let c = vec3f(-1, 1, 0);
    if preserves_orientation(origin, vec3f(1, 1, 0), b, c) { return 0u; }
    if preserves_orientation(origin, vec3f(1, 1, 1), b, c) { return 0u; }
    if preserves_orientation(origin, vec3f(1.0, 1.001, 1.0), b, c) { return 0u; }
    if !preserves_orientation(origin, vec3f(1.0, 0.999, 1.0), b, c) { return 0u; }
    return u32(!preserves_orientation(b, origin, b, c));
}

@expects(1u)
fn test_rejects_thin_placement_even_with_unchanged_normal_direction() -> u32 {
    let b = vec3f();
    let c = vec3f(1, 0, 0);
    let a = vec3f(0.5, 1, 0);
    if preserves_orientation(a, vec3f(0.5, 1.0/8192.0, 0), b, c) { return 0u; }
    if preserves_orientation(a, vec3f(0.5, 1.0/4096.0, 0), b, c) { return 0u; }
    return u32(preserves_orientation(a, vec3f(0.5, 1.0/2048.0, 0), b, c));
}

@expects(1u)
fn test_rejects_points_that_are_not_finite() -> u32 {
    let b = vec3f(1, 0, 0);
    let c = vec3f(0, 1, 0);
    for (var bits = 0x7f800000u; bits <= 0x7fc00000u; bits += 0x00400000u) {
        if preserves_orientation(vec3f(bitcast<f32>(bits)), vec3f(), b, c) { return 0u; }
    }
    return 1u;
}
