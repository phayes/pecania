//! Compute triangle areas, corner cotangents and angle deficits for curvature estimates.
import nibe_gpu::math::integer::wide::{U64, sub_u64, u64_from_u32};
import package::geom::triangle_frame::triangle_frame;

// The first three values are the cotangents at a, b and c. Check the fourth value (area) to detect
// an unusable triangle. A zero cotangent alone can mean a right angle.
public fn triangle_cotangents(a: vec3f, b: vec3f, c: vec3f) -> vec4f {
    let t = triangle_frame(a, b, c);
    if t.unit == 0.0 { return vec4f(); }
    let twice = sqrt(dot(t.area, t.area));
    let dots = vec3f(dot(t.ab, t.ac), -dot(t.ab, t.bc), dot(t.ac, t.bc));
    return vec4f(dots / twice, 0.5 * twice * t.unit * t.unit);
}

// Count angles in units of 2^-28 radians. A 64-bit sum holds even 2^31 angles of π radians.
// Subtract the sum from the target before converting to f32 so small differences survive.
private const TICKS = 268435456.0f;
// Use one rounded quarter turn for both the target and right angles so four right angles leave no
// deficit.
private const QUARTER_TURN = 421657428u;
public fn angle_ticks(cotangent: f32) -> U64 {
    // A zero or subnormal cotangent is close enough to zero to use a right angle directly.
    if (bitcast<u32>(cotangent) & 0x7fffffffu) < 0x00800000u {
        return u64_from_u32(QUARTER_TURN);
    }
    return u64_from_u32(u32(round(atan2(1.0, cotangent) * TICKS)));
}

public fn defect(angles: U64, border: bool) -> f32 {
    let target_ticks = select(4u, 2u, border) * QUARTER_TURN;
    if angles.words.y == 0u && angles.words.x <= target_ticks {
        return f32(target_ticks - angles.words.x) / TICKS;
    }
    let delta = sub_u64(angles, u64_from_u32(target_ticks)).words;
    return -(f32(delta.y) * 4294967296.0 + f32(delta.x)) / TICKS;
}
