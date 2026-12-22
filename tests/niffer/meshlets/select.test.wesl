// Checks which level of detail to draw for a given error limit in pixels.
import pecania::meshlets::select::{NO_ERROR, draws, seen_error, view_scale};

@group(1) @binding(0) var<storage,read_write> spheres: array<vec4f>;

// At a 90-degree vertical field of view, one unit at distance one spans half
// the image height, or 540 pixels.
@expects(540.0)
fn test_view_scale_is_the_size_in_pixels_at_distance_one() -> f32 {
    return view_scale(1080.0, 1.0);
}

fn prepare(@builtin(local_invocation_index) lane: u32) {
    if lane == 0u { spheres[0] = vec4f(3.0, 0.0, -14.0, 2.0); }
}

fn near(a: f32, b: f32) -> u32 { return u32(abs(a - b) <= 1e-4 * b); }

// The nearest point is 14 - 2 = 12 units away, so the error spans 0.24 × 540 /
// 12 = 10.8 pixels. Inside the sphere the near plane sets the distance to 0.1,
// giving 1,296 pixels.
@buffer(spheres, 4u, 0u)
@setup(prepare)
@expects(vec3u(1u))
fn test_an_error_is_seen_at_the_closest_point_of_its_sphere() -> vec3u {
    return vec3u(
        near(seen_error(spheres[0],0.24, vec3f(3.0, 0.0, 0.0), 0.1, 540.0), 10.8),
        near(seen_error(spheres[0],0.24, vec3f(3.0, 1.0, -14.0), 0.1, 540.0), 1296.0),
        near(seen_error(spheres[0],NO_ERROR, vec3f(3.0, 0.0, 0.0), 0.1, 540.0), 0.0),
    );
}

// The last group's maximum error must exceed even the distant camera's
// threshold. Inside the sphere the result should saturate at 1e30 to avoid
// overflow.
@buffer(spheres, 4u, 0u)
@setup(prepare)
@expects(vec3u(1u))
fn test_the_last_group_is_always_too_coarse() -> vec3u {
    let far = seen_error(spheres[0],3.4028234e38, vec3f(0.0, 1e9, 0.0), 0.1, 540.0);
    let close = seen_error(spheres[0],3.4028234e38, vec3f(3.0, 1.0, -14.0), 1e-6, 540.0);
    return vec3u(u32(draws(NO_ERROR, far, 1.0)), u32(draws(1.0, far, 1e24)), u32(close == 1e30));
}

// A limit of 0.5 exactly matches the group error and selects the coarse version
// (2). Smaller limits select only the fine version (1).
@expects(vec4u(2u, 1u, 2u, 1u))
fn test_one_version_is_drawn_at_every_threshold() -> vec4u {
    let thresholds = vec4f(0.5, 0.25, 0.75, 0.0);
    var drawn = vec4u();
    for (var i = 0u; i < 4u; i++) {
        let fine = draws(NO_ERROR, 0.5, thresholds[i]);
        let coarse = draws(0.5, 7.0, thresholds[i]);
        drawn[i] = u32(fine) + 2u * u32(coarse);
    }
    return drawn;
}
