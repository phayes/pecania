// The rule that decides which meshlets of a hierarchy to draw.
import pecania::meshlets::select::{NO_ERROR, draws, seen_error, view_scale};

@group(1) @binding(0) var<storage,read_write> spheres: array<vec4f>;

// An image 1,080 pixels high with a field of view of 90 degrees.
@expects(540.0)
fn test_view_scale_is_the_size_in_pixels_at_distance_one() -> f32 {
    return view_scale(1080.0, 1.0);
}

fn prepare(@builtin(local_invocation_index) lane: u32) {
    if lane == 0u { spheres[0] = vec4f(3.0, 0.0, -14.0, 2.0); }
}

fn near(a: f32, b: f32) -> u32 { return u32(abs(a - b) <= 1e-4 * b); }

// The center is 14 away from the first camera, so the closest point is 12 away. An
// error of 0.24 then covers 0.02 of the scale. The other camera is inside the
// sphere, where only the distance to the near plane counts.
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

// The largest error stays above any threshold from far away, and stays finite from
// inside the sphere, where dividing it by a small distance would overflow.
@buffer(spheres, 4u, 0u)
@setup(prepare)
@expects(vec3u(1u))
fn test_the_last_group_is_always_too_coarse() -> vec3u {
    let far = seen_error(spheres[0],3.4028234e38, vec3f(0.0, 1e9, 0.0), 0.1, 540.0);
    let close = seen_error(spheres[0],3.4028234e38, vec3f(3.0, 1.0, -14.0), 1e-6, 540.0);
    return vec3u(u32(draws(NO_ERROR, far, 1.0)), u32(draws(1.0, far, 1e24)), u32(close == 1e30));
}

// Exactly one of two versions is drawn at every threshold, also when it equals the
// error of the group.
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
