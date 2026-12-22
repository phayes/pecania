// Checks how much error a change to a vertex attribute adds during
// simplification.
import pecania::simplification::quadric::quadric_sum;
import pecania::simplification::attributes::{
    attribute_error, attribute_gradient, attribute_term, gradient_quadric,
};

const TOLERANCE = 0.00001;

// The two legs have length 2, so the area is 2. The attribute follows 1 + 3x -
// 2y regardless of z. At (4, 1, 9) the expected value is 11. Using 11.5 instead
// adds an error of 2 × 0.5² = 0.5.
@expects(vec4<bool>(true))
fn test_attribute_error_is_the_squared_difference_times_the_area() -> vec4<bool> {
    let g = attribute_gradient(vec3f(0, 0, 5), vec3f(2, 0, 5), vec3f(0, 2, 5), vec3f(1, 7, -3));
    let total = quadric_sum(gradient_quadric(g, 2.0), vec3f(4, 1, 9));
    return vec4<bool>(
        all(abs(g - vec4f(3, -2, 0, 1)) < vec4f(TOLERANCE)),
        abs(total + attribute_term(2.0 * g, 2.0, vec3f(4, 1, 9), 11.0)) < 0.001,
        abs(total + attribute_term(2.0 * g, 2.0, vec3f(4, 1, 9), 11.5) - 0.5) < 0.001,
        attribute_error(-0.5, 2.0) == 0.5 && attribute_error(30.0, 2.0) == 2.0,
    );
}

// The gradient lies in the triangle's plane, so its dot product with the normal
// (1, 1, 1) must be zero.
@expects(vec2<bool>(true))
fn test_a_gradient_matches_the_corners_and_ignores_the_normal() -> vec2<bool> {
    let g = attribute_gradient(vec3f(1, 0, 0), vec3f(0, 1, 0), vec3f(0, 0, 1), vec3f(2, -1, 5));
    let values = g.xyz + g.w;
    return vec2<bool>(
        all(abs(values - vec3f(2, -1, 5)) < vec3f(TOLERANCE)), abs(dot(g.xyz, vec3f(1.0))) < TOLERANCE,
    );
}

// The attribute rises by 1 over a height of 1/8192. The slope along y must be
// 8192 for every starting corner.
@expects(vec3<bool>(true))
fn test_a_thin_triangle_keeps_its_gradient() -> vec3<bool> {
    let a = vec3f(0, 0, 0);
    let b = vec3f(1, 0, 0);
    let c = vec3f(1, 1.0 / 8192.0, 0);
    let want = vec3f(0, 8192, 0);
    return vec3<bool>(
        all(abs(attribute_gradient(a, b, c, vec3f(0, 0, 1)).xyz - want) < vec3f(0.01)),
        all(abs(attribute_gradient(b, c, a, vec3f(0, 1, 0)).xyz - want) < vec3f(0.01)),
        all(abs(attribute_gradient(c, a, b, vec3f(1, 0, 0)).xyz - want) < vec3f(0.01)),
    );
}

@expects(vec4f(0, 0, 0, 4))
fn test_a_line_has_a_constant_attribute() -> vec4f {
    return attribute_gradient(vec3f(), vec3f(1, 1, 1), vec3f(2, 2, 2), vec3f(4, 8, 9));
}
