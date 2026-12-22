// Checks the squared distances used to estimate the cost of moving a vertex.
import pecania::simplification::quadric::{
    Quadric, plane_quadric, point_quadric, triangle_quadric, edge_quadric, quadric_add, quadric_error,
};

const TOLERANCE = 0.00001;

fn close(value: f32, expected: f32) -> bool {
    return abs(value - expected) <= TOLERANCE * max(1.0, expected);
}

// The signed distances are 3, 2, 2.2 and 2.2. Squaring them gives 9, 4, 4.84
// and 4.84. The last three planes each use a different pair of axes.
@expects(vec4<bool>(true))
fn test_plane_error_is_the_squared_distance() -> vec4<bool> {
    return vec4<bool>(
        close(quadric_error(plane_quadric(vec3f(0, 0, 1), -2.0, 3.0), vec3f(5, 7, 5)), 9.0),
        close(quadric_error(plane_quadric(vec3f(0.6, 0, 0.8), -1.0, 5.0), vec3f(1, 2, 3)), 4.0),
        close(quadric_error(plane_quadric(vec3f(0.6, 0.8, 0), 0.0, 1.0), vec3f(1, 2, 9)), 4.84),
        close(quadric_error(plane_quadric(vec3f(0, 0.6, 0.8), 0.0, 1.0), vec3f(9, 1, 2)), 4.84),
    );
}

@expects(true)
fn test_point_error_is_the_squared_distance() -> bool {
    return close(quadric_error(point_quadric(vec3f(1, 2, 3), 0.25), vec3f(2, 4, 5)), 9.0);
}

// Weight z = 0 by 1 and z = 2 by 3. At z = 1 both squared distances are 1. At
// the origin the weighted average is (1 × 0 + 3 × 4) / 4 = 3.
@expects(vec2<bool>(true))
fn test_sum_is_a_weighted_average() -> vec2<bool> {
    let q = quadric_add(plane_quadric(vec3f(0, 0, 1), 0.0, 1.0), plane_quadric(vec3f(0, 0, 1), -2.0, 3.0));
    return vec2<bool>(close(quadric_error(q, vec3f(4, 4, 1)), 1.0), close(quadric_error(q, vec3f()), 3.0));
}

// The perpendicular legs give twice the area as 2 × 2 = 4, so the weight is 2.
// The test point lies 3 units above z = 1, giving an error of 9.
@expects(vec2<bool>(true))
fn test_triangle_gives_its_plane_and_weight() -> vec2<bool> {
    let q = triangle_quadric(vec3f(0, 0, 1), vec3f(2, 0, 1), vec3f(0, 2, 1), 1.0);
    return vec2<bool>(close(q.weight, 2.0), close(quadric_error(q, vec3f(9, 9, 4)), 9.0));
}

// The point lies 3 units from the upright plane through the edge and 1 from the
// triangle's plane. Both squared distances count twice, but only the upright
// plane contributes weight, giving (2 × 9 + 2 × 1) / 2 = 10.
@expects(vec2<bool>(true))
fn test_edge_holds_both_directions() -> vec2<bool> {
    let q = edge_quadric(vec3f(), vec3f(2, 0, 0), vec3f(0, 2, 0), 1.0);
    return vec2<bool>(close(quadric_error(q, vec3f(1, 3, 1)), 10.0), close(quadric_error(q, vec3f(7, 0, 0)), 0.0));
}

@expects(vec2f(0.0))
fn test_a_triangle_without_area_adds_nothing() -> vec2f {
    let q = triangle_quadric(vec3f(), vec3f(1, 1, 1), vec3f(2, 2, 2), 1.0);
    return vec2f(q.weight, quadric_error(q, vec3f(5, 0, 0)));
}
