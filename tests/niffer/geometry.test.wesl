// Checks the triangle geometry helpers on a right triangle with legs of
// length 2 in the xy plane, and on collinear corners.
import pecania::geometry::triangle::{
    triangle_centroid, triangle_area_vector, triangle_normal, triangle_area, normalize_or_zero,
};

const A = vec3f(0.0, 0.0, 0.0);
const B = vec3f(2.0, 0.0, 0.0);
const C = vec3f(0.0, 2.0, 0.0);
// On the line through A and B.
const D = vec3f(4.0, 0.0, 0.0);

// Square roots may round differently between devices.
const TOLERANCE = 0.000001;

@expects(vec3f(1.0, 3.0, 5.0))
fn test_centroid_averages_the_corners() -> vec3f {
    return triangle_centroid(vec3f(0.0, 3.0, 9.0), vec3f(3.0, 3.0, 0.0), vec3f(0.0, 3.0, 6.0));
}

// Twice the area, along +z for counter-clockwise corners and -z otherwise.
@expects(array<f32, 6>(0.0, 0.0, 4.0, 0.0, 0.0, -4.0))
fn test_area_vector_follows_winding() -> array<f32, 6> {
    let front = triangle_area_vector(A, B, C);
    let back = triangle_area_vector(A, C, B);
    return array(front.x, front.y, front.z, back.x, back.y, back.z);
}

@expects(true)
fn test_normal_has_unit_length() -> bool {
    return all(abs(triangle_normal(A, B, C) - vec3f(0.0, 0.0, 1.0)) <= vec3(TOLERANCE));
}

@expects(true)
fn test_area_is_half_the_leg_product() -> bool {
    return abs(triangle_area(A, B, C) - 2.0) <= TOLERANCE;
}

// Collinear corners give zero, not NaN.
@expects(array<f32, 4>(0.0, 0.0, 0.0, 0.0))
fn test_collinear_corners_have_no_normal_or_area() -> array<f32, 4> {
    let normal = triangle_normal(A, B, D);
    return array(normal.x, normal.y, normal.z, triangle_area(A, B, D));
}

@expects(vec3f(0.0))
fn test_normalizing_zero_gives_zero() -> vec3f {
    return normalize_or_zero(vec3f(0.0));
}

@expects(true)
fn test_normalizing_scales_to_unit_length() -> bool {
    return all(abs(normalize_or_zero(vec3f(3.0, 0.0, 4.0)) - vec3f(0.6, 0.0, 0.8)) <= vec3(TOLERANCE));
}
