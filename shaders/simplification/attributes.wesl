//! Measure how much moving a vertex changes the values stored at the vertices of a
//! surface, such as its normals or colors. A simplifier can add this error to the
//! distance error of a [`Quadric`], so that it keeps shading as well as shape.
//!
//! For one attribute, a triangle gives a linear function of position. Its error
//! at a vertex is the squared difference between that function and the value of the
//! vertex, times the area of the triangle. Sum the [`gradient_quadric`] of every
//! triangle and attribute, and keep the sum of the weighted gradients of each
//! attribute. [`attribute_error`] then gives the total for all triangles at once.

// Provenance: ported from quadricFromAttributes and quadricError in
// meshoptimizer's src/simplifier.cpp, MIT. See THIRD_PARTY_NOTICES.
import package::simplification::quadric::{Quadric, plane_quadric};

/// Returns the linear function that has the given values at the corners of
/// triangle `abc` and does not change along its normal. Evaluate it at a point as
/// `dot(result.xyz, point) + result.w`. A triangle without area gives a constant
/// function with the value of corner `a`.
public fn attribute_gradient(a: vec3f, b: vec3f, c: vec3f, values: vec3f) -> vec4f {
    let u = b - a;
    let v = c - a;
    // meshoptimizer uses dot products here, which lose thin triangles to rounding.
    let normal = cross(u, v);
    let size = dot(normal, normal);
    let rise = cross(v, normal) * (values.y - values.x) + cross(normal, u) * (values.z - values.x);
    let slope = select(vec3f(), rise / select(size, 1.0, size == 0.0), size > 0.0);
    return vec4f(slope, values.x - dot(slope, a));
}

/// Returns the squared [`attribute_gradient`] as a quadric, times `weight`. Use
/// the area of the triangle as the weight. When adding the quadrics of several
/// attributes of one triangle, count the weight only once.
public fn gradient_quadric(gradient: vec4f, weight: f32) -> Quadric {
    return plane_quadric(gradient.xyz, gradient.w, weight);
}

/// Returns what one attribute adds to the
/// [`quadric_sum`](package::simplification::quadric::quadric_sum) of its quadrics
/// when a vertex with this `value` stands at `point`. `gradients` is the sum of the
/// gradients times their weights, and `weight` the sum of the weights.
public fn attribute_term(gradients: vec4f, weight: f32, point: vec3f, value: f32) -> f32 {
    return value * (value * weight - 2.0 * (dot(gradients.xyz, point) + gradients.w));
}

/// Returns the attribute error from the total of the quadric sum and every
/// [`attribute_term`]. It is an area, so it can be added to a squared distance. It
/// never exceeds `weight`, so a sharp change in color cannot outweigh the shape.
public fn attribute_error(total: f32, weight: f32) -> f32 {
    return min(abs(total), weight);
}
