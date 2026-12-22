//! Estimate how much a vertex merge changes shading. For example, treat the three
//! components of a normal as three attributes. Each triangle predicts an attribute's
//! value at a point by interpolating its corner values. The error is the squared
//! difference from the proposed value, weighted by triangle area.
//!
//! Sum [`gradient_quadric`] across triangles and attributes. Also keep the sum of
//! area-weighted gradients for each attribute. These sums let [`attribute_error`]
//! measure a proposed change without revisiting the triangles.

// Provenance: ported from quadricFromAttributes and quadricError in
// meshoptimizer's src/simplifier.cpp, MIT. See THIRD_PARTY_NOTICES.
import package::simplification::quadric::{Quadric, plane_quadric};

/// Returns the coefficients for interpolating one attribute on triangle `abc`. Pass the
/// three corner values in order. Evaluate with `dot(result.xyz, point) + result.w`.
/// Moving along the normal leaves the value unchanged. A zero-area triangle gives the
/// constant value at `a`.
public fn attribute_gradient(a: vec3f, b: vec3f, c: vec3f, values: vec3f) -> vec4f {
    let u = b - a;
    let v = c - a;
    // A cross product avoids subtracting nearly equal dot products for thin triangles.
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

/// Returns the correction to
/// [`quadric_sum`](package::simplification::quadric::quadric_sum) for one proposed
/// attribute `value` at `point`. Pass the sum of weighted gradients for that attribute
/// and the sum of the triangle weights.
public fn attribute_term(gradients: vec4f, weight: f32, point: vec3f, value: f32) -> f32 {
    return value * (value * weight - 2.0 * (dot(gradients.xyz, point) + gradients.w));
}

/// Returns the magnitude of the combined error, capped at `weight`. Pass the quadric
/// sum plus one [`attribute_term`] per attribute. With area weights the result has
/// units of squared distance.
public fn attribute_error(total: f32, weight: f32) -> f32 {
    return min(abs(total), weight);
}
