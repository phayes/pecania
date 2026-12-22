//! Estimate how far a proposed vertex lies from the original surface. Each triangle
//! contributes a plane. A [`Quadric`] stores the sum of weighted squared distances to
//! those planes. Add two vertices' quadrics when merging them to retain both sets of
//! constraints.
//!
//! Scale positions into a unit box before computing errors to limit rounding in `f32`.

// Provenance: ported from meshoptimizer's src/simplifier.cpp, MIT.
// See THIRD_PARTY_NOTICES.

/// A weighted sum of squared distances to planes.
public struct Quadric {
    /// Coefficients of x², y² and z².
    squares: vec3f,
    /// Half the coefficients of xy, xz and yz.
    products: vec3f,
    /// Half the coefficients of x, y and z.
    linear: vec3f,
    /// The constant term.
    constant: f32,
    /// The total weight, used to turn the sum into an average.
    weight: f32,
}

/// Number of `u32` words in a stored [`Quadric`].
public const QUADRIC_WORDS = 11u;

/// Returns the sum of two quadrics.
public fn quadric_add(a: Quadric, b: Quadric) -> Quadric {
    return Quadric(
        a.squares + b.squares,
        a.products + b.products,
        a.linear + b.linear,
        a.constant + b.constant,
        a.weight + b.weight,
    );
}

/// Returns the weighted square of `dot(normal, p) + offset`. Use a unit normal for
/// squared distance to a plane. A zero normal gives a constant contribution.
public fn plane_quadric(normal: vec3f, offset: f32, weight: f32) -> Quadric {
    let n = normal * weight;
    return Quadric(
        normal * n,
        vec3f(normal.x * n.y, normal.x * n.z, normal.y * n.z),
        normal * (offset * weight),
        offset * (offset * weight),
        weight,
    );
}

/// Returns the quadric of squared distance to one point.
public fn point_quadric(point: vec3f, weight: f32) -> Quadric {
    return Quadric(vec3f(weight), vec3f(), -point * weight, dot(point, point) * weight, weight);
}

// A zero vector stays zero, so flat triangles add no direction of their own.
fn unit_or_zero(v: vec3f, size: f32) -> vec3f {
    return select(vec3f(), v / select(size, 1.0, size == 0.0), size > 0.0);
}

/// Returns the triangle plane's quadric with weight `sqrt(2 * area) * weight`. A
/// triangle with zero area contributes a zero quadric.
public fn triangle_quadric(a: vec3f, b: vec3f, c: vec3f, weight: f32) -> Quadric {
    let area = cross(b - a, c - a);
    let size = length(area);
    let normal = unit_or_zero(area, size);
    return plane_quadric(normal, -dot(normal, a), sqrt(size) * weight);
}

/// Penalizes movement away from edge `ab` of triangle `abc`. Combines the triangle
/// plane and a perpendicular plane through the edge. Only the latter contributes to the
/// stored weight. Use a large `weight` to preserve an open border.
public fn edge_quadric(a: vec3f, b: vec3f, c: vec3f, weight: f32) -> Quadric {
    let edge = b - a;
    let side = c - a;
    let squared = dot(edge, edge);
    let across = side * squared - edge * dot(side, edge);
    let normal = unit_or_zero(across, length(across));
    let upright = plane_quadric(normal, -dot(normal, a), sqrt(squared) * weight);
    var flat = triangle_quadric(a, b, c, weight);
    flat.weight = 0.0;
    return quadric_add(upright, flat);
}

/// Returns the weighted sum of squared distances from `point` to the planes in `q`.
/// Rounding can make it slightly negative.
public fn quadric_sum(q: Quadric, point: vec3f) -> f32 {
    let mixed = vec3f(
        q.products.x * point.y,
        q.products.z * point.z,
        q.products.y * point.x,
    );
    let slope = (q.linear + mixed) * 2.0 + q.squares * point;
    return q.constant + slope.x * point.x + slope.y * point.y + slope.z * point.z;
}

/// Returns the absolute value of [`quadric_sum`] divided by the stored weight, or zero
/// if the weight is zero.
public fn quadric_error(q: Quadric, point: vec3f) -> f32 {
    let sum = quadric_sum(q, point);
    return select(abs(sum) / select(q.weight, 1.0, q.weight == 0.0), 0.0, q.weight == 0.0);
}
