//! Interpolate vertex values and compute gradients on a projected integer
//! lattice.
//! Set up once per face. No buffers, barriers or mesh traversal.
public const LATTICE_INVALID = 0u;
public const LATTICE_DEGENERATE = 1u;
public const LATTICE_READY = 2u;

public struct LatticeTriangle {
    status: u32,
    lo: vec2i,
    hi: vec2i,
    extent: vec2i,
    a: vec2i,
    dx: vec3i,
    dy: vec3i,
    area: i32,
}

/// Supply the same inclusive rectangle [0, extent] for every triangle.
/// Each component of extent must be in 1..32767 and all corners in bounds.
/// Either winding works. A valid but flat projection is DEGENERATE.
/// On READY, iterate the inclusive sample box [lo, hi] in either order.
public fn lattice_triangle(a: vec2i, b: vec2i, c: vec2i, extent: vec2i) -> LatticeTriangle {
    var t: LatticeTriangle;
    t.lo = min(a, min(b, c));
    t.hi = max(a, max(b, c));
    if any(extent < vec2i(1)) || any(extent > vec2i(32767))
        || any(t.lo < vec2i()) || any(t.hi > extent) {
        return t;
    }
    let ab = b - a;
    let ac = c - a;
    let area = ab.x * ac.y - ab.y * ac.x;
    if area == 0 {
        t.status = LATTICE_DEGENERATE;
        return t;
    }
    t.status = LATTICE_READY;
    t.extent = extent;
    t.a = a;
    t.area = abs(area);
    // Inward edge normals in opposite-corner order. Each determinant
    // fits in i32 since its two products are at most 32767² each.
    let sign = select(-1, 1, area > 0);
    t.dx = vec3i(b.y - c.y, ac.y, -ab.y) * sign;
    t.dy = vec3i(c.x - b.x, -ac.x, ab.x) * sign;
    return t;
}

public struct LatticeSample {
    covered: bool,
    owned: bool,
    weights: vec3i,
}

/// On a closed triangle, weights are exact nonnegative barycentric
/// numerators in (a,b,c) order with denominator t.area. Misses and invalid
/// triangles return false flags and zero weights. Use covered for audits.
/// Use owned for one writer per point of a conforming triangulation of
/// the full rectangle. Holes or overlapping faces invalidate that guarantee.
public fn lattice_sample(t: LatticeTriangle, p: vec2i) -> LatticeSample {
    if t.status != LATTICE_READY || any(p < t.lo) || any(p > t.hi) {
        return LatticeSample();
    }
    let q = p - t.a;
    let bc = t.dx.yz * q.x + t.dy.yz * q.y;
    let w = vec3i(t.area - bc.x - bc.y, bc);
    if any(w < vec3i()) { return LatticeSample(); }
    if all(w > vec3i()) { return LatticeSample(true, true, w); }

    // Break ties by moving symbolically by (epsilon, epsilon²). Turn
    // inward on either high boundary, including the top-right corner.
    // The first nonzero coefficient decides each edge containing p.
    let x = select(t.dx, -t.dx, p.x == t.extent.x);
    let y = select(t.dy, -t.dy, p.y == t.extent.y);
    let side = select(x, y, t.dx == vec3i());
    let inside = select(w, side, w == vec3i());
    return LatticeSample(true, all(inside > vec3i()), w);
}

/// Interpolate a scalar at a covered sample of t. Supply values in (a,b,c)
/// order small enough that differences, weighted products and sums stay
/// finite. The division and conversion of large weights round in f32.
public fn lattice_interpolate(t: LatticeTriangle, s: LatticeSample, values: vec3f) -> f32 {
    let delta = values.yz - values.xx;
    return values.x + dot(vec2f(s.weights.yz), delta) / f32(t.area);
}

/// Normalized barycentric weights in (a,b,c) order for a sample of a
/// READY triangle. A miss gives zero. Keep the integer weights for exact
/// edge tests. Rounding can make the sum differ slightly from one.
/// Reuse this result across attributes with nibe_gpu::geom::barycentric.
public fn lattice_weights(t: LatticeTriangle, s: LatticeSample) -> vec3f {
    return vec3f(s.weights) / f32(t.area);
}

/// Constant (dx,dy) of a scalar over a READY triangle, per lattice step.
/// Pass corner values in (a,b,c) order. Divide by the respective physical
/// step lengths for derivatives per unit distance. Differences, products
/// and sums must stay finite. Thin triangles can amplify rounding error.
public fn lattice_gradient(t: LatticeTriangle, values: vec3f) -> vec2f {
    let delta = values.yz - values.xx;
    return vec2f(dot(vec2f(t.dx.yz), delta), dot(vec2f(t.dy.yz), delta)) / f32(t.area);
}
