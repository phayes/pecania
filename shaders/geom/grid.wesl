//! Test orientation, containment and Delaunay legality on an integer grid. Use
//! one consistent grid for the mesh. Nibe's grid predicates require every
//! coordinate difference to fit a signed 32-bit integer in both directions.
import nibe_gpu::geom::predicates::{orient2d_grid, incircle_grid};
import nibe_gpu::math::integer::wide::{I64, sub_i64, mul_wide_i32};

// Unsigned subtraction computes the nonnegative span even across zero.
public fn grid_span_ok(a: vec2i, b: vec2i, c: vec2i, d: vec2i) -> bool {
    let lo = min(min(a, b), min(c, d));
    let hi = max(max(a, b), max(c, d));
    return all(vec2u(hi) - vec2u(lo) <= vec2u(0x7fffffffu));
}

/// Signed double area. Requires a successful grid_span_ok check.
/// For a box of side L the magnitude is at most L squared.
public fn area2_grid(a: vec2i, b: vec2i, c: vec2i) -> I64 {
    let u = b - a;
    let v = c - a;
    return sub_i64(mul_wide_i32(u.x, v.y), mul_wide_i32(u.y, v.x));
}

/// Either winding. A point on a side belongs to an edge split.
public fn strictly_inside_grid(a: vec2i, b: vec2i, c: vec2i, p: vec2i) -> bool {
    if !grid_span_ok(a, b, c, p) { return false; }
    let sign_ab = orient2d_grid(a, b, p);
    return sign_ab != 0 && orient2d_grid(b, c, p) == sign_ab && orient2d_grid(c, a, p) == sign_ab;
}

public fn strictly_between_grid(a: vec2i, b: vec2i, p: vec2i) -> bool {
    if any(p < min(a, b)) || any(p > max(a, b)) || all(p == a) || all(p == b)
        || !grid_span_ok(a, b, p, p) { return false; }
    return orient2d_grid(a, b, p) == 0;
}

public const GRID_SPAN = 0u;
public const GRID_DEGENERATE = 1u;
public const GRID_WINDING = 2u;
public const GRID_NONCONVEX = 3u;
public const GRID_LEGAL = 4u;
public const GRID_ILLEGAL = 5u;
public const GRID_COCIRCULAR = 6u;

public struct GridFlip {
    status: u32,
    wanted: bool,
}

fn before(p: vec2i, q: vec2i) -> bool {
    return p.x < q.x || (p.x == q.x && p.y < q.y);
}

/// Are a-b-c and b-a-d a strictly convex pair on which a-d-c and
/// d-b-c keep the winding? Return the decisions for invalid input,
/// a nonflippable pair and an already legal diagonal separately.
/// On a circle, prefer the diagonal containing the lexicographically
/// smallest point. This choice is invariant to vertex IDs, rotation of
/// face slots, winding and reversal of the stored edge. Applying the
/// same test to the new diagonal will never immediately undo the flip.
/// Call only on q.ok, then also require the caller's constraint policy
/// and normal flip selection (including the existing-edge test).
public fn delaunay_grid(a: vec2i, b: vec2i, c: vec2i, d: vec2i) -> GridFlip {
    if !grid_span_ok(a, b, c, d) { return GridFlip(GRID_SPAN, false); }
    let first = orient2d_grid(a, b, c);
    let second = orient2d_grid(b, a, d);
    if first == 0 || second == 0 { return GridFlip(GRID_DEGENERATE, false); }
    if first != second { return GridFlip(GRID_WINDING, false); }
    if orient2d_grid(a, d, c) != first || orient2d_grid(d, b, c) != first {
        return GridFlip(GRID_NONCONVEX, false);
    }
    let circle = incircle_grid(a, b, c, d);
    if circle == 0 {
        let prefer_new = (before(c, a) && before(c, b)) || (before(d, a) && before(d, b));
        return GridFlip(GRID_COCIRCULAR, prefer_new);
    }
    if circle == first { return GridFlip(GRID_ILLEGAL, true); }
    return GridFlip(GRID_LEGAL, false);
}

/// Replace b by a in a surviving triangle (b,x,y). A consistently
/// oriented planar input can have either winding. Reject collinearity
/// on both sides of the move. This says nothing about distant geometry.
public fn replace_corner_grid(b: vec2i, x: vec2i, y: vec2i, a: vec2i) -> u32 {
    if !grid_span_ok(b, x, y, a) { return GRID_SPAN; }
    let old = orient2d_grid(b, x, y);
    let proposed = orient2d_grid(a, x, y);
    if old == 0 || proposed == 0 { return GRID_DEGENERATE; }
    return select(GRID_WINDING, GRID_LEGAL, old == proposed);
}
