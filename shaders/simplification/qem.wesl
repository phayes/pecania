//! Compute an exact integer quadric cost for merging a cluster at an endpoint.
//! Store one quadric per cluster. Add one scalar sample per original vertex
//! and one unnormalized plane per original vertex-face incidence. Merge
//! clusters by addition. Do not recompute planes after coarsening.
//!
//! Integer xyz in [0,127], integer scalar in [0,255], scalar weight in
//! [0,65535]. No more than 8192 vertices and 12288 plane contributions
//! per cluster (4096 initial faces, counting each three times). Translate
//! into a single local grid before creating contributions. A weight of
//! zero disables the scalar cost. No topology or placement checks here.
import nibe_gpu::math::integer::wide::{
    I64, U64, i64_from_i32, mul_wide_i32, mul_i64, add_i64, sign_i64,
};

public const MAX_QEM_COORD = 127u;
public const MAX_QEM_SCALAR = 255u;
public const MAX_QEM_VERTICES = 8192u;
public const MAX_QEM_PLANES = 12288u;
public const MAX_QEM_WEIGHT = 65535u;
const BAD = 0xffffffffu;

// The signed-64 proof below covers these caps together. Raising any of
// them requires a new bound for the full expansion and its partial sums.
const_assert MAX_QEM_COORD <= 127u && MAX_QEM_SCALAR <= 255u
    && MAX_QEM_WEIGHT <= 65535u && MAX_QEM_VERTICES <= 8192u
    && MAX_QEM_PLANES <= 12288u;

/// Symmetric upper triangle in row-major order (xx,xy,xz,xw,yy,...).
/// Off-diagonal entries are stored once. The final four words are the
/// plane count and three unweighted scalar moments. Storage stride 96 B.
/// A zero-initialized value is the empty sum. Only combine values
/// returned by this module, including the empty sum.
public struct GridQuadric {
    matrix: array<I64, 10>,
    planes: u32,
    vertices: u32,
    sum: u32,
    squares: u32,
}

public fn quadric_ok(q: GridQuadric) -> bool {
    return q.planes <= MAX_QEM_PLANES && q.vertices <= MAX_QEM_VERTICES;
}

fn refused() -> GridQuadric {
    var q: GridQuadric;
    q.planes = BAD;
    return q;
}

public fn vertex_quadric(sample: vec4u) -> GridQuadric {
    if any(sample.xyz > vec3u(MAX_QEM_COORD)) || sample.w > MAX_QEM_SCALAR { return refused(); }
    var q: GridQuadric;
    q.vertices = 1u;
    q.sum = sample.w;
    q.squares = sample.w * sample.w;
    return q;
}

/// n = (b-a) × (c-a). Squaring the plane residual weights squared
/// Euclidean distance by |n|², four times squared triangle area.
public fn plane_quadric(a: vec3u, b: vec3u, c: vec3u) -> GridQuadric {
    if any(max(a, max(b, c)) > vec3u(MAX_QEM_COORD)) { return refused(); }
    let u = vec3i(b) - vec3i(a);
    let v = vec3i(c) - vec3i(a);
    let n = u.yzx * v.zxy - u.zxy * v.yzx;
    if all(n == vec3i(0)) { return refused(); }
    let t = n * vec3i(a);
    let p = vec4i(n, -(t.x + t.y + t.z));
    var q: GridQuadric;
    q.planes = 1u;
    var k = 0u;
    for (var i = 0u; i < 4u; i++) {
        for (var j = i; j < 4u; j++) {
            q.matrix[k] = mul_wide_i32(p[i], p[j]);
            k++;
        }
    }
    return q;
}

public fn add_quadrics(a: GridQuadric, b: GridQuadric) -> GridQuadric {
    if !quadric_ok(a) || !quadric_ok(b) { return refused(); }
    var q: GridQuadric;
    q.planes = a.planes + b.planes;
    q.vertices = a.vertices + b.vertices;
    if !quadric_ok(q) { return refused(); }
    q.sum = a.sum + b.sum;
    q.squares = a.squares + b.squares;
    for (var k = 0u; k < 10u; k++) {
        q.matrix[k] = add_i64(a.matrix[k], b.matrix[k]);
    }
    return q;
}

/// Evaluate `[x,y,z,1] Q [x,y,z,1]^T` plus `weight * sum((s_i - s)^2)`.
/// All-ones is reserved for invalid input. Compare the full result to
/// the budget before using a 32-bit priority.
public fn quadric_cost(q: GridQuadric, sample: vec4u, weight: u32) -> U64 {
    // With r=127, each component of n has magnitude <= 2r² and |d|<=6r³.
    // Even the sum of the absolute expanded terms across all contributions
    // is bounded by 12288*(12r³)^2 + 8192*4*255²*65535 < 2^63.
    if !quadric_ok(q) || weight > MAX_QEM_WEIGHT
        || any(sample.xyz > vec3u(MAX_QEM_COORD)) || sample.w > MAX_QEM_SCALAR {
        return U64(vec2u(BAD));
    }
    let x = vec4i(vec3i(sample.xyz), 1);
    let s = sample.w;
    let residual = q.squares + q.vertices * s * s - 2u * s * q.sum;
    var total = mul_wide_i32(i32(residual), i32(weight));
    var k = 0u;
    for (var i = 0u; i < 4u; i++) {
        for (var j = i; j < 4u; j++) {
            let factor = x[i] * x[j] * select(2, 1, i == j);
            total = add_i64(total, mul_i64(q.matrix[k], i64_from_i32(factor)));
            k++;
        }
    }
    if sign_i64(total) < 0 { return U64(vec2u(BAD)); }
    return U64(total.words);
}

public fn quadric_fits(cost: U64, budget: u32) -> bool {
    return cost.words.y == 0u && cost.words.x <= budget;
}
