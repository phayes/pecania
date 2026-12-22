//! Volumes around a meshlet, for skipping meshlets that cannot be seen. The
//! sphere and box enclose its triangles. The normal cone describes which way they
//! face, so a meshlet that faces away from the camera can be skipped whole.

// Provenance: ported from meshopt_computeMeshletBounds in meshoptimizer's
// src/meshletutils.cpp, MIT. See THIRD_PARTY_NOTICES.
import package::mesh::layout::EditWords;
import package::meshlets::layout::{Meshlet, unpack_triangle};

/// Where a meshlet is and which way it faces.
public struct MeshletBounds {
    /// Center of a sphere around the meshlet, then its radius.
    sphere: vec4f,
    /// Middle direction of the triangle normals, then the cutoff that
    /// [`faces_away`] uses. A cutoff of 1 means that the triangles face too many
    /// ways for the test to help. The direction is then zero.
    cone: vec4f,
    /// Lowest corner of a box around the meshlet.
    low: vec3f,
    /// Highest corner of that box.
    high: vec3f,
}

// Covers rounding in the distances to the center of the sphere.
const RADIUS_MARGIN = 1e-5;
// Covers differences below about 1e-38, which a GPU may round to zero.
const SMALLEST_RADIUS = 1e-37;
// Covers rounding in the cone test.
const CUTOFF_MARGIN = 1e-3;
// Bounds the error of each cross product in `unit_normal`.
const CROSS_ERROR = 2e-6;
// Triangles smaller than this have no reliable normal, because a GPU may round
// differences below about 1e-38 to zero. Above it, `CROSS_ERROR` covers that.
const SMALLEST_EDGE = 1e-30;

/// Returns the bounds of one meshlet with at least one triangle. Every vertex
/// number must be in range, and every position at most 2^30 in magnitude. The box
/// may treat coordinates smaller than about 1e-38 as zero. Lanes may call this
/// independently, each for a different meshlet.
public fn meshlet_bounds(
    points: ptr<storage, array<vec4f>, read>, vertices: EditWords, triangles: EditWords, meshlet: Meshlet,
) -> MeshletBounds {
    let first = (*points)[(*vertices)[meshlet.first_vertex]].xyz;
    var low = first;
    var high = first;
    var ends: Extremes;
    start_extremes(&ends, first);
    for (var i = 1u; i < meshlet.vertex_count; i++) {
        let p = (*points)[(*vertices)[meshlet.first_vertex + i]].xyz;
        low = min(low, p);
        high = max(high, p);
        widen_extremes(&ends, p);
    }

    // Grow the sphere until it holds every vertex, then measure it again.
    var sphere = first_sphere(&ends, 7u);
    for (var i = 0u; i < meshlet.vertex_count; i++) {
        sphere = grow_sphere(sphere, (*points)[(*vertices)[meshlet.first_vertex + i]].xyz);
    }
    var radius = 0.0;
    for (var i = 0u; i < meshlet.vertex_count; i++) {
        radius = max(radius, scaled_length((*points)[(*vertices)[meshlet.first_vertex + i]].xyz - sphere.xyz));
    }
    let size = max(max(abs(low.x), abs(high.x)), max(max(abs(low.y), abs(high.y)), max(abs(low.z), abs(high.z))));
    radius += RADIUS_MARGIN * radius + 5e-7 * size + SMALLEST_RADIUS;
    return MeshletBounds(vec4f(sphere.xyz, radius), normal_cone(points, vertices, triangles, meshlet), low, high);
}

/// Returns whether every triangle of the meshlet faces away from a camera at
/// `eye`. The front of a triangle is the side from which its corners run
/// counterclockwise. A camera that sees no back faces can skip the meshlet. The
/// answer is false whenever rounding makes the direction of a triangle uncertain,
/// and for a camera more than about 1e30 away.
public fn faces_away(bounds: MeshletBounds, eye: vec3f) -> bool {
    let d = bounds.sphere.xyz - eye;
    // Dividing by a much larger number may give zero.
    if largest(d) > 1e30 { return false; }
    return dot(d, bounds.cone.xyz) > bounds.cone.w * scaled_length(d) + bounds.sphere.w;
}

// The cone around the normals, as [`MeshletBounds`] stores it.
fn normal_cone(
    points: ptr<storage, array<vec4f>, read>, vertices: EditWords, triangles: EditWords, meshlet: Meshlet,
) -> vec4f {
    let useless = vec4f(0.0, 0.0, 0.0, 1.0);

    // The center of a sphere around the normals gives the middle direction.
    var ends: Extremes;
    var started = false;
    for (var f = 0u; f < meshlet.triangle_count; f++) {
        let row = unit_normal(points, vertices, triangles, meshlet, f);
        let n = row.xyz;
        if row.w > 1.0 { return useless; }
        if all(n == vec3f()) { continue; }
        if started { widen_extremes(&ends, n); } else { start_extremes(&ends, n); }
        started = true;
    }
    if !started { return useless; }
    var sphere = first_sphere(&ends, 3u);
    for (var f = 0u; f < meshlet.triangle_count; f++) {
        let n = unit_normal(points, vertices, triangles, meshlet, f).xyz;
        if any(n != vec3f()) { sphere = grow_sphere(sphere, n); }
    }
    let size = length(sphere.xyz);
    if size == 0.0 { return useless; }
    let axis = sphere.xyz / size;

    var least = 1.0;
    for (var f = 0u; f < meshlet.triangle_count; f++) {
        let n = unit_normal(points, vertices, triangles, meshlet, f);
        if any(n.xyz != vec3f()) { least = min(least, dot(n.xyz, axis) - n.w); }
    }
    // A cone of about 168 degrees or more hides almost nothing.
    if least <= 0.1 { return useless; }
    return vec4f(axis, min(sqrt(max(1.0 - least * least, 0.0)) + CUTOFF_MARGIN, 1.0));
}

// The normal, then how far rounding may have moved it. More than 1 means that the
// direction is unknown. All zero for a triangle that repeats a position, which is
// never visible.
fn unit_normal(
    points: ptr<storage, array<vec4f>, read>, vertices: EditWords, triangles: EditWords, meshlet: Meshlet, f: u32,
) -> vec4f {
    let v = unpack_triangle((*triangles)[meshlet.first_triangle + f]);
    let a = (*points)[(*vertices)[meshlet.first_vertex + v.x]].xyz;
    let b = (*points)[(*vertices)[meshlet.first_vertex + v.y]].xyz;
    let c = (*points)[(*vertices)[meshlet.first_vertex + v.z]].xyz;
    if same_position(a, b) || same_position(b, c) || same_position(c, a) { return vec4f(); }
    let scale = max(largest(b - a), largest(c - a));
    if scale < SMALLEST_EDGE { return vec4f(0.0, 0.0, 0.0, 2.0); }
    // Bring the edges near unit length, so that small triangles keep a normal.
    let n = cross((b - a) / scale, (c - a) / scale);
    let size = length(n);
    if size <= CROSS_ERROR { return vec4f(0.0, 0.0, 0.0, 2.0); }
    return vec4f(n / size, CROSS_ERROR / size);
}

// Compares bits, because `==` may treat two different tiny numbers as equal. Zero
// still equals negative zero.
fn same_position(a: vec3f, b: vec3f) -> bool {
    let x = bitcast<vec3u>(a);
    let y = bitcast<vec3u>(b);
    return all((x == y) | (((x | y) << vec3u(1u)) == vec3u()));
}

fn largest(v: vec3f) -> f32 {
    return max(abs(v.x), max(abs(v.y), abs(v.z)));
}

// Avoids squares that are too small for a float.
fn scaled_length(v: vec3f) -> f32 {
    let scale = largest(v);
    if scale == 0.0 { return 0.0; }
    return scale * length(v / scale);
}

// The points that lie farthest each way along seven directions.
struct Extremes {
    low: array<vec4f, 7>,
    high: array<vec4f, 7>,
}

const DIAGONAL = 0.57735026;
const DIRECTIONS = array(
    vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0),
    vec3f(DIAGONAL, DIAGONAL, DIAGONAL), vec3f(-DIAGONAL, DIAGONAL, DIAGONAL),
    vec3f(DIAGONAL, -DIAGONAL, DIAGONAL), vec3f(DIAGONAL, DIAGONAL, -DIAGONAL),
);

fn start_extremes(ends: ptr<function, Extremes>, p: vec3f) {
    for (var i = 0u; i < 7u; i++) {
        let row = vec4f(p, dot(p, DIRECTIONS[i]));
        (*ends).low[i] = row;
        (*ends).high[i] = row;
    }
}

fn widen_extremes(ends: ptr<function, Extremes>, p: vec3f) {
    for (var i = 0u; i < 7u; i++) {
        let row = vec4f(p, dot(p, DIRECTIONS[i]));
        if row.w < (*ends).low[i].w { (*ends).low[i] = row; }
        if row.w > (*ends).high[i].w { (*ends).high[i] = row; }
    }
}

// The sphere across the longest of the first `count` extremes.
fn first_sphere(ends: ptr<function, Extremes>, count: u32) -> vec4f {
    var best = vec4f((*ends).low[0].xyz, 0.0);
    for (var i = 0u; i < count; i++) {
        let a = (*ends).low[i].xyz;
        let b = (*ends).high[i].xyz;
        let radius = 0.5 * scaled_length(b - a);
        if radius > best.w { best = vec4f(a + 0.5 * (b - a), radius); }
    }
    return best;
}

fn grow_sphere(sphere: vec4f, p: vec3f) -> vec4f {
    let away = p - sphere.xyz;
    let d = scaled_length(away);
    if d <= sphere.w { return sphere; }
    return vec4f(sphere.xyz + away * ((d - sphere.w) / (2.0 * d)), 0.5 * (sphere.w + d));
}
