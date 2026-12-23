//! Compute a meshlet’s bounding box, sphere and normal cone for culling.
//! The box and sphere enclose the meshlet. The cone bounds the directions
//! of its triangle normals so you can reject back faces a whole meshlet at a time.

// Provenance: ported from meshopt_computeMeshletBounds in meshoptimizer's
// src/meshletutils.cpp, MIT. See THIRD_PARTY_NOTICES.
import package::mesh::layout::EditWords;
import package::meshlets::layout::{Meshlet, unpack_triangle};

/// A meshlet's surface area and bounds for deciding whether to skip drawing it.
public struct MeshletBounds {
    /// Sphere center in `xyz` and radius in `w`.
    sphere: vec4f,
    /// Cone axis in `xyz` and cutoff for [`faces_away`] in `w`. A zero axis and cutoff
    /// of 1 disable back-face rejection.
    cone: vec4f,
    /// Componentwise minimum of the vertex positions.
    low: vec3f,
    /// Sum of the triangle areas in square mesh units. The GPU may round areas
    /// below about `1e-38` to zero.
    area: f32,
    /// Componentwise maximum of the vertex positions.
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

/// Returns a meshlet's bounding sphere, box, cone of face normals and surface area.
/// Supply at least one triangle, valid list ranges and valid vertex indices in both
/// the meshlet and the mesh. Position components must be finite and at most 2^30
/// in magnitude. The box may round magnitudes below about 1e-38 to zero. Each lane
/// can process a different meshlet.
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
    let cone = normal_cone(points, vertices, triangles, meshlet);
    return MeshletBounds(vec4f(sphere.xyz, radius), cone, low, surface_area(points, vertices, triangles, meshlet), high);
}

fn surface_area(
    points: ptr<storage, array<vec4f>, read>, vertices: EditWords, triangles: EditWords, meshlet: Meshlet,
) -> f32 {
    var total = 0.0;
    for (var f = 0u; f < meshlet.triangle_count; f++) {
        let v = unpack_triangle((*triangles)[meshlet.first_triangle + f]);
        let a = (*points)[(*vertices)[meshlet.first_vertex + v.x]].xyz;
        let b = (*points)[(*vertices)[meshlet.first_vertex + v.y]].xyz - a;
        let c = (*points)[(*vertices)[meshlet.first_vertex + v.z]].xyz - a;
        let longest = max(largest(b), largest(c));
        if longest < SMALLEST_EDGE { continue; }
        // Scale both edges so the largest component has magnitude in [1, 2).
        // A power of two avoids extra rounding that can make points on a line
        // look like a thin triangle with nonzero area.
        let scale = bitcast<f32>(bitcast<u32>(longest) & 0x7f800000u);
        total += 0.5 * scale * (scale * scaled_length(cross(b / scale, c / scale)));
    }
    return total;
}

/// Returns true if a renderer that culls back faces can skip this meshlet. Pass the
/// camera position in the same space as the bounds. Front faces have counterclockwise
/// winding as seen from the camera.
///
/// Returns false for uncertain directions or if any component of the offset from the
/// sphere center exceeds 1e30 in magnitude.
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

// Unit normal and estimated rounding error. An error above 1 means the direction is
// unknown. A repeated position gives a zero vector because the triangle has no area.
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

// Compare bits to distinguish tiny coordinates that may flush to zero. Treat positive
// and negative zero as equal.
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

// Start with the sphere spanning the longest of the first `count` pairs.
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
