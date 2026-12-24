//! Compute a winding number for each point to tell whether it lies inside a closed triangle mesh.
//! Prepare the mesh first, then call [`winding_at`] once per point. The mesh can be any size and
//! may contain overlapping or nested surfaces.
import nibe_gpu::spatial::bvh::{bvh_node_count, bvh_overlap, bvh_overlap_step};
import package::geom::source::{Surface, HIT, EMPTY, BAD_INPUT, RESOURCE};
import package::geom::triangle_frame::point_supported;
import package::spatial::internal::orientation::axis_box;
import package::spatial::prepared::{Prepared, Nodes, PointJob, INDEX, prepared_status};

/// The result of testing one point against a closed mesh.
public struct PointWinding {
    /// `HIT` means the count is valid, even for an outside point. `EMPTY` means the mesh has no
    /// usable triangles. Any other value indicates an error.
    status: u32,
    /// The mesh version used for this query.
    epoch: u32,
    /// The signed number of closed surfaces (shells) that enclose the point. Each outward-facing
    /// shell adds 1 and each inward-facing shell subtracts 1. Two outward-facing shells give 2
    /// where they overlap. An inward-facing shell inside an outward-facing one creates a cavity
    /// with a count of zero.
    ///
    /// An odd count means an odd number of shells enclose the point, regardless of which way they
    /// face. The count is zero outside all shells and whenever the status is not `HIT`.
    winding: i32,
    /// Number of steps through the search tree. Zero for a full scan, an empty mesh or an error.
    visits: u32,
}

// A positive result means the turn from `a` to `b` about the origin is counterclockwise. When
// fused, the first `fma` recovers the rounding error in `product`.
fn turn_between(a: vec2f, b: vec2f) -> f32 {
    let product = a.y * b.x;
    let lost = fma(-a.y, b.x, product);
    return fma(a.x, b.y, -product) + lost;
}

// Count crossings of the positive x axis as +1 for an upward edge, −1 for a downward edge and 0 for
// a miss. Always put the lower end first so both triangles sharing an edge round the same way, even
// though they traverse the edge in opposite directions.
fn edge_crossing(a: vec2f, b: vec2f) -> i32 {
    let up = a.y < 0.0 && b.y >= 0.0;
    let down = b.y < 0.0 && a.y >= 0.0;
    if !up && !down { return 0i; }
    let low = select(b, a, up);
    let high = select(a, b, up);
    if turn_between(low, high) <= 0.0 { return 0i; }
    return select(-1i, 1i, up);
}

// A ray from the origin along +z contributes +1 when it crosses the back of a triangle, −1 when it
// crosses the front and 0 when it misses.
fn triangle_crossing(a: vec3f, b: vec3f, c: vec3f) -> i32 {
    let turns = edge_crossing(a.xy, b.xy) + edge_crossing(b.xy, c.xy) + edge_crossing(c.xy, a.xy);
    if turns == 0i { return 0i; }

    // If all corners are on the same side of the query height, their heights alone settle the test.
    let z = vec3f(a.z, b.z, c.z);
    if all(z > vec3f()) { return turns; }
    if all(z <= vec3f()) { return 0i; }

    // Interpolate the height from the three corners. For nearly vertical triangles, solving the
    // plane equation can put a crossing far from the surface. The weights sum to a value with the
    // sign of `turns`, so multiplying by `turns` gives the sign of the height without division.
    let weights = vec3f(turn_between(b.xy, c.xy), turn_between(c.xy, a.xy), turn_between(a.xy, b.xy));
    return select(0i, turns, dot(weights, z) * f32(turns) > 0.0);
}

fn no_winding(status: u32, epoch: u32) -> PointWinding {
    return PointWinding(status, epoch, 0i, 0u);
}

/// Returns the winding number at `job.point`. A nonzero count with status `HIT` means the point is
/// inside. Each edge must have a matching edge running in the opposite direction. The query does
/// not check this. Results for open meshes are unreliable.
///
/// Use the prepared mesh's current nonzero epoch. A missing mesh returns `RESOURCE`, a mismatched
/// epoch returns `STALE` and a coordinate outside ±2^30 or a nonfinite coordinate returns
/// `BAD_INPUT`. The query also reports errors from preparation.
///
/// Set `indexed` to use the prepared search index. A missing required index returns `RESOURCE`. Set
/// it to false to get the same count by testing every triangle. The query ignores `job.max_d2`, so
/// you can reuse jobs from a nearest-point search.
///
/// Rounding can change the answer within about a millionth of the distance from the point to the
/// farthest corner of the nearest triangle. A point on the surface can count as inside or outside.
/// On an edge or corner, the count can differ from the counts on both sides.
///
/// Preparation skips triangles with three distinct corners on a straight line. A point almost
/// directly below one of these triangles can get the wrong count, even far from the mesh.
public fn winding_at(surface: Prepared, triangles: Surface, nodes: Nodes, job: PointJob,
                     indexed: bool) -> PointWinding {
    // Validate the point even if the mesh has no usable triangles.
    if job.mesh >= arrayLength(surface) { return no_winding(RESOURCE, 0u); }
    let d = (*surface)[job.mesh];
    let status = prepared_status(d, job.epoch, select(0u, INDEX, indexed),
                                 arrayLength(triangles), arrayLength(nodes));
    if status != HIT && status != EMPTY { return no_winding(status, d.epoch); }
    if !point_supported(job.point) { return no_winding(BAD_INPUT, d.epoch); }
    if status == EMPTY { return no_winding(EMPTY, d.epoch); }

    // Count crossings above the point. The index lets us skip groups of triangles the ray misses.
    var result = PointWinding(HIT, d.epoch, 0i, 0u);
    var query = bvh_overlap(d.tree, axis_box(job.point, 2u));
    let count = bvh_node_count(d.tree.count);
    var row = 0u;
    loop {
        var face = row;
        if indexed {
            if query.cursor.done { break; }
            if result.visits >= 3u * count || query.cursor.index - d.tree.offset >= count {
                return no_winding(RESOURCE, d.epoch);
            }
            result.visits++;
            if !bvh_overlap_step(&query, (*nodes)[query.cursor.index]) { continue; }
            face = query.id;
            if face >= d.capture.faces { return no_winding(RESOURCE, d.epoch); }
        } else {
            if row >= d.capture.faces { break; }
            row++;
        }
        let t = (*triangles)[d.capture.base + face];
        if !indexed && t.kind == EMPTY { continue; }
        if t.kind != HIT { return no_winding(BAD_INPUT, d.epoch); }
        result.winding += triangle_crossing(t.a - job.point, t.b - job.point, t.c - job.point);
    }
    return result;
}
