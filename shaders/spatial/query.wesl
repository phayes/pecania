//! Cast rays and find faces whose bounding boxes overlap a query box. Read
//! only immutable rows. Box queries write disjoint ranges, one fixed-size
//! range per job.
import nibe_gpu::geom::box::{
    Box_3d_f32, box_empty_3d_f32, box_overlaps_3d_f32, box_ray_interval_conservative_3d,
};
import nibe_gpu::geom::triangle::triangle_ray_intersection;
import nibe_gpu::spatial::bvh::{
    bvh_node_count, bvh_overlap, bvh_overlap_step, bvh_ray, bvh_ray_step, bvh_ray_accept,
};
import package::mesh::layout::{INVALID};
import package::spatial::prepared::{Prepared, PreparedDesc, Nodes, INDEX, prepared_status, triangle_bounds, projection_bounds};
import package::geom::source::{Surface, HIT, EMPTY, RESOURCE, BAD_INPUT};
import package::geom::triangle_frame::point_supported;

/// Call after prepared_status(..., INDEX, ...) reports HIT or EMPTY.
/// A singleton has no right child. Bounds include projection roundoff.
public fn surface_bounds(d: PreparedDesc, nodes: Nodes) -> Box_3d_f32 {
    if d.tree.count == 0u { return box_empty_3d_f32(); }
    let root = (*nodes)[d.tree.offset];
    if d.tree.count == 1u { return Box_3d_f32(root.left_low,root.left_high); }
    return Box_3d_f32(min(root.left_low,root.right_low), max(root.left_high,root.right_high));
}

public struct BoxJob {
    low: vec3f,
    mesh: u32,
    high: vec3f,
    epoch: u32,
}

public const CAPACITY = 8u;

public struct BoxReport {
    status: u32,
    epoch: u32,
    count: u32,
    visits: u32,
}

/// Touching counts. Return the full required count on CAPACITY, even
/// with stride zero. Only HIT authorizes reading count entries from
/// ids[slot*stride..]. Ignore any scratch writes on a failed job.
public fn overlaps(surface: Prepared, triangles: Surface, nodes: Nodes, job: BoxJob,
    indexed: bool, slot: u32, stride: u32, ids: ptr<storage, array<u32>, read_write>) -> BoxReport {
    if job.mesh >= arrayLength(surface) { return BoxReport(RESOURCE,0u,0u,0u); }
    let d = (*surface)[job.mesh];
    let r = d.capture;
    let status = prepared_status(d,job.epoch,select(0u,INDEX,indexed),
                                 arrayLength(triangles),arrayLength(nodes));
    if status != HIT && status != EMPTY { return BoxReport(status,d.epoch,0u,0u); }
    if !point_supported(job.low) || !point_supported(job.high) || any(job.low > job.high) {
        return BoxReport(BAD_INPUT,d.epoch,0u,0u);
    }
    if stride != 0u && slot >= arrayLength(ids) / stride { return BoxReport(RESOURCE,d.epoch,0u,0u); }
    if status == EMPTY { return BoxReport(EMPTY,d.epoch,0u,0u); }
    let region = Box_3d_f32(job.low,job.high);
    var q = bvh_overlap(d.tree,region);
    let n = bvh_node_count(d.tree.count);
    var row = 0u;
    var result = BoxReport(EMPTY,d.epoch,0u,0u);
    loop {
        var face = row;
        if indexed {
            if q.cursor.done { break; }
            if result.visits >= 3u*n || q.cursor.index - d.tree.offset >= n {
                return BoxReport(RESOURCE,d.epoch,0u,result.visits);
            }
            result.visits++;
            if !bvh_overlap_step(&q, (*nodes)[q.cursor.index]) { continue; }
            face = q.id;
            if face >= r.faces { return BoxReport(RESOURCE,d.epoch,0u,result.visits); }
        } else {
            if row >= r.faces { break; }
            row++;
        }
        let t = (*triangles)[r.base + face];
        if !indexed && t.kind == EMPTY { continue; }
        if t.kind != HIT { return BoxReport(BAD_INPUT,d.epoch,0u,result.visits); }
        // Remove the projection padding at the leaf. These are still
        // box candidates, not a triangle/box intersection predicate.
        if box_overlaps_3d_f32(triangle_bounds(t),region) {
            if result.count < stride { (*ids)[slot*stride + result.count] = face; }
            result.count++;
        }
    }
    if result.count != 0u { result.status = select(HIT,CAPACITY,result.count > stride); }
    return result;
}

public struct RayJob {
    origin: vec3f,
    mesh: u32,
    direction: vec3f,
    epoch: u32,
    t_min: f32,
    t_max: f32,
}

public struct RayHit {
    barycentric: vec3f,
    face: u32,
    t: f32,
    front: u32,
    status: u32,
    epoch: u32,
    tested: u32,
    visits: u32,
}

fn rejected(status: u32, epoch: u32) -> RayHit {
    return RayHit(vec3f(),INVALID,0.0,0u,status,epoch,0u,0u);
}

fn failed_ray(status: u32, best: RayHit) -> RayHit {
    return RayHit(vec3f(),INVALID,0.0,0u,status,best.epoch,best.tested,best.visits);
}

fn ray_supported(job: RayJob) -> bool {
    let endpoints = bitcast<vec2u>(vec2f(job.t_min,job.t_max)) & vec2u(0x7fffffffu);
    let mag = bitcast<vec3u>(job.direction) & vec3u(0x7fffffffu);
    return point_supported(job.origin) && point_supported(job.direction)
        && any(mag != vec3u()) && all((mag == vec3u()) | (mag >= vec3u(0x30800000u)))
        && all(endpoints < vec2u(0x7f800000u)) && job.t_min <= job.t_max;
}

// Search just past the best hit so rounding cannot hide a closer face or a tie.
// Box entry times can round early by 2^-19 relative to their magnitude.
// Allow 2^-18 for that error and add a fixed margin near zero.
fn search_end(t: f32) -> f32 {
    return t + (abs(t) * 3.814697265625e-6 + 1.0e-30);
}

/// Returns the first hit on either side of a face from `t_min` through `t_max`,
/// or `EMPTY` for a miss. The smallest face ID wins ties at the same `t`.
/// Use the surface's current epoch and finite, ordered limits. Keep origin and
/// direction components within ±2^30. The direction must be nonzero and each
/// nonzero component must have magnitude at least 2^-30.
///
/// Set `indexed` to use a prepared index. A scan gives the same hit, though
/// the work counts can differ. The index can skip later hits, so this query
/// cannot count crossings.
public fn raycast(surface: Prepared, triangles: Surface, nodes: Nodes,
                   job: RayJob, indexed: bool) -> RayHit {
    if job.mesh >= arrayLength(surface) { return rejected(RESOURCE,0u); }
    let d = (*surface)[job.mesh];
    let r = d.capture;
    let status = prepared_status(d,job.epoch,select(0u,INDEX,indexed),
                                 arrayLength(triangles),arrayLength(nodes));
    if status != HIT && status != EMPTY { return rejected(status,d.epoch); }
    if !ray_supported(job) { return rejected(BAD_INPUT,d.epoch); }
    var best = rejected(EMPTY,d.epoch);
    // |coordinate difference| <= 2^31 and a nonzero component
    // has magnitude >= 2^-30. Keep slab widening finite at f32::MAX.
    let limit = bitcast<f32>(0x5e800000u); // 2^62
    let lo = max(job.t_min,-limit);
    let hi = min(job.t_max, limit);
    if status == EMPTY || lo > hi { return best; }
    let mag = abs(job.direction);
    var axis = select(0u,1u,mag.y > mag.x);
    if mag.z > mag[axis] { axis = 2u; }
    var q = bvh_ray(d.tree,job.origin,job.direction,lo,hi);
    let n = bvh_node_count(d.tree.count);
    var row = 0u;
    loop {
        var face = row;
        if indexed {
            if q.cursor.done { break; }
            if best.visits >= 3u*n || q.cursor.index - d.tree.offset >= n {
                return failed_ray(RESOURCE,best);
            }
            best.visits++;
            if !bvh_ray_step(&q, (*nodes)[q.cursor.index]) { continue; }
            face = q.id;
            if face >= r.faces { return failed_ray(RESOURCE,best); }
        } else {
            if row >= r.faces { break; }
            row++;
        }
        let t = (*triangles)[r.base + face];
        if !indexed && t.kind == EMPTY { continue; }
        if t.kind != HIT { return failed_ray(BAD_INPUT,best); }
        // Apply the index's box test to scans too. At long range, rounding
        // can make a ray appear to hit a face even when it misses the box.
        let span = box_ray_interval_conservative_3d(projection_bounds(t),job.origin,job.direction,lo,hi);
        if !indexed && span.x > span.y { continue; }
        best.tested++;
        // For distant faces, corner-origin can erase even an entire
        // edge. Advance along the dominant direction first. Keep
        // nearby offsets local to avoid rounding back to world space.
        let depth = t.a[axis] - job.origin[axis];
        var shift = 0.0;
        var origin = job.origin;
        if abs(depth) > 65536.0 * t.unit {
            shift = depth / job.direction[axis];
            origin = fma(job.direction,vec3f(shift),origin);
        }
        // A power-of-two scale keeps the squared area normal for the
        // smallest supported triangles. Scale the ray too to preserve t.
        let s = 1.0 / t.unit;
        let h = triangle_ray_intersection(t.a*s,t.b*s,t.c*s,origin*s,job.direction*s,-limit,limit);
        // Avoid weighting three identical depths at an endpoint.
        var param = shift + h.t;
        if t.a[axis] == t.b[axis] && t.a[axis] == t.c[axis] {
            param = depth / job.direction[axis];
        }
        if !h.hit || param < lo || param > hi { continue; }
        // A grazing hit can round to a time before the ray enters the face's
        // box. Clamp it to the entry time so the search doesn't stop too soon.
        if span.x <= span.y { param = max(param,span.x); }
        if best.status != HIT || param < best.t || (param == best.t && face < best.face) {
            _ = bvh_ray_accept(&q,search_end(param));
            best.face = face;
            best.barycentric = h.weights;
            best.front = u32(h.front);
            best.t = param;
            best.status = HIT;
        }
    }
    return best;
}
