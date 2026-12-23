//! Find the closest point on a prepared surface.
//! A descriptor is local to one allocation. Keep each slot together
//! with its triangle, feature and node buffers. See [prepared geometry](../../docs/prepared_geometry.md).
import nibe_gpu::spatial::bvh::{Bvh, BvhNode, bvh_node_count, bvh_nearest, bvh_nearest_step, bvh_nearest_accept};
import nibe_gpu::geom::box::Box_3d_f32;
import package::mesh::layout::{INVALID, MeshDesc, attribute_rows_fit};
import package::mesh::positions::{VertexReport, positions_ready};
import package::geom::triangle_frame::point_supported;
import package::surface::capture::{SurfaceReport, surface_status};
import package::geom::source::{Surface, SourceTriangle, HIT, EMPTY, BAD_INPUT, RESOURCE};
import package::geom::projection::{project_point, project_triangle};

public const SNAPSHOT = 1u;
public const FEATURES = 2u;
public const INDEX = 4u;
/// Requested to allow plan reuse. Set on output only for an actual refit.
public const REFIT = 8u;
public const STALE = 6u;
public const EXHAUSTED = 7u;

public struct PreparedDesc {
    capture: SurfaceReport,
    tree: Bvh,
    epoch: u32,
    ready: u32,
    status: u32,
}

public alias Prepared = ptr<storage, array<PreparedDesc>, read>;
public alias Nodes = ptr<storage, array<BvhNode>, read>;

/// Compare live reports for the same mesh in the same allocation. A
/// snapshot may still answer original-surface queries after this fails.
/// Call prepared_status first to check the epoch and required bindings.
public fn snapshot_matches(mesh: MeshDesc, p: VertexReport, d: PreparedDesc) -> bool {
    let r = d.capture;
    return (d.status == HIT || d.status == EMPTY) && d.status == r.status
        && (d.ready & SNAPSHOT) != 0u && d.epoch != 0u
        && r.base == mesh.face_base && r.faces == mesh.face_count
        && positions_ready(mesh,r.source) && positions_ready(mesh,p)
        && p.id == r.source.id && p.generation == r.source.generation;
}

/// Local source vertex IDs in corner order and packed directed edges.
/// Entry i starts at vertices[i]. The two scalar words are reserved.
public struct FaceFeatures {
    vertices: vec3u,
    reserved0: u32,
    edges: vec3u,
    reserved1: u32,
}

/// For a usable source face. The stored area vector is scaled twice.
public fn normal_area(t: SourceTriangle) -> vec4f {
    if t.kind != HIT { return vec4f(); }
    let n = length(t.area);
    return vec4f(t.area / n, 0.5 * n * t.unit * t.unit);
}

public fn triangle_bounds(t: SourceTriangle) -> Box_3d_f32 {
    return Box_3d_f32(min(t.a, min(t.b,t.c)), max(t.a, max(t.b,t.c)));
}

/// Local interpolation clamps the offset before adding an anchor. Even
/// a clamped offset can round past the absolute endpoint. Include those
/// rounded extrema so nearest pruning agrees with the point we publish.
public fn projection_bounds(t: SourceTriangle) -> Box_3d_f32 {
    let b = triangle_bounds(t);
    var bounds = b;
    let corners = array(t.a, t.b, t.c);
    for (var i = 0u; i < 3u; i++) {
        let p = corners[i];
        bounds.low = min(bounds.low, p + (b.low - p));
        bounds.high = max(bounds.high, p + (b.high - p));
    }
    return bounds;
}

/// Require an exact nonzero epoch. Check against this same slot and
/// allocation even if the position stamp has not changed since capture.
public fn prepared_status(d: PreparedDesc, epoch: u32, required: u32,
                          triangles: u32, nodes: u32) -> u32 {
    if d.status == EXHAUSTED { return EXHAUSTED; }
    if epoch == 0u || epoch != d.epoch { return STALE; }
    if d.status == BAD_INPUT || d.status == RESOURCE { return d.status; }
    let status = surface_status(d.capture, triangles);
    if status != HIT && status != EMPTY { return status; }
    let bits = required | SNAPSHOT;
    if d.status != status || (d.ready & bits) != bits { return RESOURCE; }
    if (bits & INDEX) != 0u && (d.tree.count != d.capture.usable
        || !attribute_rows_fit(d.tree.offset,bvh_node_count(d.tree.count),nodes)) {
        return RESOURCE;
    }
    return status;
}

/// All limits are inclusive and in squared length units.
public struct PointJob {
    point: vec3f,
    mesh: u32,
    max_d2: f32,
    epoch: u32,
}

public struct QueryHit {
    point: vec3f,
    distance_squared: f32,
    barycentric: vec3f,
    face: u32,
    status: u32,
    epoch: u32,
    tested: u32,
    visits: u32,
}

/// Return a three-bit mask of participating corners. One bit identifies
/// a vertex, two an edge, three the face interior. Zero means no hit.
public fn feature_mask(hit: QueryHit) -> u32 {
    if hit.status != HIT { return 0u; }
    let w = hit.barycentric;
    return u32(w.x > 0.0) | (u32(w.y > 0.0) << 1u) | (u32(w.z > 0.0) << 2u);
}

fn miss(status: u32, epoch: u32, tested: u32, visits: u32) -> QueryHit {
    return QueryHit(vec3f(),0.0,vec3f(),INVALID,status,epoch,tested,visits);
}

/// A single independent lane. Set indexed=false for the original
/// full-face scan. A miss inside a finite search limit reports EMPTY.
public fn nearest(surface: Prepared, triangles: Surface, nodes: Nodes,
                  job: PointJob, indexed: bool) -> QueryHit {
    if job.mesh >= arrayLength(surface) { return miss(RESOURCE,0u,0u,0u); }
    let d = (*surface)[job.mesh];
    let r = d.capture;
    let status = prepared_status(d,job.epoch,select(0u,INDEX,indexed),
                                 arrayLength(triangles),arrayLength(nodes));
    if status != HIT && status != EMPTY { return miss(status,d.epoch,0u,0u); }
    if !point_supported(job.point) || job.max_d2 < 0.0
        || (bitcast<u32>(job.max_d2) & 0x7fffffffu) >= 0x7f800000u {
        return miss(BAD_INPUT,d.epoch,0u,0u);
    }
    if status == EMPTY { return miss(EMPTY,d.epoch,0u,0u); }
    var best = miss(EMPTY,d.epoch,0u,0u);
    if !indexed {
        let hit = project_point(triangles,r.base,r.faces,r.limit,job.point);
        if hit.status != HIT { return miss(hit.status,d.epoch,r.usable,0u); }
        if hit.distance_squared > job.max_d2 { return miss(EMPTY,d.epoch,r.usable,0u); }
        return QueryHit(hit.point,hit.distance_squared,hit.barycentric,hit.face,HIT,d.epoch,r.usable,0u);
    }
    var q = bvh_nearest(d.tree, job.point, job.max_d2);
    let n = bvh_node_count(d.tree.count);
    // Each branch is visited on entry and at most once per child.
    while !q.cursor.done {
        if best.visits >= 3u * n || q.cursor.index - d.tree.offset >= n {
            return miss(RESOURCE,d.epoch,best.tested,best.visits);
        }
        best.visits++;
        if !bvh_nearest_step(&q, (*nodes)[q.cursor.index]) { continue; }
        if q.id >= r.faces { return miss(RESOURCE,d.epoch,best.tested,best.visits); }
        let hit = project_triangle((*triangles)[r.base + q.id], job.point);
        best.tested++;
        if hit.status != HIT { return miss(BAD_INPUT,d.epoch,best.tested,best.visits); }
        if bvh_nearest_accept(&q, hit.distance_squared) {
            best.point = hit.point;
            best.distance_squared = hit.distance_squared;
            best.barycentric = hit.barycentric;
            best.face = q.id;
            best.status = HIT;
        }
    }
    return best;
}
