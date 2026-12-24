//! Find the closest point on a prepared surface.
//! A descriptor is local to one allocation. Keep each slot together
//! with its triangle, feature and node buffers. See [prepared geometry](../../docs/prepared_geometry.md).
import nibe_gpu::spatial::bvh::{Bvh, BvhNode, bvh_node_count};
import nibe_gpu::spatial::morton::morton_code_3d;
import nibe_gpu::geom::box::{Box_3d_f32, box_distance_squared_3d};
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

// Save at most one branch per level. The 30-bit keys and 32-bit face IDs
// give at most 62 levels.
const WAITING = 64u;

// The high bit marks a face ID. Other entries point to tree nodes.
const LEAF = 0x80000000u;

// Limit the nodes visited per step so lanes with short paths can test
// their triangles sooner.
const WALK = 4u;

// Roundoff can make a box seem farther away than a triangle inside it.
// Reduce the squared distance slightly before ruling out the box.
const SHRINK = 0.99999904632568359375;

/// Holds one nearest-point search. Call [`nearest_start`], then [`nearest_step`]
/// while `done` is false. Leave all fields unchanged between calls.
public struct NearestSearch {
    /// Read the result once `done` is true. Only `HIT` gives a point.
    best: QueryHit,
    /// True when the search has finished, including a miss or a rejected job.
    done: bool,
    point: vec3f,
    // Keep faces at this squared distance so a smaller face ID can win a tie.
    limit: f32,
    // The mesh uses `faces` triangles from `base` and `count` nodes from `root`.
    base: u32,
    faces: u32,
    root: u32,
    count: u32,
    // Visit `at` next. The first `top` entries in `waiting` hold saved branches.
    // Each matching `bounds` entry gives a lower bound on squared distance.
    at: u32,
    top: u32,
    waiting: array<u32,WAITING>,
    bounds: array<f32,WAITING>,
}

/// Returns a key for sorting nearest-point jobs by mesh and then by position.
/// Searches for nearby points often read the same tree nodes. Supply an
/// indexed surface and its matching nodes. Points outside the tree's box
/// use the nearest point on the box for sorting only.
///
/// A missing mesh, mismatched epoch, empty tree or coordinate outside
/// ±2^30 gives `0xffffffff`. Valid jobs can share this key. Keep every
/// job and check its search result for errors.
public fn nearest_key(surface: Prepared, nodes: Nodes, job: PointJob) -> u32 {
    let meshes = arrayLength(surface);
    if job.mesh >= meshes { return INVALID; }
    let d = (*surface)[job.mesh];
    if job.epoch != d.epoch || d.tree.count == 0u || !point_supported(job.point) { return INVALID; }

    // With just one triangle, every search visits the same node.
    var code = 0u;
    if d.tree.count > 1u {
        let root = (*nodes)[d.tree.offset];
        code = morton_code_3d(job.point,min(root.left_low,root.right_low),
                              max(root.left_high,root.right_high));
    }

    // The 30-bit position leaves two high bits for the mesh ID. Each extra
    // mesh bit takes the place of one low bit of position detail.
    let bits = max(2u,32u - countLeadingZeros(meshes - 1u));
    return (job.mesh << (32u - bits)) | (code >> (bits - 2u));
}

/// Starts a new search in `s`, replacing any previous search. Use the current
/// surface epoch, point coordinates within ±2^30 and a finite, nonnegative
/// `max_d2`. A point exactly at this squared distance counts as a hit.
/// Set `indexed` to use a prepared index. Check `done` immediately after this
/// call. Scans (`indexed = false`), empty surfaces and rejected jobs finish here.
public fn nearest_start(s: ptr<function, NearestSearch>, surface: Prepared, triangles: Surface,
                        nodes: Nodes, job: PointJob, indexed: bool) {
    (*s).done = true;

    if job.mesh >= arrayLength(surface) { (*s).best = miss(RESOURCE,0u,0u,0u); return; }
    let d = (*surface)[job.mesh];
    let r = d.capture;
    let status = prepared_status(d,job.epoch,select(0u,INDEX,indexed),
                                 arrayLength(triangles),arrayLength(nodes));
    (*s).best = miss(status,d.epoch,0u,0u);
    if status != HIT && status != EMPTY { return; }
    if !point_supported(job.point) || job.max_d2 < 0.0
        || (bitcast<u32>(job.max_d2) & 0x7fffffffu) >= 0x7f800000u {
        (*s).best.status = BAD_INPUT;
        return;
    }
    if status == EMPTY { return; }

    if !indexed {
        let hit = project_point(triangles,r.base,r.faces,r.limit,job.point);
        (*s).best = miss(hit.status,d.epoch,r.usable,0u);
        if hit.status != HIT { return; }
        (*s).best.status = EMPTY;
        if hit.distance_squared > job.max_d2 { return; }
        (*s).best = QueryHit(hit.point,hit.distance_squared,hit.barycentric,hit.face,HIT,
                             d.epoch,r.usable,0u);
        return;
    }

    // A tree with one face stores its ID directly in the root.
    (*s).best.status = EMPTY;
    (*s).point = job.point;
    (*s).limit = job.max_d2;
    (*s).base = r.base;
    (*s).faces = r.faces;
    (*s).root = d.tree.offset;
    (*s).count = bvh_node_count(d.tree.count);
    (*s).top = 0u;
    (*s).at = 0u;
    if d.tree.count == 1u {
        (*s).at = LEAF | (*nodes)[(*s).root].left;
        (*s).best.visits = 1u;
    }
    (*s).done = false;
}

// Resume the most recently saved branch still within range, or finish.
fn nearest_resume(s: ptr<function, NearestSearch>) {
    while (*s).top > 0u {
        (*s).top--;
        if (*s).bounds[(*s).top] <= (*s).limit {
            (*s).at = (*s).waiting[(*s).top];
            return;
        }
    }
    (*s).done = true;
}

fn nearest_refuse(s: ptr<function, NearestSearch>, status: u32) {
    (*s).best = miss(status,(*s).best.epoch,(*s).best.tested,(*s).best.visits);
    (*s).done = true;
}

/// Advances an unfinished search by up to four nodes and one triangle.
/// Use the same unchanged triangle and node buffers as in [`nearest_start`].
/// Stop when `done` is true. The smallest face ID wins a tie.
public fn nearest_step(s: ptr<function, NearestSearch>, triangles: Surface, nodes: Nodes) {
    // Visit the nearer box first. Save the other only if it's within range.
    for (var walked = 0u; walked < WALK && !(*s).done && (*s).at < LEAF; walked++) {
        if (*s).best.visits >= (*s).count || (*s).at >= (*s).count {
            nearest_refuse(s,RESOURCE);
            return;
        }
        (*s).best.visits++;
        let node = (*nodes)[(*s).root + (*s).at];
        let a = SHRINK * box_distance_squared_3d(Box_3d_f32(node.left_low,node.left_high),(*s).point);
        let b = SHRINK * box_distance_squared_3d(Box_3d_f32(node.right_low,node.right_high),(*s).point);
        if min(a,b) > (*s).limit {
            nearest_resume(s);
            continue;
        }
        let left = node.left | ((node.flags & 1u) << 31u);
        let right = node.right | ((node.flags & 2u) << 30u);
        (*s).at = select(left,right,b < a);
        if max(a,b) <= (*s).limit {
            if (*s).top == WAITING { nearest_refuse(s,RESOURCE); return; }
            (*s).waiting[(*s).top] = select(right,left,b < a);
            (*s).bounds[(*s).top] = max(a,b);
            (*s).top++;
        }
    }
    if (*s).done || (*s).at < LEAF { return; }

    // The initial face ID is INVALID, so the first face exactly at the
    // distance limit wins. Later ties go to the smaller ID.
    let face = (*s).at & ~LEAF;
    if face >= (*s).faces { nearest_refuse(s,RESOURCE); return; }
    let hit = project_triangle((*triangles)[(*s).base + face], (*s).point);
    (*s).best.tested++;
    if hit.status != HIT { nearest_refuse(s,BAD_INPUT); return; }
    if hit.distance_squared < (*s).limit
            || (hit.distance_squared == (*s).limit && face < (*s).best.face) {
        (*s).limit = hit.distance_squared;
        (*s).best.point = hit.point;
        (*s).best.distance_squared = hit.distance_squared;
        (*s).best.barycentric = hit.barycentric;
        (*s).best.face = face;
        (*s).best.status = HIT;
    }
    nearest_resume(s);
}

/// A single independent lane. Set indexed=false for the original
/// full-face scan. A miss inside a finite search limit reports EMPTY.
public fn nearest(surface: Prepared, triangles: Surface, nodes: Nodes,
                  job: PointJob, indexed: bool) -> QueryHit {
    var s: NearestSearch;
    nearest_start(&s,surface,triangles,nodes,job,indexed);
    while !s.done { nearest_step(&s,triangles,nodes); }
    return s.best;
}
