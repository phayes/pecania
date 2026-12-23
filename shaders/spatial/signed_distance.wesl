//! Measure the distance to a solid’s boundary with a negative sign inside.
//! One lane per sample. Use the exact crossing test for sign and
//! nearest-point projection for magnitude. No volume allocation.
import nibe_gpu::geom::predicates::{orient2d_grid,orient3d_grid};
import nibe_gpu::spatial::bvh::{bvh_node_count,bvh_overlap,bvh_overlap_step};
import package::mesh::layout::INVALID;
import package::geom::source::{Surface,SourceTriangle,HIT};
import package::spatial::prepared::{Prepared,PreparedDesc,Nodes,INDEX,FEATURES,prepared_status,PointJob,nearest};
import package::spatial::solid::{Solids,solid_matches};
import package::geom::triangle_frame::point_supported;
import package::geom::contact::{grid_face,face_units,face_axis,planar,lower,upper};
import package::geom::internal::dyadic::{grid_units,grid_point,span_fits};
import package::spatial::internal::orientation::{axis_box,turn};

public const INSIDE = 1u;
public const OUTSIDE = 2u;
public const BOUNDARY = 3u;
public const UNRESOLVED = 4u;
public const STALE = 5u;
public const NOT_SOLID = 6u;
public const BAD_POINT = 7u;
public const RESOURCE = 8u;
public const BUDGET = 9u;

public struct DistanceJob {
    point: vec3f,
    mesh: u32,
    epoch: u32,
    tolerance: f32,
}

/// Only INSIDE, OUTSIDE and BOUNDARY publish a distance and face.
/// tests and visits count the sign walk, across all directions tried.
public struct DistanceHit {
    status: u32,
    epoch: u32,
    distance: f32,
    face: u32,
    crossings: u32,
    axis: u32,
    visits: u32,
    tests: u32,
}

const MISS = 0u;
const CROSS = 1u;
const ON = 2u;
const UNKNOWN = 3u;

// Test the closed triangle for an exact boundary first. For other
// points, perturb the ray in its projection plane by (ε, ε²). A zero
// edge sign becomes the sign of -dy, then dx. Never displace vertices.
fn crossing(t: SourceTriangle, p: vec3f, axis: u32) -> u32 {
    let units = min(face_units(t),grid_units(p));
    let v = grid_face(t,units);
    let x = grid_point(p,units);
    if !v.ok || !x.ok || !span_fits(min(lower(v),x.xyz),max(upper(v),x.xyz)) { return UNKNOWN; }
    let side = orient3d_grid(v.p[0],v.p[1],v.p[2],x.xyz);
    var drop = axis;
    if side == 0i { drop = face_axis(v.p[0],v.p[1],v.p[2]); }
    let facing = turn(v,drop);
    if facing == 0i || facing == side { return MISS; }
    let q = planar(x.xyz,drop);
    for (var i = 0u; i < 3u; i++) {
        let a = planar(v.p[i],drop);
        let b = planar(v.p[(i+1u)%3u],drop);
        var edge = orient2d_grid(a,b,q);
        if edge == 0i && side != 0i {
            edge = select(-1i,1i,b.y < a.y || (b.y == a.y && b.x > a.x));
        }
        if edge != 0i && edge != facing { return MISS; }
    }
    return select(CROSS,ON,side == 0i);
}

fn invalid(status: u32, epoch: u32) -> DistanceHit {
    return DistanceHit(status,epoch,0.0,INVALID,0u,INVALID,0u,0u);
}

// Call only after solid_matches and prepared_status with INDEX.
// Test positive z, x, y in order. A retry can avoid an unsupported
// triangle, but does not widen its frame. A verified boundary is decisive
// even if another candidate could not be resolved on this axis.
fn classify(d: PreparedDesc, triangles: Surface, nodes: Nodes, p: vec3f,
            max_tests: u32, max_visits: u32) -> DistanceHit {
    var r = invalid(UNRESOLVED,d.epoch);
    let n = bvh_node_count(d.tree.count);
    for (var k = 0u; k < 3u; k++) {
        r.axis = (k+2u)%3u;
        r.crossings = 0u;
        var unknown = false;
        var q = bvh_overlap(d.tree,axis_box(p,r.axis));
        var visits = 0u;
        while !q.cursor.done {
            if visits >= 3u*n || q.cursor.index-d.tree.offset >= n {
                return invalid(RESOURCE,d.epoch);
            }
            if r.visits >= max_visits { r.status = BUDGET; return r; }
            r.visits++;
            visits++;
            if !bvh_overlap_step(&q,(*nodes)[q.cursor.index]) { continue; }
            if q.id >= d.capture.faces { return invalid(RESOURCE,d.epoch); }
            if r.tests >= max_tests { r.status = BUDGET; return r; }
            r.tests++;
            let result = crossing((*triangles)[d.capture.base+q.id],p,r.axis);
            if result == ON {
                // The rounded nearest point can tie on a nearby face
                // which does not actually contain this point.
                r.status = BOUNDARY;
                r.face = q.id;
                return r;
            }
            if result == UNKNOWN { unknown = true; }
            if result == CROSS { r.crossings++; }
        }
        if !unknown {
            r.status = select(OUTSIDE,INSIDE,(r.crossings & 1u) != 0u);
            return r;
        }
    }
    return r;
}

public fn signed_distance(surfaces: Prepared, triangles: Surface, nodes: Nodes, solids: Solids,
                          job: DistanceJob, max_tests: u32, max_visits: u32) -> DistanceHit {
    if job.mesh >= arrayLength(surfaces) || job.mesh >= arrayLength(solids) {
        return invalid(RESOURCE,0u);
    }
    let d = (*surfaces)[job.mesh];
    if job.epoch == 0u || job.epoch != d.epoch { return invalid(STALE,d.epoch); }
    if !solid_matches((*solids)[job.mesh],d) { return invalid(NOT_SOLID,d.epoch); }
    if prepared_status(d,job.epoch,INDEX|FEATURES,arrayLength(triangles),arrayLength(nodes)) != HIT {
        return invalid(RESOURCE,d.epoch);
    }
    let mag = bitcast<u32>(job.tolerance) & 0x7fffffffu;
    if !point_supported(job.point) || job.tolerance < 0.0 || mag >= 0x7f800000u
        || (mag != 0u && mag < 0x00800000u) { return invalid(BAD_POINT,d.epoch); }
    let point = PointJob(job.point,job.mesh,bitcast<f32>(0x7f7fffffu),job.epoch);
    let near = nearest(surfaces,triangles,nodes,point,true);
    if near.status != HIT { return invalid(RESOURCE,d.epoch); }
    let dist = sqrt(near.distance_squared);
    if job.tolerance > 0.0 && dist <= job.tolerance {
        return DistanceHit(BOUNDARY,d.epoch,0.0,near.face,0u,INVALID,0u,0u);
    }
    var r = classify(d,triangles,nodes,job.point,max_tests,max_visits);
    if r.status == INSIDE || r.status == OUTSIDE {
        if dist == 0.0 {
            // The rounded distance cannot carry a nonzero sign.
            r.status = UNRESOLVED;
        } else {
            r.face = near.face;
            r.distance = select(dist,-dist,r.status == INSIDE);
        }
    }
    return r;
}
