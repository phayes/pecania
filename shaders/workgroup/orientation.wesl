// Check shell normals against the parity of the entire surface.
// The symbolic test point is interior to the face even at large
// translations. See docs/solid_queries.md for the sign construction.
import nibe_gpu::geom::box::Box_3d_f32;
import nibe_gpu::geom::predicates::orient2d_grid;
@if(!bench_narrow)
import nibe_gpu::geom::predicates::orient3d_grid;
@if(bench_narrow)
import super::local_span::orient as orient3d_grid;
import nibe_gpu::spatial::bvh::{bvh_node_count,bvh_overlap,bvh_overlap_step};
import super::contact::{GridFace,compatible,face_axis,face_units,grid_face,planar};
import super::prepared::{PreparedDesc,Nodes};
import super::projection::{Surface,SourceTriangle,HIT};
import super::self_contact::ContactBudget;

public const OUTWARD = 1u;
public const REVERSED = 2u;
public const AMBIGUOUS = 3u;
public const LIMIT = 4u;
public const FAULT = 5u;

public fn axis_box(p: vec3f, axis: u32) -> Box_3d_f32 {
    var upper = p;
    upper[axis] = 1073741824.0;
    return Box_3d_f32(p,upper);
}

public fn turn(a: GridFace, axis: u32) -> i32 {
    return orient2d_grid(planar(a.p[0],axis),planar(a.p[1],axis),planar(a.p[2],axis));
}

// A positive ray from a symbolic interior point of a. Call with
// axis < 3 and a nonzero projected turn of a along that axis.
// 1 above the probe, 0 no crossing, -1 cannot decide.
public fn crosses_probe(a: SourceTriangle, b: SourceTriangle, axis: u32) -> i32 {
    let ua = face_units(a);
    let ub = face_units(b);
    var units_a = min(ua,ub);
    var units_b = units_a;
    // A strictly positive gap from the limiting corner also separates
    // the infinitesimally perturbed probe. Only compare projected
    // coordinates here. Both individual grids still have to be exact.
    let ahead = min(b.a[axis],min(b.b[axis],b.c[axis])) > a.a[axis];
    if ahead {
        units_a[axis] = ua[axis];
        units_b[axis] = ub[axis];
    }
    var probe = grid_face(a,units_a);
    var face = grid_face(b,units_b);
    if ahead {
        for (var j = 0u; j < 3u; j++) {
            probe.p[j][axis] = 0i;
            face.p[j][axis] = 0i;
        }
    }
    if !compatible(probe,face) { return -1i; }
    let sign = turn(face,axis);
    if sign == 0i { return 0i; }
    for (var i = 0u; i < 3u; i++) {
        let x = planar(face.p[i],axis);
        let y = planar(face.p[(i+1u)%3u],axis);
        var edge = 0i;
        for (var j = 0u; j < 3u; j++) {
            edge = orient2d_grid(x,y,planar(probe.p[j],axis));
            if edge != 0i { break; }
        }
        if edge == 0i { return -1i; }
        if edge != sign { return 0i; }
    }
    if ahead { return 1i; }
    for (var i = 0u; i < 3u; i++) {
        let side = orient3d_grid(face.p[0],face.p[1],face.p[2],probe.p[i]);
        if side != 0i { return i32(side != sign); }
    }
    // Coplanar coverage of a distinct face contradicts contact_free.
    return -1i;
}

// Call only after prepared_status(INDEX) and contact_free, with
// a validated source ID and a private per-lane budget.
public fn check_normal(d: PreparedDesc, triangles: Surface, nodes: Nodes, id: u32,
                       budget: ptr<function,ContactBudget>) -> u32 {
    let a = (*triangles)[d.capture.base+id];
    let source = grid_face(a,face_units(a));
    if !source.ok { return AMBIGUOUS; }
    let axis = face_axis(source.p[0],source.p[1],source.p[2]);
    let sign = turn(source,axis);
    var parity = 0u;
    var q = bvh_overlap(d.tree,axis_box(a.a,axis));
    let n = bvh_node_count(d.tree.count);
    var visits = 0u;
    while !q.cursor.done {
        if visits >= 3u*n || q.cursor.index - d.tree.offset >= n { return FAULT; }
        if (*budget).visits == 0u { return LIMIT; }
        (*budget).visits--;
        visits++;
        if !bvh_overlap_step(&q,(*nodes)[q.cursor.index]) { continue; }
        if q.id >= d.capture.faces { return FAULT; }
        if q.id == id { continue; }
        if (*budget).tests == 0u { return LIMIT; }
        (*budget).tests--;
        let b = (*triangles)[d.capture.base+q.id];
        if b.kind != HIT { return FAULT; }
        let crossing = crosses_probe(a,b,axis);
        if crossing < 0i { return AMBIGUOUS; }
        parity ^= u32(crossing);
    }
    return select(REVERSED,OUTWARD,(sign > 0i) == (parity == 0u));
}
