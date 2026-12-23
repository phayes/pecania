//! Even out vertex spacing and check that no triangle collapses or flips over.
//!
//! Each attempt projects unpinned vertices back onto the original surface,
//! even when the step toward their neighbors is zero. Pinned vertices stay
//! fixed. To check how closely the triangles follow the original surface
//! between vertices, use `sampled_trial`.
//!
//! Use one workgroup per mesh and one scratch word per lane. Keep the
//! positions from just after the edits unchanged across all attempts.
//! Write new positions to a separate buffer and use them only if the
//! evaluation reports `ACCEPTED` or `STATIONARY`.
//! See [how to run the motion checks](../../docs/uniform_remeshing.md#evaluate-projected-motion-in-wesl).
import workgroup::context::{WorkgroupContext, WORKGROUP_SIZE};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::{reduce_max_f32, reduce_max_u32, reduce_sum_u32};
import nibe_gpu::collectives::broadcast::broadcast_u32;
import package::mesh::layout::{
    INVALID, MeshWords, MeshDesc, mesh_desc_checked_rows, attribute_rows_fit, vertex_rows_fit,
};
import package::mesh::query::face_corners;
import package::mesh::positions::{Positions, ValuesOut, Locks};
import package::surface::smooth::{stable_tangent, displaced_position};
import package::surface::capture::{SurfaceReports, SurfaceReport, SurfaceOut, surface_status};
import package::geom::source::{Surface, SourceTriangle, source_triangle, HIT};
import package::geom::projection::{project_point, project_relative};
import package::geom::triangle_frame::{point_supported, triangle_frame, orientation_agrees};
import package::remeshing::trial::{Trial, COMPLETE};

public const READY = 1u;
public const CHECK_DISTANCE = 2u;
public const ACCEPTED = 3u;
public const STATIONARY = 4u;
public const NO_TRIAL = 5u;
public const BAD_REFERENCE = 6u;
public const SHORTAGE = 7u;
public const STALE = 8u;
public const UNSAFE = 9u;
public const DEVIATION = 10u;
public const LIMIT = 11u;
public const BAD_TOLERANCE = 12u;

/// Evaluation.changed includes Trial.changed and this attempt's motion bit.
public const MOTION = 8u;

/// 64 bytes per mesh. Distances and displacements use position units.
/// Use only the constructors. The face range belongs to the trial copy.
public struct Evaluation {
    status: u32,
    attempts: u32,
    revision: u32,
    changed: u32,
    source_id: u32,
    generation: u32,
    base: u32,
    faces: u32,
    tolerance: f32,
    limit: u32,
    h: f32,
    factor: f32,
    max_motion: f32,
    to_original: f32,
    from_original: f32,
    blocked: u32,
}

alias Evaluations = ptr<storage, array<Evaluation>, read_write>;

/// Prepare from a completed private trial and a successful, immutable
/// capture of the corresponding original surface. Projection alone
/// constrains vertices. Use sampled_trial to test face interiors too.
public fn projected_trial(t: Trial, original: SurfaceReport) -> Evaluation {
    var r: Evaluation;
    r.status = NO_TRIAL;
    if t.status != COMPLETE { return r; }
    r.status = BAD_REFERENCE;
    if surface_status(original,INVALID) != HIT || original.usable != original.faces {
        return r;
    }
    r.revision = t.revision;
    r.changed = t.changed;
    r.faces = t.faces;
    r.h = t.h;
    r.source_id = original.source.id;
    r.generation = original.source.generation;
    r.status = READY;
    return r;
}

/// Bound both sides of the all-pairs comparison. Refuse before the first
/// projection if either surface exceeds the caller's sampling budget.
public fn sampled_trial(t: Trial, original: SurfaceReport, tolerance: f32, limit: u32) -> Evaluation {
    var r = projected_trial(t,original);
    if r.status != READY { return r; }
    let bits = bitcast<u32>(tolerance);
    if bits < 0x00800000u || bits >= 0x7f800000u {
        r.status = BAD_TOLERANCE;
    } else if r.faces > limit || original.faces > limit {
        r.status = LIMIT;
    } else {
        r.tolerance = tolerance;
        r.limit = limit;
    }
    return r;
}

fn check_capture(r: Evaluation, s: SurfaceReport, count: u32) -> u32 {
    if s.source.id != r.source_id || s.source.generation != r.generation { return STALE; }
    if surface_status(s,count) != HIT || s.usable != s.faces { return BAD_REFERENCE; }
    if r.limit != 0u && s.faces > r.limit { return LIMIT; }
    return 0u;
}

fn store_result(out: Evaluations, m: u32, r: Evaluation, ctx: WorkgroupContext) {
    storageBarrier();
    if ctx.index == 0u { (*out)[m] = r; }
    storageBarrier();
}

fn retry(result: Evaluation, reason: u32) -> Evaluation {
    var r = result;
    if r.blocked != DEVIATION { r.blocked = reason; }
    r.status = select(READY,r.blocked,r.attempts == 3u);
    return r;
}

fn accept(result: Evaluation) -> Evaluation {
    var r = result;
    r.status = ACCEPTED;
    if r.changed == 0u {
        // A shortened step blocked by the guard is not convergence.
        r.status = select(STATIONARY,r.blocked,r.attempts > 1u);
    }
    return r;
}

// Relative coordinates can be tiny even when the mesh is well scaled.
// Avoid flushing a representable distance to zero when squaring it.
fn magnitude(v: vec3f) -> f32 {
    let w = abs(v);
    let largest = max(w.x,max(w.y,w.z));
    if largest == 0.0 { return 0.0; }
    return largest * length(v/largest);
}

fn check_face(mesh: MeshWords, d: MeshDesc, points: Positions, moved: ValuesOut,
              prepared: SurfaceOut, sampled: bool, f: u32) -> bool {
    let v = face_corners(mesh,d,f);
    if any(v >= vec3u(d.vertex_count)) { return false; }
    let ids = d.vertex_base + v;
    let a = (*moved)[ids.x].xyz;
    let b = (*moved)[ids.y].xyz;
    let c = (*moved)[ids.z].xyz;
    let old = triangle_frame((*points)[ids.x].xyz,(*points)[ids.y].xyz,(*points)[ids.z].xyz);
    if !orientation_agrees(old,triangle_frame(a,b,c)) { return false; }
    if sampled {
        let t = source_triangle(a,b,c);
        if t.kind != HIT { return false; }
        (*prepared)[d.face_base+f] = t;
    }
    return true;
}

/// One ordered dispatch per attempt. All lanes, same arguments. Use
/// distinct buffers with capacity for all vertices. Only sampled trials
/// need prepared triangle rows, at the current live face indices.
public fn relax_trial(mesh: MeshWords, m: u32, points: Positions, pins: Locks, original: Surface,
                      reports: SurfaceReports, moved: ValuesOut, prepared: SurfaceOut,
                      out: Evaluations, ctx: WorkgroupContext) {
    if m >= arrayLength(out) { return; }
    var r = (*out)[m];
    if broadcast_u32(r.status,0u,ctx) != READY { return; }
    let checked = mesh_desc_checked_rows(mesh,m);
    let d = checked.desc;
    var s: SurfaceReport;
    var fault = SHORTAGE;
    if checked.ok && m < arrayLength(reports)
        && vertex_rows_fit(d,arrayLength(points)) && vertex_rows_fit(d,arrayLength(moved))
        && vertex_rows_fit(d,arrayLength(pins))
        && (r.limit == 0u || attribute_rows_fit(d.face_base,d.face_count,arrayLength(prepared))) {
        s = (*reports)[m];
        fault = check_capture(r,s,arrayLength(original));
        if d.revision != r.revision || d.face_count != r.faces { fault = STALE; }
    }
    if broadcast_u32(fault,0u,ctx) != 0u {
        r.status = fault;
        store_result(out,m,r,ctx);
        return;
    }
    r.base = d.face_base;
    r.factor = select(0.5,select(0.25,0.0,r.attempts == 2u),r.attempts != 0u);
    r.attempts++;
    var failed = 0u;
    var significant = 0u;
    var peak = 0.0f;
    for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
        let row = d.vertex_base+v;
        let p = (*points)[row];
        var q = p;
        if (*pins)[row] == 0u {
            let motion = stable_tangent(mesh,d,points,pins,v,d.edge_count);
            if !motion.ok {
                // Undefined tangent planes cannot improve with damping.
                failed = 3u;
            } else {
                let candidate = displaced_position(p,motion,r.factor);
                if !point_supported(candidate.xyz) {
                    failed = max(failed,1u);
                } else {
                    let hit = project_point(original,s.base,s.faces,s.limit,candidate.xyz);
                    if hit.status != HIT {
                        failed = max(failed,2u);
                    } else if !point_supported(hit.point) {
                        failed = max(failed,1u);
                    } else {
                        q = vec4f(hit.point,p.w);
                        let delta = q.xyz-p.xyz;
                        let distance = magnitude(delta);
                        peak = max(peak,distance);
                        // Only discount re-projection noise. A directed
                        // step of one ulp can still be large relative to h.
                        let noise = max(abs(p.xyz),abs(q.xyz)) / 8388608.0;
                        let quiet = 1e-6 * r.h;
                        let intended = magnitude(r.factor * motion.delta);
                        if distance > quiet && (intended > quiet || any(abs(delta) > noise)) {
                            significant = MOTION;
                        }
                    }
                }
            }
        }
        (*moved)[row] = q;
    }
    storageBarrier();
    for (var f = ctx.index; f < d.face_count; f += WORKGROUP_SIZE) {
        if !check_face(mesh,d,points,moved,prepared,r.limit != 0u,f) { failed = max(failed,1u); }
    }
    let refused = reduce_max_u32(failed,ctx);
    r.changed = (r.changed & ~MOTION) | reduce_max_u32(significant,ctx);
    r.max_motion = reduce_max_f32(peak,ctx);
    let missing = scratch_max_missing(ctx);
    if missing != 0u {
        r.status = SHORTAGE;
    } else if refused == 3u {
        r.status = UNSAFE;
    } else if refused == 2u {
        r.status = BAD_REFERENCE;
    } else if refused != 0u {
        r = retry(r,UNSAFE);
    } else if r.limit != 0u {
        r.status = CHECK_DISTANCE;
    } else {
        r = accept(r);
    }
    store_result(out,m,r,ctx);
}

fn sample_point(source: SourceTriangle, origin: vec3f, index: u32) -> vec3f {
    var t = source;
    t.a -= origin;
    t.b -= origin;
    t.c -= origin;
    switch index {
        case 0u: { return t.a; }
        case 1u: { return t.b; }
        case 2u: { return t.c; }
        case 3u: { return (t.a+t.b)*0.5; }
        case 4u: { return (t.b+t.c)*0.5; }
        case 5u: { return (t.c+t.a)*0.5; }
        default: {
            let center = t.a + ((t.b-t.a)+(t.c-t.a))/3.0;
            return clamp(center,min(t.a,min(t.b,t.c)),max(t.a,max(t.b,t.c)));
        }
    }
}

// Distribute samples across lanes. Leave room in u32 for the stride.
fn sampled_distance(a: Surface, base: u32, count: u32, b: Surface, other: u32,
             n: u32, limit: u32, lane: u32) -> f32 {
    if n > limit || count > 0x1fffffffu { return -1.0; }
    var worst = 0.0f;
    for (var i = lane; i < 7u*count; i += WORKGROUP_SIZE) {
        let t = (*a)[base+i/7u];
        if t.kind != HIT { return -1.0; }
        // Measure each candidate in its own frame. Minimize linear
        // distances so squared underflow cannot tie distinct sheets.
        var nearest = bitcast<f32>(0x7f7fffffu);
        for (var j = 0u; j < n; j++) {
            let face = (*b)[other+j];
            if face.kind != HIT { return -1.0; }
            // An unchanged triangle has zero error, even if its centroid
            // cannot be represented exactly in either coordinate frame.
            if all(t.a == face.a) && all(t.b == face.b) && all(t.c == face.c) {
                nearest = 0.0;
                continue;
            }
            let p = sample_point(t,face.a,i%7u);
            let hit = project_relative(face,p);
            if hit.status != HIT { return -1.0; }
            nearest = min(nearest,magnitude(p-hit.point));
        }
        worst = max(worst,nearest);
    }
    return worst;
}

/// Follow every sampled relax_trial with this dispatch. The original
/// and trial ranges can have different bases and numbers of faces.
public fn assess_trial(m: u32, original: Surface, reports: SurfaceReports, prepared: Surface,
                       out: Evaluations, ctx: WorkgroupContext) {
    if m >= arrayLength(out) { return; }
    var r = (*out)[m];
    if broadcast_u32(r.status,0u,ctx) != CHECK_DISTANCE { return; }
    var s: SurfaceReport;
    var fault = SHORTAGE;
    if m < arrayLength(reports) && attribute_rows_fit(r.base,r.faces,arrayLength(prepared)) {
        s = (*reports)[m];
        fault = check_capture(r,s,arrayLength(original));
    }
    if broadcast_u32(fault,0u,ctx) != 0u {
        r.status = fault;
        store_result(out,m,r,ctx);
        return;
    }
    let a = sampled_distance(prepared,r.base,r.faces,original,s.base,s.faces,r.limit,ctx.index);
    let b = sampled_distance(original,s.base,s.faces,prepared,r.base,r.faces,r.limit,ctx.index);
    let failed = reduce_sum_u32(u32(a < 0.0 || b < 0.0),ctx);
    r.to_original = reduce_max_f32(max(0.0,a),ctx);
    r.from_original = reduce_max_f32(max(0.0,b),ctx);
    let missing = scratch_max_missing(ctx);
    if missing != 0u {
        r.status = SHORTAGE;
    } else if failed != 0u {
        r.status = BAD_REFERENCE;
    } else if max(r.to_original,r.from_original) > r.tolerance {
        r = retry(r,DEVIATION);
    } else {
        r = accept(r);
    }
    store_result(out,m,r,ctx);
}
