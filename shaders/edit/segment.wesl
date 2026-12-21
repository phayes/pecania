//! Insert a straight segment between existing vertices in a valid planar
//! triangulation. See [segment recovery](../../docs/segment_recovery.md) for the descent argument.
import nibe_gpu::geom::predicates::orient2d_grid;
import nibe_gpu::math::integer::wide::{
    I64, i64_from_i32, sign_i64,
    mul_wide_i64, sub_i128, add_i128, sign_i128,
};
import package::geom::grid::{grid_span_ok, strictly_between_grid, area2_grid};
import package::mesh::layout::{MeshWords, MeshDesc, INVALID, attribute_rows_fit, vertex_edge, edge_vertices, edge_faces};
import package::mesh::quad::{quad_of, JOIN_NO, edge_joined};
@if(!mesh_read_only)
import package::mesh::quad::flip_quad;
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::collectives::broadcast::broadcast_u32;

/// Strict interior intersection. Touches and collinear overlaps are
/// excluded. All points must lie on the same bounded grid.
public fn crosses_grid(s: vec2i, t: vec2i, a: vec2i, b: vec2i) -> bool {
    if !grid_span_ok(s, t, a, b) { return false; }
    return orient2d_grid(s, t, a) * orient2d_grid(s, t, b) == -1
        && orient2d_grid(a, b, s) * orient2d_grid(a, b, t) == -1;
}

fn lift(s: vec2i, t: vec2i, p: vec2i) -> I64 {
    let h = area2_grid(s, t, p);
    if sign_i64(h) < 0 { return i64_from_i32(0); }
    return h;
}

/// For a crossed edge a-b in triangles abc, bad, is replacing it by
/// c-d a strict descent? Test the lifted determinant expanded down its
/// height column. A span L <= 2^31 - 1 bounds each term by L^4 and
/// the sum of absolute values by 4 L^4 < 2^126.
public fn recovery_flip_grid(
    s: vec2i, t: vec2i, a: vec2i, b: vec2i, c: vec2i, d: vec2i,
) -> bool {
    if !grid_span_ok(s,t,min(min(a,b),min(c,d)),max(max(a,b),max(c,d)))
        || !crosses_grid(s,t,a,b) { return false; }
    let abc = area2_grid(a,b,c);
    let abd = area2_grid(a,b,d);
    let acd = area2_grid(a,c,d);
    let bcd = area2_grid(b,c,d);
    let winding = sign_i64(abc);
    if winding == 0 || sign_i64(abd) != -winding
        || sign_i64(acd) != -winding || sign_i64(bcd) != winding { return false; }
    let left = sub_i128(mul_wide_i64(lift(s,t,a), bcd), mul_wide_i64(lift(s,t,b), acd));
    let right = sub_i128(mul_wide_i64(lift(s,t,c), abd), mul_wide_i64(lift(s,t,d), abc));
    return sign_i128(add_i128(left, right)) == winding;
}

public const SEGMENT_OK = 0u;
public const SEGMENT_MORE = 1u;
public const SEGMENT_TARGET = 2u;
public const SEGMENT_BINDINGS = 3u;
public const SEGMENT_SPAN = 4u;
public const SEGMENT_THROUGH_VERTEX = 5u;
public const SEGMENT_BOUNDARY = 6u;
public const SEGMENT_LOCKED = 7u;
public const SEGMENT_OUTSIDE = 8u;
public const SEGMENT_INVALID = 9u;

public struct SegmentResult {
    status: u32,
    /// The recovered edge ID, valid only on success.
    edge: u32,
    /// Committed changes, even when more work is needed.
    flips: u32,
}

/// One per workgroup. Initialized on every attempt.
public struct SegmentState {
    min_x: atomic<i32>,
    min_y: atomic<i32>,
    max_x: atomic<i32>,
    max_y: atomic<i32>,
    fault: atomic<u32>,
    found: atomic<u32>,
    crossed: atomic<u32>,
    candidate: atomic<u32>,
}

/// One segment per mesh at a time. Requires valid topology and an
/// embedded planar mesh with distinct grid positions. The only attributes
/// attached to connectivity here are protected edge labels. Zero is free.
/// Preserve a matching label and refuse a conflicting label. A caller
/// with other transfer rules can use the predicates and flip_quad directly.
///
/// All lanes supply the same values, except ctx. A budget bounds work.
/// Retry SEGMENT_MORE with the same request. Publish a revision whenever
/// flips != 0, invalidate face data and track label changes separately.
@if(!mesh_read_only)
public fn recover_segment_grid(
    mesh: MeshWords, desc: MeshDesc,
    points: ptr<storage, array<vec2i>, read>,
    labels: ptr<storage, array<u32>, read_write>,
    ends: vec2u, label: u32, budget: u32,
    state: ptr<workgroup, SegmentState>, ctx: WorkgroupContext,
) -> SegmentResult {
    var reason = SEGMENT_OK;
    if any(ends >= vec2(desc.vertex_count)) || ends.x == ends.y || label == 0u {
        reason = SEGMENT_TARGET;
    } else if !attribute_rows_fit(desc.vertex_base, desc.vertex_count, arrayLength(points))
        || !attribute_rows_fit(desc.edge_base, desc.edge_count, arrayLength(labels)) {
        reason = SEGMENT_BINDINGS;
    } else if vertex_edge(mesh, desc, ends.x) == INVALID || vertex_edge(mesh, desc, ends.y) == INVALID {
        reason = SEGMENT_TARGET;
    }
    let refuse = broadcast_u32(reason, 0u, ctx);
    if refuse != 0u { return SegmentResult(refuse, INVALID, 0u); }
    let s = (*points)[desc.vertex_base + ends.x];
    let t = (*points)[desc.vertex_base + ends.y];
    if ctx.index == 0u {
        atomicStore(&(*state).fault, select(INVALID, SEGMENT_TARGET, all(s == t)));
        atomicStore(&(*state).min_x, s.x);
        atomicStore(&(*state).min_y, s.y);
        atomicStore(&(*state).max_x, s.x);
        atomicStore(&(*state).max_y, s.y);
    }
    workgroupBarrier();
    for (var v = ctx.index; v < desc.vertex_count; v += WORKGROUP_SIZE) {
        let p = (*points)[desc.vertex_base + v];
        atomicMin(&(*state).min_x, p.x);
        atomicMin(&(*state).min_y, p.y);
        atomicMax(&(*state).max_x, p.x);
        atomicMax(&(*state).max_y, p.y);
        if v != ends.x && v != ends.y && (all(p == s) || all(p == t) || strictly_between_grid(s,t,p)) {
            atomicMin(&(*state).fault, SEGMENT_THROUGH_VERTEX);
        }
    }
    workgroupBarrier();
    let lo = vec2(atomicLoad(&(*state).min_x), atomicLoad(&(*state).min_y));
    let hi = vec2(atomicLoad(&(*state).max_x), atomicLoad(&(*state).max_y));
    let fault = broadcast_u32(select(SEGMENT_SPAN, atomicLoad(&(*state).fault), grid_span_ok(s,t,lo,hi)), 0u, ctx);
    if fault != INVALID { return SegmentResult(fault, INVALID, 0u); }

    var done = 0u;
    var result = SEGMENT_MORE;
    let limit = broadcast_u32(budget, 0u, ctx);
    loop {
        if ctx.index == 0u {
            atomicStore(&(*state).candidate, INVALID);
            atomicStore(&(*state).found, INVALID);
            atomicStore(&(*state).crossed, 0u);
            atomicStore(&(*state).fault, INVALID);
        }
        workgroupBarrier();
        for (var e = ctx.index; e < desc.edge_count; e += WORKGROUP_SIZE) {
            let pair = edge_vertices(mesh, desc, e);
            if all(pair == ends) || all(pair == ends.yx) {
                atomicStore(&(*state).found, e);
                let old = (*labels)[desc.edge_base + e];
                if old != 0u && old != label { atomicMin(&(*state).fault, SEGMENT_LOCKED); }
                continue;
            }
            let a = (*points)[desc.vertex_base + pair.x];
            let b = (*points)[desc.vertex_base + pair.y];
            if !crosses_grid(s,t,a,b) { continue; }
            atomicStore(&(*state).crossed, 1u);
            if any(edge_faces(mesh, desc, e) == vec2(INVALID)) {
                atomicMin(&(*state).fault, SEGMENT_BOUNDARY);
            } else if (*labels)[desc.edge_base + e] != 0u {
                atomicMin(&(*state).fault, SEGMENT_LOCKED);
            } else {
                let q = quad_of(mesh, desc, e);
                if !q.ok {
                    atomicMin(&(*state).fault, SEGMENT_INVALID);
                } else if recovery_flip_grid(s,t,a,b,
                    (*points)[desc.vertex_base + q.c], (*points)[desc.vertex_base + q.d]) {
                    atomicMin(&(*state).candidate, e);
                }
            }
        }
        storageBarrier();
        workgroupBarrier();
        // Finish the read-only scan before changing connectivity. Serial
        // commit avoids conflicts and selects the same edge at every width.
        var status = SEGMENT_MORE;
        if ctx.index == 0u {
            let found = atomicLoad(&(*state).found);
            let best = atomicLoad(&(*state).candidate);
            let failure = atomicLoad(&(*state).fault);
            if failure != INVALID {
                status = failure;
            } else if found != INVALID {
                (*labels)[desc.edge_base + found] = label;
                status = SEGMENT_OK;
            } else if atomicLoad(&(*state).crossed) == 0u {
                status = SEGMENT_OUTSIDE;
            } else if best == INVALID {
                status = SEGMENT_INVALID;
            } else if done < limit {
                let q = quad_of(mesh, desc, best);
                if !q.ok || edge_joined(mesh, desc, q, desc.edge_count) != JOIN_NO {
                    status = SEGMENT_INVALID;
                } else {
                    // The guards above establish the preconditions. The
                    // flip commits unconditionally and returns a delta.
                    _ = flip_quad(mesh, desc, q);
                }
            }
        }
        storageBarrier();
        result = broadcast_u32(status, 0u, ctx);
        if result != SEGMENT_MORE || done == limit {
            break;
        }
        done += 1u;
    }
    let edge = select(INVALID, atomicLoad(&(*state).found), result == SEGMENT_OK);
    workgroupBarrier();
    return SegmentResult(result, edge, done);
}
