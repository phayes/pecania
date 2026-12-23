//! Save a surface and project vertices back onto it after editing.
//! Capture the original faces once, before editing. Project all free
//! vertices of each mesh as a unit. One workgroup per mesh, one free
//! ordinary scratch word per lane, distinct storage for every argument.
//! Use the same mesh ordering throughout. Vertex and face bases may
//! differ between the original and the working batch. Both use dense
//! live prefixes. An invalid face below face_count is an error.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::collectives::reduce::{reduce_sum_u32, reduce_max_f32};
import package::mesh::layout::{INVALID, MeshDesc, MeshWords, attribute_rows_fit};
import package::mesh::query::face_corners;
import package::mesh::positions::{
    Positions, ValuesOut, Reports, ReportsOut, Locks, VertexReport, POSITIONS_READY,
    VERTEX_STALE, VERTEX_REFUSED, VERTEX_INCOMPLETE, VERTEX_NO_SCRATCH, positions_ready,
    position_result,
};
import package::mesh::positions::{begin_vertices, vertex_result};
import package::geom::source::{
    SourceTriangle, Surface, source_triangle, HIT, EMPTY, LIMIT, RESOURCE, BAD_INPUT,
};
import package::geom::projection::{Projection, project_point};

public alias SurfaceOut = ptr<storage, array<SourceTriangle>, read_write>;

/// Only HIT and EMPTY authorize a subsequent projection. The stamp
/// belongs to the original mesh at capture time, even after later edits.
public struct SurfaceReport {
    status: u32,
    base: u32,
    faces: u32,
    limit: u32,
    usable: u32,
    source: VertexReport,
}

public alias SurfaceReports = ptr<storage, array<SurfaceReport>, read>;
private alias SurfaceReportsOut = ptr<storage, array<SurfaceReport>, read_write>;

/// Keep each report with its triangle rows until the last projection.
/// Refuse an oversized mesh before reading its first face. Only store
/// rows at the original face base when there is a matching report
/// slot. Consume in a later dispatch.
public fn capture_surface(mesh: MeshWords, m: u32, source: Positions, reports: Reports,
                          limit: u32, original: SurfaceOut, out: SurfaceReportsOut, ctx: WorkgroupContext) {
    var step = begin_vertices(mesh, m, source, reports, arrayLength(source), arrayLength(out));
    let d = step.desc;
    var status = RESOURCE;
    if step.status == POSITIONS_READY {
        if d.face_count > limit {
            status = LIMIT;
            step.status = VERTEX_REFUSED;
        } else if !attribute_rows_fit(d.face_base, d.face_count, arrayLength(original)) {
            step.status = VERTEX_REFUSED;
        }
    }
    var usable = 0u;
    var nonfinite = 0u;
    var failed = 0u;
    if step.status == POSITIONS_READY {
        // Include isolated live vertices. source_triangle independently
        // checks every used coordinate against the tighter numeric range.
        for (var v=ctx.index; v<d.vertex_count; v+=WORKGROUP_SIZE) {
            let bits = bitcast<vec3u>((*source)[d.vertex_base+v].xyz);
            if any((bits & vec3u(0x7f800000u)) == vec3u(0x7f800000u)) {
                nonfinite = 1u;
                break;
            }
        }
        for (var f = ctx.index; f < d.face_count; f += WORKGROUP_SIZE) {
            let ids = face_corners(mesh, d, f);
            var t = SourceTriangle();
            if ids.x != INVALID {
                let rows = d.vertex_base + ids;
                t = source_triangle((*source)[rows.x].xyz, (*source)[rows.y].xyz, (*source)[rows.z].xyz);
            }
            (*original)[d.face_base + f] = t;
            usable += u32(t.kind == HIT);
            failed += u32(t.kind != HIT && t.kind != EMPTY);
        }
    }
    var count = reduce_sum_u32(usable, ctx);
    let invalid = reduce_sum_u32(nonfinite, ctx);
    var stamp = vertex_result(step, failed, ctx);
    // A non-finite isolated vertex is a publication fault. It does
    // not add a failed triangle to the face-based diagnostics.
    if invalid != 0u && stamp.status == POSITIONS_READY {
        stamp = VertexReport(VERTEX_REFUSED,0u,0u,0u,0u,0u);
        count = 0u;
    }
    if stamp.status == POSITIONS_READY {
        status = select(EMPTY, HIT, count != 0u);
    } else if stamp.status == VERTEX_INCOMPLETE {
        status = BAD_INPUT;
    }
    if ctx.index == 0u && m < arrayLength(out) {
        // A scratch shortfall invalidates all reduction results, even
        // if some succeeded after a previous allocation failed.
        let valid = select(count, 0u, stamp.status == VERTEX_NO_SCRATCH);
        (*out)[m] = SurfaceReport(status, d.face_base, d.face_count, limit, valid, stamp);
    }
}

public const PINNED = 6u;
const PENDING = 0x80000000u;

public struct ProjectionReport {
    status: u32,
    faces: u32,
    limit: u32,
    projected: u32,
    max_distance_squared: f32,
    surface_id: u32,
    surface_generation: u32,
    positions: VertexReport,
}

private alias Candidates = ptr<storage, array<Projection>, read_write>;
private alias Results = ptr<storage, array<Projection>, read>;
private alias Progress = ptr<storage, array<ProjectionReport>, read_write>;

/// Compare live slots for this mesh. Recapturing a different source
/// invalidates the face mapping even when the destination is unchanged.
public fn projection_matches(d: MeshDesc, p: VertexReport, original: SurfaceReport, r: ProjectionReport) -> bool {
    return r.status == HIT && (original.status == HIT || (original.status == EMPTY && r.projected == 0u))
        && original.source.status == POSITIONS_READY && original.source.failed == 0u
        && r.surface_id != 0u && r.surface_id == original.source.id
        && r.surface_generation != 0u && r.surface_generation == original.source.generation
        && r.faces == original.faces && r.limit == original.limit
        && positions_ready(d, p) && positions_ready(d, r.positions)
        && p.id == r.positions.id && p.generation == r.positions.generation;
}

/// Check a capture against the number of bound SourceTriangle rows.
public fn surface_status(r: SurfaceReport, length: u32) -> u32 {
    if r.status == BAD_INPUT || r.status == LIMIT { return r.status; }
    if r.source.status != POSITIONS_READY || r.source.id == 0u || r.source.generation == 0u
        || r.source.failed != 0u || r.usable > r.faces
        || r.status != select(EMPTY, HIT, r.usable != 0u) { return RESOURCE; }
    if r.faces > r.limit { return LIMIT; }
    if !attribute_rows_fit(r.base, r.faces, length) { return RESOURCE; }
    return r.status;
}

/// Stage only. A nonzero pin keeps the finite input row. An empty
/// reference works for an empty or fully pinned mesh. Every free vertex
/// requires a hit, including boundary and isolated vertices.
public fn project_vertices(mesh: MeshWords, m: u32, source: Positions, reports: Reports,
                           pins: Locks, original: Surface, surfaces: SurfaceReports,
                           hits: Candidates, state: Progress, ctx: WorkgroupContext) {
    var step = begin_vertices(mesh, m, source, reports, arrayLength(hits), arrayLength(state));
    let d = step.desc;
    var r = SurfaceReport();
    if m < arrayLength(surfaces) { r = (*surfaces)[m]; }
    var status = surface_status(r, arrayLength(original));
    if step.status != POSITIONS_READY {
        status = RESOURCE;
    } else if !attribute_rows_fit(d.vertex_base, d.vertex_count, arrayLength(pins)) {
        status = RESOURCE;
        step.status = VERTEX_REFUSED;
    } else if status != HIT && status != EMPTY {
        step.status = VERTEX_REFUSED;
    }
    var free = 0u;
    var failed = 0u;
    var worst = 0.0;
    if step.status == POSITIONS_READY {
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            let i = d.vertex_base + v;
            let p = (*source)[i].xyz;
            var hit = Projection(p, 0.0, vec3f(), INVALID, PINNED);
            if (*pins)[i] == 0u {
                if status == HIT {
                    hit = project_point(original, r.base, r.faces, r.limit, p);
                } else {
                    hit = Projection(vec3f(), 0.0, vec3f(), INVALID, EMPTY);
                }
                free++;
                failed += u32(hit.status != HIT);
                worst = max(worst, hit.distance_squared);
            } else if any((bitcast<vec3u>(p) & vec3u(0x7f800000u)) == vec3u(0x7f800000u)) {
                // A pin bypasses distance arithmetic but must not publish
                // a non-finite coordinate to the next geometry pass.
                failed++;
                hit = Projection(vec3f(), 0.0, vec3f(), INVALID, BAD_INPUT);
            }
            (*hits)[i] = hit;
        }
    }
    let count = reduce_sum_u32(free, ctx);
    let maximum = reduce_max_f32(worst, ctx);
    let result = vertex_result(step, failed, ctx);
    if result.status == POSITIONS_READY {
        status = HIT;
    } else if result.status == VERTEX_INCOMPLETE && (status != EMPTY || count == 0u) {
        status = BAD_INPUT;
    } else if result.status == VERTEX_NO_SCRATCH {
        status = RESOURCE;
    }
    if ctx.index == 0u && m < arrayLength(state) {
        (*state)[m] = ProjectionReport(PENDING | status, r.faces, r.limit, count, maximum,
                                       r.source.id, r.source.generation, result);
    }
}

/// Publish exactly once, in the dispatch following project_vertices.
/// Keep the working mesh, positions, hit rows and progress unchanged
/// between the two calls. Recheck the source stamp before copying.
public fn publish_projection(mesh: MeshWords, m: u32, source: Positions, reports: Reports,
                             hits: Results, state: Progress, output: ValuesOut, out: ReportsOut,
                             ctx: WorkgroupContext) {
    let step = begin_vertices(mesh, m, source, reports, arrayLength(output), arrayLength(out));
    let d = step.desc;
    var r = ProjectionReport();
    var old = VertexReport();
    if m < arrayLength(state) { r = (*state)[m]; }
    if m < arrayLength(out) { old = (*out)[m]; }
    var status = VERTEX_REFUSED;
    var reason = RESOURCE;
    if r.status == (PENDING | HIT) {
        if step.status == VERTEX_STALE || (step.status == POSITIONS_READY
            && (!positions_ready(d, r.positions) || step.source.id != r.positions.id
                || step.source.generation != r.positions.generation)) {
            status = VERTEX_STALE;
        } else if step.status == POSITIONS_READY && r.projected <= d.vertex_count
            && r.faces <= r.limit && attribute_rows_fit(d.vertex_base, d.vertex_count, arrayLength(hits)) {
            status = POSITIONS_READY;
        }
    } else if r.status >= (PENDING | EMPTY) && r.status <= (PENDING | RESOURCE) {
        reason = r.status & ~PENDING;
        if r.positions.status == VERTEX_INCOMPLETE && r.positions.failed != 0u {
            status = VERTEX_INCOMPLETE;
        } else if r.positions.status == VERTEX_STALE || r.positions.status == VERTEX_NO_SCRATCH {
            status = r.positions.status;
        }
    }
    let failed = select(0u, r.positions.failed, status == VERTEX_INCOMPLETE);
    r.positions = position_result(old, d, status, failed);
    if r.positions.status == POSITIONS_READY {
        reason = HIT;
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            let i = d.vertex_base + v;
            (*output)[i] = vec4f((*hits)[i].point, (*source)[i].w);
        }
    } else {
        r.projected = 0u;
        r.max_distance_squared = 0.0;
        r.surface_id = 0u;
        r.surface_generation = 0u;
    }
    storageBarrier();
    if ctx.index == 0u {
        if m < arrayLength(out) { (*out)[m] = r.positions; }
        if m < arrayLength(state) {
            r.status = reason;
            (*state)[m] = r;
        }
    }
}
