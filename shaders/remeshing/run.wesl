//! Coordinate edge edits and vertex motion toward a target edge length per mesh.
//!
//! Set a round limit for each mesh. Meshes stop independently. Save the
//! starting mesh and each accepted round to the output buffers before
//! continuing. Even a rejected round can change the working copy, so read
//! results only from the output buffers. Check the final report with
//! `remeshing_matches` before using them.
//!
//! Give each mesh one workgroup and exclusive, nonoverlapping buffer ranges.
//! Reuse the same buffers and bind each at full capacity. Use separate
//! storage for the input, working copy and output. Run each collective in
//! its own dispatch with all lanes participating and one scratch word per lane.
//! Follow the [dispatch order](../../docs/uniform_remeshing.md#drive-the-rounds-in-wesl)
//! and see the `remesh_*` kernels for binding layouts.
import workgroup::context::{WorkgroupContext, WORKGROUP_SIZE};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::{reduce_min_f32, reduce_max_f32, reduce_sum_f32, reduce_sum_u32};
import package::mesh::layout::{
    INVALID, MeshDesc, MeshWords, mesh_desc_checked_rows, edge_vertices, edge_rows_fit, vertex_rows_fit, face_rows_fit,
};
@if(!mesh_read_only)
import package::mesh::layout::{set_mesh_growth, set_mesh_shrink};
import package::mesh::query::face_corners;
import package::geom::triangle_frame::triangle_frame;
import package::mesh::positions::{
    Positions, ValuesOut, Locks, VertexReport, positions_ready, position_result, POSITIONS_READY, VERTEX_STALE,
    VERTEX_REFUSED, VERTEX_EXHAUSTED,
};
import package::surface::capture::{SurfaceReport, surface_status};
import package::geom::source::HIT;
import package::topology::validate::{ValidationReport, VALIDATION_OK, VALIDATION_SCRATCH, FAULT_KINDS};
import package::remeshing::select::{split_long, quality, valid_geometry};
import package::remeshing::trial::{
    Trial, topology_trial, prepare_trial, READY, COMPLETE, SPLIT, COLLAPSE, FLIP, NEED_CAPACITY as SPLIT_SHORT,
    STALE as TRIAL_STALE, SHORTAGE, EXHAUSTED as TRIAL_EXHAUSTED,
};
import package::remeshing::motion::{
    Evaluation, sampled_trial, projected_trial, ACCEPTED, STATIONARY as QUIET, UNSAFE as REVERSED, DEVIATION as TOO_FAR,
    LIMIT as TOO_LARGE, BAD_REFERENCE as NO_SURFACE, STALE as MOTION_STALE,
    SHORTAGE as NO_SCRATCH, MOTION,
};

private const STARTING = 1u;
public const ACTIVE = 2u;
private const SAVE_INITIAL = 3u;
private const SAVE = 4u;

/// Terminal stops. BUDGET through LIMIT keep the last accepted snapshot.
public const BUDGET = 5u;
public const STATIONARY = 6u;
public const NEED_CAPACITY = 7u;
public const UNSAFE = 8u;
public const DEVIATION = 9u;
public const LIMIT = 10u;
public const BAD_INPUT = 11u;
public const BAD_REFERENCE = 12u;
public const STALE = 13u;
public const RESOURCE = 14u;
public const EXHAUSTED = 15u;

public struct Request {
    h: f32,
    budget: u32,
    /// Zero disables sampling.
    tolerance: f32,
    limit: u32,
}

public struct Job {
    status: u32,
    after_save: u32,
    revision: u32,
    next_id: u32,
    request: Request,
    rounds: u32,
    splits: u32,
    collapses: u32,
    flips: u32,
    max_motion: f32,
    to_original: f32,
    from_original: f32,
}

public struct RemeshingQuality {
    short_edges: u32,
    long_edges: u32,
    protected_violations: u32,
    min_length: f32,
    mean_length: f32,
    max_length: f32,
    min_quality: f32,
}

public struct RemeshingReport {
    status: u32,
    vertices: u32,
    edges: u32,
    faces: u32,
    rounds: u32,
    splits: u32,
    collapses: u32,
    flips: u32,
    max_motion: f32,
    to_original: f32,
    from_original: f32,
    geometry: RemeshingQuality,
    positions: VertexReport,
}

private fn remeshed(status: u32) -> bool {
    return status >= BUDGET && status <= LIMIT;
}

/// Compare the current output descriptor and live position slot.
public fn remeshing_matches(d: MeshDesc, p: VertexReport, r: RemeshingReport) -> bool {
    return remeshed(r.status) && positions_ready(d,p) && positions_ready(d,r.positions)
        && p.id == r.positions.id && p.generation == r.positions.generation
        && d.vertex_count == r.vertices && d.edge_count == r.edges && d.face_count == r.faces;
}

/// Supply a fresh strict validation of the current mesh, the original
/// capture and the greatest previous revision in the output's own scope.
public fn start_remeshing(d: MeshDesc, p: VertexReport, check: ValidationReport,
                          surface: SurfaceReport, request: Request, previous: u32) -> Job {
    var j: Job;
    j.request = request;
    j.next_id = d.vertex_count;
    j.revision = min(previous,INVALID-1u) + 1u;
    j.status = STARTING;
    let bits = bitcast<u32>(request.tolerance);
    if previous == INVALID {
        j.status = EXHAUSTED;
    } else if check.status == VALIDATION_SCRATCH {
        j.status = RESOURCE;
    } else if check.status != VALIDATION_OK || check.checked != FAULT_KINDS
        || d.face_count == 0u || split_long(request.h).kind == 0u || request.budget > 65535u
        || (bits != 0u && (bits < 0x00800000u || bits >= 0x7f800000u)) {
        j.status = BAD_INPUT;
    } else if !positions_ready(d,p) {
        j.status = STALE;
    } else if surface_status(surface,INVALID) != HIT || surface.usable != surface.faces {
        j.status = BAD_REFERENCE;
    }
    return j;
}

alias Jobs = ptr<storage, array<Job>, read_write>;
alias Tags = ptr<storage, array<u32>, read_write>;
alias Trials = ptr<storage, array<Trial>, read_write>;

/// Initialize the private positions and mesh-local IDs.
public fn seed_vertices(mesh: MeshWords, m: u32, source: Positions, points: ValuesOut,
                        ids: Tags, jobs: Jobs, ctx: WorkgroupContext) {
    if m >= arrayLength(jobs) { return; }
    let d = mesh_desc_checked_rows(mesh,m).desc;
    let fits = vertex_rows_fit(d,arrayLength(source)) && vertex_rows_fit(d,arrayLength(points))
        && vertex_rows_fit(d,arrayLength(ids));
    if (*jobs)[m].status == STARTING && fits {
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            let row = d.vertex_base+v;
            (*points)[row] = (*source)[row];
            (*ids)[row] = v;
        }
    }
    storageBarrier();
    if ctx.index == 0u && !fits && (*jobs)[m].status == STARTING { (*jobs)[m].status = RESOURCE; }
}

/// Copy live marks before the first trial or when saving a snapshot.
public fn copy_constraints(mesh: MeshWords, m: u32, pins: Locks, segments: Locks, charts: Locks,
                           out_pins: Tags, out_segments: Tags, out_charts: Tags,
                           jobs: Jobs, ctx: WorkgroupContext) {
    if m >= arrayLength(jobs) { return; }
    // Rebind once to seed the working arrays, then for each save.
    let d = mesh_desc_checked_rows(mesh,m).desc;
    let status = (*jobs)[m].status;
    let copy = status == STARTING || status == SAVE_INITIAL || status == SAVE;
    let fits = vertex_rows_fit(d,min(arrayLength(pins),arrayLength(out_pins)))
        && edge_rows_fit(d,min(arrayLength(segments),arrayLength(out_segments)))
        && face_rows_fit(d,min(arrayLength(charts),arrayLength(out_charts)));
    if copy && fits {
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            (*out_pins)[d.vertex_base+v] = (*pins)[d.vertex_base+v];
        }
        for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
            (*out_segments)[d.edge_base+e] = (*segments)[d.edge_base+e];
        }
        for (var f = ctx.index; f < d.face_count; f += WORKGROUP_SIZE) {
            (*out_charts)[d.face_base+f] = (*charts)[d.face_base+f];
        }
    }
    storageBarrier();
    if ctx.index == 0u && copy && !fits { (*jobs)[m].status = RESOURCE; }
}

/// Prepare a fresh trial. On the first call also validate geometry and
/// request a save of the initial mesh with its derived locks.
public fn prepare_round(mesh: MeshWords, m: u32, points: Positions, ids: Locks, pins: Tags,
                        segments: Tags, charts: Locks, jobs: Jobs, trials: Trials, ctx: WorkgroupContext) {
    if m >= arrayLength(trials) { return; }
    if m >= arrayLength(jobs) {
        if ctx.index == 0u { (*trials)[m] = Trial(); }
        return;
    }
    let j = (*jobs)[m];
    let initial = j.status == STARTING;
    let checked = mesh_desc_checked_rows(mesh,m);
    let d = checked.desc;
    let fits = checked.ok && vertex_rows_fit(d,arrayLength(points)) && vertex_rows_fit(d,arrayLength(ids));
    let bad = reduce_sum_u32(u32(initial && fits && !valid_geometry(mesh,d,points,ids,ctx.index)),ctx);
    let missing = scratch_max_missing(ctx);
    if ctx.index == 0u {
        // Inactive meshes must not replay the previous trial.
        (*trials)[m] = Trial();
        if (initial && fits && bad == 0u && missing == 0u) || j.status == ACTIVE {
            (*trials)[m] = topology_trial(j.request.h,j.revision,j.next_id);
        }
    }
    storageBarrier();
    prepare_trial(mesh,m,ids,pins,segments,charts,trials,ctx);
    storageBarrier();
    if ctx.index == 0u && initial {
        if (*trials)[m].status == READY {
            (*jobs)[m].status = SAVE_INITIAL;
            (*jobs)[m].after_save = select(ACTIVE,BUDGET,j.request.budget == 0u);
            // WESL hosts can mix budgets in a single dispatch. A copy-only
            // mesh still derives its initial locks but must skip selection.
            if j.request.budget == 0u { (*trials)[m] = Trial(); }
        } else {
            (*jobs)[m].status = select(BAD_INPUT,RESOURCE,!fits || missing != 0u || (*trials)[m].status == SHORTAGE);
        }
    }
}

/// Begin the motion attempts after the last topology dispatch.
public fn begin_motion(j: Job, t: Trial, surface: SurfaceReport) -> Evaluation {
    if j.status != ACTIVE { return Evaluation(); }
    if j.request.tolerance == 0.0 { return projected_trial(t,surface); }
    return sampled_trial(t,surface,j.request.tolerance,j.request.limit);
}

/// One lane per mesh, once after all attempts. On a normal refusal
/// only the stop reason changes. The working copy may already differ.
public fn decide_round(previous: Job, t: Trial, r: Evaluation) -> Job {
    var j = previous;
    if j.status != ACTIVE { return j; }
    if t.status != COMPLETE {
        j.status = BAD_INPUT;
        if t.status == SPLIT_SHORT { j.status = NEED_CAPACITY; }
        if t.status == TRIAL_STALE { j.status = STALE; }
        if t.status == SHORTAGE { j.status = RESOURCE; }
        if t.status == TRIAL_EXHAUSTED { j.status = EXHAUSTED; }
    } else if r.status == NO_SURFACE {
        j.status = BAD_REFERENCE;
    } else if r.status == NO_SCRATCH {
        j.status = RESOURCE;
    } else if r.status == MOTION_STALE || r.revision != t.revision
        || r.faces != t.faces || r.h != j.request.h || (r.changed & ~MOTION) != t.changed {
        j.status = STALE;
    } else if r.status == REVERSED {
        j.status = UNSAFE;
    } else if r.status == TOO_FAR {
        j.status = DEVIATION;
    } else if r.status == TOO_LARGE {
        j.status = LIMIT;
    } else if r.status == ACCEPTED || r.status == QUIET {
        j.revision = t.revision;
        j.next_id = t.next_id;
        j.rounds++;
        j.splits += u32((t.changed & SPLIT) != 0u);
        j.collapses += u32((t.changed & COLLAPSE) != 0u);
        j.flips += u32((t.changed & FLIP) != 0u);
        j.max_motion = r.max_motion;
        j.to_original = r.to_original;
        j.from_original = r.from_original;
        j.status = SAVE;
        j.after_save = select(ACTIVE,BUDGET,j.rounds >= j.request.budget);
        if r.status == QUIET { j.after_save = STATIONARY; }
    } else {
        j.status = BAD_INPUT;
    }
    return j;
}

/// Save the working topology, positions and IDs after copy_constraints.
@if(!mesh_read_only)
public fn save_round(mesh: MeshWords, m: u32, output: MeshWords, points: ValuesOut,
                     moved: Positions, published: ValuesOut, ids: Locks, origins: Tags,
                     jobs: Jobs, ctx: WorkgroupContext) {
    if m >= arrayLength(jobs) { return; }
    // Both packed buffers came from the same allocation layout.
    // A failed trial never reaches the copy. After the first save,
    // promote the projected points to the next round's input as well.
    let j = (*jobs)[m];
    let saving = j.status == SAVE_INITIAL || j.status == SAVE;
    let checked = mesh_desc_checked_rows(mesh,m);
    let d = checked.desc;
    let old = mesh_desc_checked_rows(output,m);
    let a = old.desc;
    let compatible = d.ve == a.ve && d.ev == a.ev && d.ef == a.ef && d.fe == a.fe
        && d.vertex_base == a.vertex_base && d.edge_base == a.edge_base && d.face_base == a.face_base
        && d.vertex_capacity == a.vertex_capacity && d.edge_capacity == a.edge_capacity
        && d.face_capacity == a.face_capacity;
    let fits = checked.ok && old.ok && compatible && d.revision == j.revision
        && vertex_rows_fit(d,min(arrayLength(points),arrayLength(ids)))
        && vertex_rows_fit(d,min(arrayLength(published),arrayLength(origins)))
        && vertex_rows_fit(d,arrayLength(moved));
    if saving && fits {
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            let row = d.vertex_base+v;
            if j.status == SAVE { (*points)[row] = (*moved)[row]; }
            (*published)[row] = (*points)[row];
            (*origins)[row] = (*ids)[row];
            (*output)[d.ve+v] = (*mesh)[d.ve+v];
        }
        for (var i = ctx.index; i < 2u*d.edge_count; i += WORKGROUP_SIZE) {
            (*output)[d.ev+i] = (*mesh)[d.ev+i];
            (*output)[d.ef+i] = (*mesh)[d.ef+i];
        }
        for (var i = ctx.index; i < 3u*d.face_count; i += WORKGROUP_SIZE) {
            (*output)[d.fe+i] = (*mesh)[d.fe+i];
        }
    }
    storageBarrier();
    if ctx.index == 0u && saving {
        if !fits {
            (*jobs)[m].status = RESOURCE;
            return;
        }
        let counts = vec3u(d.vertex_count,d.edge_count,d.face_count);
        if d.vertex_count < old.desc.vertex_count {
            set_mesh_shrink(output,m,counts,j.revision);
        } else {
            set_mesh_growth(output,m,counts,j.revision);
        }
        let saved = mesh_desc_checked_rows(output,m).desc;
        let complete = saved.revision == j.revision
            && all(vec3u(saved.vertex_count,saved.edge_count,saved.face_count) == counts);
        (*jobs)[m].status = select(RESOURCE,j.after_save,complete);
    }
}

// Measure only the final snapshot, including oversize protected edges.
// Use the same squared thresholds and scaled frames as the selector.
fn measure(mesh: MeshWords, d: MeshDesc, points: Positions, segments: Locks,
           h: f32, ready: bool, ctx: WorkgroupContext) -> RemeshingQuality {
    var short_count = 0u;
    var long_count = 0u;
    var fixed_count = 0u;
    var low = 1e30f;
    var sum = 0.0f;
    var high = 0.0f;
    var worst = 1.0f;
    let step = split_long(h);
    if ready {
        for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
            let ends = d.vertex_base + edge_vertices(mesh,d,e);
            let delta = (*points)[ends.x].xyz - (*points)[ends.y].xyz;
            let l2 = dot(delta,delta);
            let value = sqrt(l2);
            low = min(low,value);
            high = max(high,value);
            sum += value;
            let small = l2 < step.low_squared;
            let large = l2 > step.high_squared;
            short_count += u32(small);
            long_count += u32(large);
            fixed_count += u32((small || large) && (*segments)[d.edge_base+e] != 0u);
        }
        for (var f = ctx.index; f < d.face_count; f += WORKGROUP_SIZE) {
            let rows = d.vertex_base + face_corners(mesh,d,f);
            let frame = triangle_frame((*points)[rows.x].xyz,(*points)[rows.y].xyz,(*points)[rows.z].xyz);
            if frame.unit == 0.0 { worst = 0.0; }
            else { worst = min(worst,quality(frame)); }
        }
    }
    var q: RemeshingQuality;
    q.short_edges = reduce_sum_u32(short_count,ctx);
    q.long_edges = reduce_sum_u32(long_count,ctx);
    q.protected_violations = reduce_sum_u32(fixed_count,ctx);
    q.min_length = reduce_min_f32(low,ctx);
    q.max_length = reduce_max_f32(high,ctx);
    let mean = reduce_sum_f32(sum,ctx) / f32(max(d.edge_count,1u));
    q.mean_length = min(q.max_length,max(q.min_length,mean));
    q.min_quality = reduce_min_f32(worst,ctx);
    return q;
}

/// Collective on the output after all saves. The position slot retains
/// its own identity and generation even if the pass is run again.
/// Synchronize storage before letting lane zero replace the old slot.
public fn finish_remeshing(mesh: MeshWords, m: u32, points: Positions, segments: Locks,
                           j: Job, old: VertexReport, ctx: WorkgroupContext) -> RemeshingReport {
    let checked = mesh_desc_checked_rows(mesh,m);
    let d = checked.desc;
    var stop = j.status;
    if !checked.ok || stop < BUDGET || stop > EXHAUSTED || d.revision != j.revision
        || !vertex_rows_fit(d,arrayLength(points)) || !edge_rows_fit(d,arrayLength(segments)) {
        stop = RESOURCE;
    }
    if old.id == 0u { stop = BAD_INPUT; }
    let q = measure(mesh,d,points,segments,j.request.h,remeshed(stop),ctx);
    let missing = scratch_max_missing(ctx);
    if missing != 0u { stop = RESOURCE; }
    if remeshed(stop) && (q.min_quality == 0.0 || q.min_length == 0.0) { stop = BAD_INPUT; }
    var status = select(VERTEX_REFUSED,VERTEX_STALE,stop == STALE);
    if remeshed(stop) { status = POSITIONS_READY; }
    let p = position_result(old,d,status,0u);
    if p.status == VERTEX_EXHAUSTED { stop = EXHAUSTED; }
    // A late failure (including an exhausted generation) must not
    // describe a candidate that did not reach the published field.
    if !remeshed(stop) {
        var failure: RemeshingReport;
        failure.status = stop;
        failure.vertices = d.vertex_count;
        failure.edges = d.edge_count;
        failure.faces = d.face_count;
        failure.positions = p;
        return failure;
    }
    return RemeshingReport(stop,d.vertex_count,d.edge_count,d.face_count,
        j.rounds,j.splits,j.collapses,j.flips,j.max_motion,j.to_original,j.from_original,q,p);
}
