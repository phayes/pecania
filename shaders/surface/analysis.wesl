//! Measure face quality and mark boundary and crease vertices for smoothing.
//! Analyze one validated mesh per group. Faces have one writer each,
//! then vertices gather face measurements through the incident edges.
//! Zero flags mean free motion. Any set bit fixes a vertex in relax_frozen.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::geom::triangle::{triangle_normal, triangle_quality_3d};
import package::mesh::layout::{MeshWords, MeshDesc, INVALID, edge_faces, attribute_rows_fit};
import package::mesh::query::{
    face_corners, vertex_fan_begin, vertex_fan_next, VERTEX_FAN_DONE, VERTEX_FAN_WALKING,
};
import package::mesh::positions::{
    Positions, Reports, ReportsOut, Locks, ValuesOut, VertexReport, POSITIONS_READY,
    VERTEX_REFUSED, VERTEX_STALE_FEATURES, positions_ready,
};
import package::mesh::positions::{VertexStep, begin_vertices, vertex_result};
import package::surface::smooth::{Rule, begin_step, apply_step};

public const BOUNDARY = 1u;
public const CREASE = 2u;
public const UNDEFINED_NORMAL = 4u;
public const CALLER_LOCK = 8u;

/// A successful measurement records the exact source position stamp,
/// live face count and the cosine threshold. Failures carry no stamp.
public struct AnalysisReport {
    source: VertexReport,
    faces: u32,
    crease_cos: f32,
}

private alias Measurements = ptr<storage, array<vec4f>, read_write>;
private alias Marks = ptr<storage, array<u32>, read_write>;
private alias AnalysisOut = ptr<storage, array<AnalysisReport>, read_write>;
private alias Analyses = ptr<storage, array<AnalysisReport>, read>;

/// A frozen lock is tied to the topology of the same mesh in the same
/// allocation. Position changes deliberately leave that constraint intact.
public fn frozen_locks_ready(d: MeshDesc, r: AnalysisReport) -> bool {
    return positions_ready(d, r.source) && d.face_count == r.faces;
}

/// Quality, normals and current feature classification additionally need
/// the exact position snapshot. Always compare live reports.
public fn analysis_matches(d: MeshDesc, p: VertexReport, r: AnalysisReport) -> bool {
    return frozen_locks_ready(d, r) && positions_ready(d, p)
        && p.id == r.source.id && p.generation == r.source.generation;
}

public struct AnalysisStep {
    vertices: VertexStep,
    crease_cos: f32,
}

/// Use one group per mesh with one free ordinary scratch word per lane.
/// Supply distinct bindings. Never mutate any returned step fields.
public fn begin_analysis(mesh: MeshWords, m: u32, source: Positions, reports: Reports,
                         locks: Locks, crease_cos: f32, faces: Measurements,
                         marks: Marks, out: AnalysisOut) -> AnalysisStep {
    var step = begin_vertices(mesh, m, source, reports, arrayLength(marks), arrayLength(out));
    let d = step.desc;
    if !attribute_rows_fit(d.face_base, d.face_count, arrayLength(faces))
        || !attribute_rows_fit(d.vertex_base, d.vertex_count, arrayLength(locks))
        || !(crease_cos >= -1.0 && crease_cos <= 1.0) {
        step.status = VERTEX_REFUSED;
    }
    return AnalysisStep(step, crease_cos);
}

/// Every lane calls this collective including on refusal. Each output is
/// (unit normal or zero, quality). Observe Nibe's triangle_quality_3d
/// numeric bounds. All measurements are visible on return.
public fn measure_faces(mesh: MeshWords, step: AnalysisStep, source: Positions,
                        faces: Measurements, ctx: WorkgroupContext) -> u32 {
    let d = step.vertices.desc;
    var failed = 0u;
    if step.vertices.status == POSITIONS_READY {
        for (var f = ctx.index; f < d.face_count; f += WORKGROUP_SIZE) {
            let ids = face_corners(mesh, d, f);
            var row = vec4f();
            if ids.x == INVALID {
                failed += 1u;
            } else {
                let rows = d.vertex_base + ids;
                let a = (*source)[rows.x].xyz;
                let b = (*source)[rows.y].xyz;
                let c = (*source)[rows.z].xyz;
                row = vec4f(triangle_normal(a, b, c), triangle_quality_3d(a, b, c));
            }
            (*faces)[d.face_base + f] = row;
        }
    }
    storageBarrier();
    return failed;
}

public struct VertexFeatures {
    flags: u32,
    min_quality: f32,
    ok: bool,
}

// A rounded unit normal can have dot(n,n) below one. Near either
// endpoint compare squared chord lengths so identical normals always
// agree and opposite normals never exceed 180 degrees. Around a right
// angle the dot product preserves the sign of small departures.
fn sharper_than(a: vec3f, b: vec3f, cosine: f32) -> bool {
    if cosine > 0.5 {
        let delta = a - b;
        return dot(delta, delta) > 2.0 * (1.0 - cosine);
    }
    if cosine < -0.5 {
        let sum = a + b;
        return dot(sum, sum) < 2.0 * (1.0 + cosine);
    }
    return dot(a, b) < cosine;
}

/// One lane per live vertex after measure_faces. The minimum is 1 for
/// isolated vertices. A zero normal has no angle and fixes its vertices.
/// The strict comparison excludes equality at the supplied cosine.
public fn classify_vertex(mesh: MeshWords, step: AnalysisStep, faces: Measurements,
                          locks: Locks, v: u32, limit: u32) -> VertexFeatures {
    let d = step.vertices.desc;
    var flags = select(0u, CALLER_LOCK, (*locks)[d.vertex_base + v] != 0u);
    var worst = 1.0;
    var fan = vertex_fan_begin(mesh, d, v, limit);
    loop {
        fan = vertex_fan_next(mesh, d, fan);
        if fan.state != VERTEX_FAN_WALKING { break; }
        let pair = edge_faces(mesh, d, fan.edge);
        var first = vec3f();
        for (var side = 0u; side < 2u; side++) {
            let f = pair[side];
            if f == INVALID {
                flags |= BOUNDARY;
                continue;
            }
            if f >= d.face_count { return VertexFeatures(); }
            let row = (*faces)[d.face_base + f];
            worst = min(worst, row.w);
            let n = row.xyz;
            if all(n == vec3f()) {
                flags |= UNDEFINED_NORMAL;
            } else if side == 0u {
                first = n;
            } else if any(first != vec3f()) && sharper_than(first, n, step.crease_cos) {
                flags |= CREASE;
            }
        }
    }
    return VertexFeatures(flags, worst, fan.state == VERTEX_FAN_DONE);
}

/// Include this lane's failed face and vertex counts. On failure the
/// entire mesh's measurements and flags become unavailable.
public fn finish_analysis(step: AnalysisStep, failed: u32, out: AnalysisOut,
                          ctx: WorkgroupContext) {
    let result = vertex_result(step.vertices, failed, ctx);
    let m = step.vertices.mesh_id;
    if ctx.index == 0u && m < arrayLength(out) {
        if result.status == POSITIONS_READY {
            (*out)[m] = AnalysisReport(result, step.vertices.desc.face_count, step.crease_cos);
        } else {
            (*out)[m] = AnalysisReport(result, 0u, 0.0);
        }
    }
    storageBarrier();
}

/// Run in uniform control flow with the unchanged entry-point context.
public fn analyze_mesh(mesh: MeshWords, m: u32, source: Positions, reports: Reports,
                       locks: Locks, crease_cos: f32, limit: u32, faces: Measurements,
                       marks: Marks, out: AnalysisOut, ctx: WorkgroupContext) {
    let step = begin_analysis(mesh, m, source, reports, locks, crease_cos, faces, marks, out);
    var failed = measure_faces(mesh, step, source, faces, ctx);
    let d = step.vertices.desc;
    if step.vertices.status == POSITIONS_READY {
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            let row = classify_vertex(mesh, step, faces, locks, v, limit);
            if row.ok {
                (*marks)[d.vertex_base + v] = row.flags;
            } else {
                failed += 1u;
            }
        }
    }
    finish_analysis(step, failed, out, ctx);
}

/// Keep the classification fixed through any number of position steps.
/// Recompute it after topology edits or to adopt a new reference shape.
/// The marks and analysis reports must come from the same pass.
public fn smooth_frozen(mesh: MeshWords, m: u32, source: Positions, reports: Reports,
                        output: ValuesOut, marks: Locks, analysis: Analyses,
                        rule: Rule, limit: u32, out: ReportsOut, ctx: WorkgroupContext) {
    var step = begin_step(mesh, m, source, reports, output, out, marks, rule);
    if step.vertices.status == POSITIONS_READY {
        if m >= arrayLength(analysis) || !frozen_locks_ready(step.vertices.desc, (*analysis)[m]) {
            step.vertices.status = VERTEX_STALE_FEATURES;
        }
    }
    apply_step(mesh, step, source, output, marks, limit, out, ctx);
}
