// Synchronous Jacobi relaxation and area-weighted vertex normals.
// One workgroup per validated mesh. Use disjoint vertex allocations,
// immutable inputs and distinct outputs. Only read each mesh's live prefix
// after its matching report succeeds. All position arithmetic, sums, area
// vectors and their squared lengths must stay finite.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::reduce_sum_u32;
import nibe_gpu::geom::triangle::triangle_area_vector;
import nibe_gpu::math::vector::normalize_or_zero_vec3f;
import super::layout::{MeshWords, MeshDesc, INVALID, attribute_rows_fit, mesh_desc_checked_rows};
import super::query::{
    vertex_fan_begin, vertex_fan_next, vertex_is_boundary, face_corners,
    VERTEX_FAN_WALKING, VERTEX_FAN_DONE,
};

public const POSITIONS_READY = 1u;
public const NORMALS_READY = 2u;
public const VERTEX_REFUSED = 3u;
public const VERTEX_STALE = 4u;
public const VERTEX_INCOMPLETE = 5u;
public const VERTEX_NO_SCRATCH = 6u;
public const VERTEX_EXHAUSTED = 7u;
public const VERTEX_STALE_FEATURES = 8u;

// One slot per mesh per field. A position field owns a unique nonzero
// id. Never reset its generation, even on failure. Normal slots borrow
// the source stamp and are never valid inputs to a position step.
public struct VertexReport {
    status: u32,
    revision: u32,
    vertices: u32,
    id: u32,
    generation: u32,
    failed: u32,
}

public alias Positions = ptr<storage, array<vec4f>, read>;
public alias ValuesOut = ptr<storage, array<vec4f>, read_write>;
public alias Reports = ptr<storage, array<VertexReport>, read>;
public alias ReportsOut = ptr<storage, array<VertexReport>, read_write>;
public alias Locks = ptr<storage, array<u32>, read>;

// Initialize a new position slot once, before any writers run.
// Application IDs use 1..0x7fffffff. Rust reserves the high bit.
public fn position_slot(id: u32) -> VertexReport {
    return VertexReport(0u, 0u, 0u, id, 0u, 0u);
}

public fn positions_ready(d: MeshDesc, p: VertexReport) -> bool {
    return p.status == POSITIONS_READY && p.failed == 0u
        && p.id != 0u && p.generation != 0u
        && p.revision == d.revision && p.vertices == d.vertex_count;
}

// Compare live slots for the same mesh, never cached reports.
public fn normals_match(d: MeshDesc, p: VertexReport, n: VertexReport) -> bool {
    return positions_ready(d, p) && n.status == NORMALS_READY && n.failed == 0u
        && n.id == p.id && n.generation == p.generation
        && n.revision == p.revision && n.vertices == p.vertices;
}

// For collective authors. Publish once after all rows and failures
// are visible to the publishing lane. Only a complete output may use
// POSITIONS_READY. Use mark_written for trusted external uploads.
public fn position_result(old: VertexReport, d: MeshDesc, status: u32, failed: u32) -> VertexReport {
    if old.id == 0u {
        return VertexReport(VERTEX_REFUSED, 0u, 0u, 0u, 0u, 0u);
    }
    if status != POSITIONS_READY {
        return VertexReport(status, 0u, 0u, old.id, old.generation, failed);
    }
    if old.generation == 0xffffffffu {
        return VertexReport(VERTEX_EXHAUSTED, 0u, 0u, old.id, old.generation, 0u);
    }
    return VertexReport(POSITIONS_READY, d.revision, d.vertex_count, old.id, old.generation + 1u, 0u);
}

// Lane zero records the caller's assertion that all live rows have been
// written for this topology. Order the upload before this dispatch.
public fn mark_written(mesh: MeshWords, m: u32, rows: u32, out: ReportsOut) {
    if m >= arrayLength(out) { return; }
    let checked = mesh_desc_checked_rows(mesh, m);
    let d = checked.desc;
    let ok = checked.ok && attribute_rows_fit(d.vertex_base, d.vertex_count, rows);
    (*out)[m] = position_result((*out)[m], d, select(VERTEX_REFUSED, POSITIONS_READY, ok), 0u);
}

// One synchronous update. Only full Taubin pairs may extrapolate,
// through the bounded relaxation API.
public const LAPLACIAN = 1u;
public const TANGENTIAL = 2u;

public struct Rule {
    kind: u32,
    factor: f32,
}

public fn laplacian(factor: f32) -> Rule {
    return Rule(LAPLACIAN, factor);
}

public fn tangential(factor: f32) -> Rule {
    return Rule(TANGENTIAL, factor);
}

public fn valid_rule(rule: Rule) -> bool {
    return (rule.kind == LAPLACIAN || rule.kind == TANGENTIAL)
        && (bitcast<u32>(rule.factor) & 0x7f800000u) != 0x7f800000u
        && rule.factor >= 0.0 && rule.factor <= 1.0;
}

public struct VertexStep {
    mesh_id: u32,
    desc: MeshDesc,
    source: VertexReport,
    status: u32,
    rule: Rule,
}

// Every lane calls with identical inputs. Supply one output report per
// mesh and finish even refused steps with that same output binding.
// A missing output slot leaves both data and reports untouched.
// A caller may turn a ready step into a refusal. Preserve every other field.
public fn begin_step(mesh: MeshWords, m: u32, source: Positions, reports: Reports,
                     output: ValuesOut, out: ReportsOut, locks: Locks, rule: Rule) -> VertexStep {
    var step = begin_normals(mesh, m, source, reports, output, out);
    let d = step.desc;
    step.rule = rule;
    if !attribute_rows_fit(d.vertex_base, d.vertex_count, arrayLength(locks))
        || !valid_rule(rule) {
        step.status = VERTEX_REFUSED;
    }
    return step;
}

// Preflight a normal query. Only process rows if status is POSITIONS_READY.
// All lanes must finish with the same output report array.
public fn begin_normals(mesh: MeshWords, m: u32, source: Positions, reports: Reports,
                        output: ValuesOut, out: ReportsOut) -> VertexStep {
    return begin_vertices(mesh, m, source, reports, arrayLength(output), arrayLength(out));
}

// Common preflight for position-derived fields with one row per vertex.
// Output row and report counts come from the caller's own bindings.
public fn begin_vertices(mesh: MeshWords, m: u32, source: Positions, reports: Reports,
                         rows: u32, slots: u32) -> VertexStep {
    let checked = mesh_desc_checked_rows(mesh, m);
    let d = checked.desc;
    if !checked.ok || m >= arrayLength(reports) || m >= slots
        || !attribute_rows_fit(d.vertex_base, d.vertex_count, arrayLength(source))
        || !attribute_rows_fit(d.vertex_base, d.vertex_count, rows) {
        return VertexStep(m, d, VertexReport(), VERTEX_REFUSED, Rule());
    }
    let p = (*reports)[m];
    return VertexStep(m, d, p, select(VERTEX_STALE, POSITIONS_READY, positions_ready(d, p)), Rule());
}

public struct VertexValue {
    value: vec4f,
    ok: bool,
}

// One lane per live vertex. Keep boundary, locked and isolated positions.
// A short or broken walk never contributes a partial average. Preserve w.
public fn smooth_vertex(mesh: MeshWords, step: VertexStep, source: Positions, locks: Locks,
                          v: u32, limit: u32) -> VertexValue {
    let p = (*source)[step.desc.vertex_base + v];
    if step.rule.factor == 0.0 { return VertexValue(p, true); }
    let motion = smoothing_displacement(mesh, step.desc, source, locks, step.rule, v, limit);
    if !motion.ok { return VertexValue(); }
    return VertexValue(displaced_position(p, motion, step.rule.factor), true);
}

public struct Motion {
    delta: vec3f,
    endpoint: vec3f,
    ok: bool,
}

// Gather differences to keep sub-ULP motion at large coordinates
// observable to the stopping test. Fixed rows have zero displacement.
// Tangential motion needs a usable current normal, computed in this walk.
public fn smoothing_displacement(mesh: MeshWords, d: MeshDesc, source: Positions, locks: Locks,
                            rule: Rule, v: u32, limit: u32) -> Motion {
    return displacement(mesh,d,source,locks,rule,v,limit,false);
}

// For remeshing, reject nearly cancelling one-rings. The caller checks
// each incident face separately with triangle_frame.
public fn stable_tangent(mesh: MeshWords, d: MeshDesc, source: Positions, locks: Locks,
                         v: u32, limit: u32) -> Motion {
    return displacement(mesh,d,source,locks,tangential(1.0),v,limit,true);
}

fn displacement(mesh: MeshWords, d: MeshDesc, source: Positions, locks: Locks,
                rule: Rule, v: u32, limit: u32, check_area: bool) -> Motion {
    if !valid_rule(rule) || v >= d.vertex_count { return Motion(); }
    let i = d.vertex_base + v;
    let p = (*source)[i];
    if (*locks)[i] != 0u || vertex_is_boundary(mesh, d, v) {
        return Motion(vec3f(), p.xyz, true);
    }
    var fan = vertex_fan_begin(mesh, d, v, limit);
    // Sum offsets from a nearby reference. A full Laplacian step
    // must reach the mean even when the center is far from the fan.
    var origin = p.xyz;
    var sum = vec3f();
    var area = vec3f();
    var area_sum = 0.0f;
    loop {
        fan = vertex_fan_next(mesh, d, fan);
        if fan.state != VERTEX_FAN_WALKING { break; }
        let q = (*source)[d.vertex_base + fan.far].xyz;
        if fan.steps == 1u && rule.kind == LAPLACIAN { origin = q; }
        sum += q - origin;
        if rule.kind == TANGENTIAL {
            let face = incident_area(mesh, d, source, fan.face);
            if !face.ok { return Motion(); }
            area += face.value.xyz;
            if check_area {
                let a = abs(face.value.xyz);
                let unit = max(a.x,max(a.y,a.z));
                if unit == 0.0 { return Motion(); }
                area_sum += unit * length(a/unit);
            }
        }
    }
    if fan.state != VERTEX_FAN_DONE { return Motion(); }
    if fan.steps == 0u { return Motion(vec3f(), p.xyz, true); }
    let mean = sum / f32(fan.steps);
    if rule.kind == TANGENTIAL {
        if check_area {
            // Bound the components before squaring, even on high-valence fans.
            if area_sum <= 0.0 { return Motion(); }
            area /= area_sum;
            if dot(area,area) <= 1.0 / 16777216.0 { return Motion(); }
        }
        let n = normalize_or_zero_vec3f(area);
        if all(n == vec3f()) { return Motion(); }
        // The double cross removes the normal component. Near-normal
        // motion can leave small rounding errors in the cross products.
        let tangent = cross(n, cross(mean, n));
        return Motion(tangent, p.xyz + tangent, true);
    }
    return Motion((origin - p.xyz) + mean, origin + mean, true);
}

fn incident_area(mesh: MeshWords, d: MeshDesc, source: Positions, f: u32) -> VertexValue {
    let ids = face_corners(mesh, d, f);
    if ids.x == INVALID { return VertexValue(); }
    let rows = d.vertex_base + ids;
    let a = triangle_area_vector((*source)[rows.x].xyz, (*source)[rows.y].xyz,
        (*source)[rows.z].xyz);
    return VertexValue(vec4f(a, 0.0), true);
}

// Apply damping before rounding back to an absolute position.
// Keep the fourth component and all fixed coordinates unchanged.
public fn displaced_position(p: vec4f, motion: Motion, factor: f32) -> vec4f {
    if factor == 0.0 { return p; }
    var q = motion.endpoint;
    if factor != 1.0 { q = p.xyz + factor * motion.delta; }
    return vec4f(select(q, p.xyz, motion.delta == vec3f()), p.w);
}

// Include incident triangles of pinned and boundary vertices. The last
// edge of an open fan has no next triangle. Isolated vertices and small
// or cancelling area sums get zero normals.
public fn normal_vertex(mesh: MeshWords, d: MeshDesc, source: Positions,
                        v: u32, limit: u32) -> VertexValue {
    var fan = vertex_fan_begin(mesh, d, v, limit);
    var area = vec3f();
    loop {
        fan = vertex_fan_next(mesh, d, fan);
        if fan.state != VERTEX_FAN_WALKING { break; }
        if fan.face == INVALID { continue; }
        let face = incident_area(mesh, d, source, fan.face);
        if !face.ok { return VertexValue(); }
        area += face.value.xyz;
    }
    if fan.state != VERTEX_FAN_DONE { return VertexValue(); }
    return VertexValue(vec4f(normalize_or_zero_vec3f(area), 0.0), true);
}

// Every lane contributes the number of its failed rows. Needs
// WORKGROUP_SIZE free ordinary scratch words and zero-initialized
// workgroup memory. No storage scratch. A previous shortfall also counts.
// All lanes receive the same result. The caller publishes on lane zero
// after this barrier and orders any later reads of that slot.
public fn vertex_result(step: VertexStep, failed: u32, ctx: WorkgroupContext) -> VertexReport {
    let count = reduce_sum_u32(failed, ctx);
    let missing = scratch_max_missing(ctx);
    storageBarrier();
    if step.status != POSITIONS_READY {
        return VertexReport(step.status, 0u, 0u, 0u, 0u, 0u);
    }
    if missing != 0u {
        return VertexReport(VERTEX_NO_SCRATCH, 0u, 0u, 0u, 0u, 0u);
    }
    if count != 0u {
        return VertexReport(VERTEX_INCOMPLETE, 0u, 0u, 0u, 0u, count);
    }
    return step.source;
}

// All lanes must finish, including on refusal. Write a separate report
// array paired permanently with the destination positions.
public fn finish_step(step: VertexStep, failed: u32, out: ReportsOut, ctx: WorkgroupContext) {
    let result = vertex_result(step, failed, ctx);
    let m = step.mesh_id;
    if ctx.index == 0u && m < arrayLength(out) {
        (*out)[m] = position_result((*out)[m], step.desc, result.status, result.failed);
    }
    storageBarrier();
}

// After begin_normals, publish a normal field with the source stamp.
public fn finish_normals(step: VertexStep, failed: u32, out: ReportsOut, ctx: WorkgroupContext) {
    var result = vertex_result(step, failed, ctx);
    if result.status == POSITIONS_READY { result.status = NORMALS_READY; }
    if ctx.index == 0u && step.mesh_id < arrayLength(out) {
        (*out)[step.mesh_id] = result;
    }
    storageBarrier();
}

// Call both collectives in uniform control flow with the unchanged
// entry-point context. Consume their results in later dispatches.
public fn smooth_mesh(mesh: MeshWords, m: u32, source: Positions, reports: Reports,
                      output: ValuesOut, locks: Locks, rule: Rule, limit: u32,
                      out: ReportsOut, ctx: WorkgroupContext) {
    let step = begin_step(mesh, m, source, reports, output, out, locks, rule);
    apply_step(mesh, step, source, output, locks, limit, out, ctx);
}

// Run the selected vertex rule after preflight. A caller may additionally
// refuse the step before calling this collective.
public fn apply_step(mesh: MeshWords, step: VertexStep, source: Positions, output: ValuesOut,
                     locks: Locks, limit: u32, out: ReportsOut, ctx: WorkgroupContext) {
    let d = step.desc;
    var failed = 0u;
    if step.status == POSITIONS_READY {
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            let row = smooth_vertex(mesh, step, source, locks, v, limit);
            if row.ok {
                (*output)[d.vertex_base + v] = row.value;
            } else {
                failed += 1u;
            }
        }
    }
    finish_step(step, failed, out, ctx);
}

public fn vertex_normals(mesh: MeshWords, m: u32, source: Positions, reports: Reports,
                         output: ValuesOut, limit: u32, out: ReportsOut, ctx: WorkgroupContext) {
    let step = begin_normals(mesh, m, source, reports, output, out);
    let d = step.desc;
    var failed = 0u;
    if step.status == POSITIONS_READY {
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            let row = normal_vertex(mesh, d, source, v, limit);
            if row.ok {
                (*output)[d.vertex_base + v] = row.value;
            } else {
                failed += 1u;
            }
        }
    }
    finish_normals(step, failed, out, ctx);
}
