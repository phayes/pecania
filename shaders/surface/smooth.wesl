//! Smooth vertices in one step or compute area-weighted vertex normals.
//! One workgroup per validated mesh. Use disjoint vertex allocations,
//! immutable inputs and distinct outputs. Only read each mesh's live prefix
//! after its matching report succeeds. All position arithmetic, sums, area
//! vectors and their squared lengths must stay finite.
import package::mesh::positions::{
    POSITIONS_READY, NORMALS_READY, VERTEX_REFUSED, VertexStep, Positions, ValuesOut,
    Reports, ReportsOut, Locks, begin_field, vertex_result, finish_positions,
};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::geom::triangle::triangle_area_vector;
import nibe_gpu::math::vector::normalize_or_zero_vec3f;
import package::mesh::layout::{MeshWords, MeshDesc, INVALID, attribute_rows_fit};
import package::mesh::query::{
    vertex_fan_begin, vertex_fan_next, vertex_is_boundary, face_corners,
    VERTEX_FAN_WALKING, VERTEX_FAN_DONE,
};

/// One synchronous update. Only full Taubin pairs may extrapolate,
/// through the bounded relaxation API.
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

/// Keep the checked rule with its preflight result.
public struct SmoothingStep {
    vertices: VertexStep,
    rule: Rule,
}

/// Every lane calls with identical inputs. Supply one output report per
/// mesh and finish even refused steps with that same output binding.
/// A missing output slot leaves both data and reports untouched.
/// A caller may turn a ready step into a refusal. Preserve every other field.
public fn begin_step(mesh: MeshWords, m: u32, source: Positions, reports: Reports,
                     output: ValuesOut, out: ReportsOut, locks: Locks, rule: Rule) -> SmoothingStep {
    var step = begin_field(mesh, m, source, reports, output, out);
    let d = step.desc;
    if !attribute_rows_fit(d.vertex_base, d.vertex_count, arrayLength(locks))
        || !valid_rule(rule) {
        step.status = VERTEX_REFUSED;
    }
    return SmoothingStep(step, rule);
}

public struct VertexValue {
    value: vec4f,
    ok: bool,
}

/// One lane per live vertex. Keep boundary, locked and isolated positions.
/// A short or broken walk never contributes a partial average. Preserve w.
public fn smooth_vertex(mesh: MeshWords, step: SmoothingStep, source: Positions, locks: Locks,
                          v: u32, limit: u32) -> VertexValue {
    let p = (*source)[step.vertices.desc.vertex_base + v];
    if step.rule.factor == 0.0 { return VertexValue(p, true); }
    let motion = smoothing_displacement(mesh, step.vertices.desc, source, locks, step.rule, v, limit);
    if !motion.ok { return VertexValue(); }
    return VertexValue(displaced_position(p, motion, step.rule.factor), true);
}

public struct Motion {
    delta: vec3f,
    endpoint: vec3f,
    ok: bool,
}

/// Gather differences to keep sub-ULP motion at large coordinates
/// observable to the stopping test. Fixed rows have zero displacement.
/// Tangential motion needs a usable current normal, computed in this walk.
public fn smoothing_displacement(mesh: MeshWords, d: MeshDesc, source: Positions, locks: Locks,
                            rule: Rule, v: u32, limit: u32) -> Motion {
    return displacement(mesh,d,source,locks,rule,v,limit,false);
}

/// For remeshing, reject nearly cancelling one-rings. The caller checks
/// each incident face separately with triangle_frame.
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

/// Apply damping before rounding back to an absolute position.
/// Keep the fourth component and all fixed coordinates unchanged.
public fn displaced_position(p: vec4f, motion: Motion, factor: f32) -> vec4f {
    if factor == 0.0 { return p; }
    var q = motion.endpoint;
    if factor != 1.0 { q = p.xyz + factor * motion.delta; }
    return vec4f(select(q, p.xyz, motion.delta == vec3f()), p.w);
}

/// Include incident triangles of pinned and boundary vertices. The last
/// edge of an open fan has no next triangle. Isolated vertices and small
/// or cancelling area sums get zero normals.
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

/// After begin_field, publish a normal field with the source stamp.
public fn finish_normals(step: VertexStep, failed: u32, out: ReportsOut, ctx: WorkgroupContext) {
    var result = vertex_result(step, failed, ctx);
    if result.status == POSITIONS_READY { result.status = NORMALS_READY; }
    if ctx.index == 0u && step.mesh_id < arrayLength(out) {
        (*out)[step.mesh_id] = result;
    }
    storageBarrier();
}

/// Call both collectives in uniform control flow with the unchanged
/// entry-point context. Consume their results in later dispatches.
public fn smooth_mesh(mesh: MeshWords, m: u32, source: Positions, reports: Reports,
                      output: ValuesOut, locks: Locks, rule: Rule, limit: u32,
                      out: ReportsOut, ctx: WorkgroupContext) {
    let step = begin_step(mesh, m, source, reports, output, out, locks, rule);
    apply_step(mesh, step, source, output, locks, limit, out, ctx);
}

/// Run the selected vertex rule after preflight. A caller may additionally
/// refuse the step before calling this collective.
public fn apply_step(mesh: MeshWords, step: SmoothingStep, source: Positions, output: ValuesOut,
                     locks: Locks, limit: u32, out: ReportsOut, ctx: WorkgroupContext) {
    let d = step.vertices.desc;
    var failed = 0u;
    if step.vertices.status == POSITIONS_READY {
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            let row = smooth_vertex(mesh, step, source, locks, v, limit);
            if row.ok {
                (*output)[d.vertex_base + v] = row.value;
            } else {
                failed += 1u;
            }
        }
    }
    finish_positions(step.vertices, failed, out, ctx);
}

public fn vertex_normals(mesh: MeshWords, m: u32, source: Positions, reports: Reports,
                         output: ValuesOut, limit: u32, out: ReportsOut, ctx: WorkgroupContext) {
    let step = begin_field(mesh, m, source, reports, output, out);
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
