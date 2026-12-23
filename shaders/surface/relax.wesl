//! Smooth vertex positions over several steps with a fixed or adaptive
//! stopping rule. One group per mesh, one dispatch per collective, with no
//! interleaved edits or external writes. Use distinct buffers and keep the
//! same mesh, goal, locks and progress slots throughout. See workgroup_smooth
//! for the position field contract.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::collectives::broadcast::broadcast_u32;
import nibe_gpu::collectives::reduce::reduce_max_f32;
import package::mesh::layout::{MeshWords, MeshDesc, mesh_desc_checked_rows, attribute_rows_fit};
import package::mesh::positions::{
    Positions, ValuesOut, ReportsOut, Locks, VertexReport, POSITIONS_READY, VERTEX_REFUSED,
    VERTEX_STALE, VERTEX_INCOMPLETE, VERTEX_NO_SCRATCH, VERTEX_STALE_FEATURES, position_result,
    positions_ready,
};
import package::mesh::positions::{VertexStep, vertex_result};
import package::surface::smooth::{
    Rule, LAPLACIAN, valid_rule, laplacian, smoothing_displacement, displaced_position,
};

const COUNT = 0u;
const RESIDUAL = 1u;
const TAUBIN = 2u;

public struct Goal {
    rule: Rule,
    mode: u32,
    max_steps: u32,
    tolerance: f32,
}

public fn fixed_steps(rule: Rule, steps: u32) -> Goal {
    return Goal(rule, COUNT, steps, 0.0);
}

public fn until(rule: Rule, tolerance: f32, max_steps: u32) -> Goal {
    return Goal(rule, RESIDUAL, max_steps, tolerance);
}

/// Each pair first contracts by 0.5, then extrapolates by 0.53.
/// An unrepresentable count produces an invalid (odd) step budget.
public fn taubin(pairs: u32) -> Goal {
    let steps = select(2u * pairs, 0xffffffffu, pairs > 0x7fffffffu);
    return Goal(laplacian(0.5), TAUBIN, steps, 0.0);
}

/// Check an application-provided goal before recording a sequence.
/// Both start and advance perform this check even for raw storage.
public fn valid_goal(goal: Goal) -> bool {
    if !valid_rule(goal.rule) { return false; }
    if goal.mode == RESIDUAL {
        return goal.tolerance >= 0.0 && (bitcast<u32>(goal.tolerance) & 0x7f800000u) != 0x7f800000u;
    }
    if goal.tolerance != 0.0 { return false; }
    return goal.mode == COUNT || (goal.mode == TAUBIN && (goal.max_steps & 1u) == 0u
        && goal.rule.kind == LAPLACIAN && goal.rule.factor == 0.5);
}

const PENDING = 0x80000000u;
public const FIXED = 1u;
public const CONVERGED = 2u;
public const BUDGET = 3u;
public const STALLED = 4u;
public const FAILED = 5u;

/// While pending, positions holds the source stamp or a refusal. Only
/// finish_relaxation can publish the destination stamp and stop reason.
public struct RelaxationReport {
    reason: u32,
    steps: u32,
    residual: f32,
    positions: VertexReport,
}
private alias Progress = ptr<storage, array<RelaxationReport>, read_write>;

public fn relaxation_matches(d: MeshDesc, p: VertexReport, r: RelaxationReport) -> bool {
    return r.reason >= FIXED && r.reason <= STALLED && positions_ready(d, p)
        && positions_ready(d, r.positions) && r.positions.id == p.id
        && r.positions.generation == p.generation;
}

/// Pass the result of begin_field with the same source, destination
/// and destination reports. A caller can additionally refuse the step,
/// e.g. for stale frozen locks. Copy the initial snapshot to the even
/// buffer and invalidate the destination until the final dispatch.
public fn start_relaxation(step: VertexStep, source: Positions, even: ValuesOut,
                           out: ReportsOut, goal: Goal, state: Progress, ctx: WorkgroupContext) {
    let m = step.mesh_id;
    let d = step.desc;
    var status = step.status;
    if m >= arrayLength(state) || !valid_goal(goal) {
        status = VERTEX_REFUSED;
    }
    if status == POSITIONS_READY {
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            (*even)[d.vertex_base + v] = (*source)[d.vertex_base + v];
        }
    }
    storageBarrier();
    if ctx.index == 0u {
        if m < arrayLength(out) {
            (*out)[m] = position_result((*out)[m], d, VERTEX_STALE, 0u);
        }
        if m < arrayLength(state) {
            var report = RelaxationReport(PENDING, 0u, 0.0, step.source);
            if status != POSITIONS_READY {
                report.reason |= FAILED;
                report.positions = VertexReport(status, 0u, 0u, 0u, 0u, 0u);
            } else if goal.mode != RESIDUAL && goal.max_steps == 0u {
                report.reason |= FIXED;
            }
            (*state)[m] = report;
        }
    }
}

// The residual describes the current input. Rejecting a trial leaves
// steps and therefore the selected buffer unchanged.
fn decide(r: RelaxationReport, result: VertexReport, goal: Goal,
          residual: f32, motion: f32) -> RelaxationReport {
    if result.status != POSITIONS_READY {
        return RelaxationReport(PENDING | FAILED, r.steps, 0.0, result);
    }
    if goal.mode == RESIDUAL {
        if residual <= goal.tolerance {
            return RelaxationReport(PENDING | CONVERGED, r.steps, residual, result);
        }
        if r.steps >= goal.max_steps {
            return RelaxationReport(PENDING | BUDGET, r.steps, residual, result);
        }
        if motion == 0.0 {
            return RelaxationReport(PENDING | STALLED, r.steps, residual, result);
        }
    }
    let done = goal.mode != RESIDUAL && r.steps + 1u == goal.max_steps;
    return RelaxationReport(select(PENDING, PENDING | FIXED, done), r.steps + 1u, 0.0, result);
}

fn max_component(v: vec3f) -> f32 {
    return max(max(v.x, v.y), v.z);
}

/// Start with even -> odd (parity 0), then odd -> even (parity 1).
/// Encode max_steps rounds and one more for a tolerance check. Finished
/// groups skip the walks and reductions. Needs WORKGROUP_SIZE free
/// ordinary scratch words. As for smooth_mesh all arithmetic must stay
/// finite. The walk limit bounds the cost of each row in each round.
public fn advance_relaxation(mesh: MeshWords, m: u32, current: Positions, trial: ValuesOut,
                             locks: Locks, goal: Goal, limit: u32, parity: u32,
                             state: Progress, ctx: WorkgroupContext) {
    var r = RelaxationReport();
    if m < arrayLength(state) { r = (*state)[m]; }
    if broadcast_u32(r.reason, 0u, ctx) != PENDING { return; }
    let checked = mesh_desc_checked_rows(mesh, m);
    let d = checked.desc;
    var step = VertexStep(m, d, r.positions, POSITIONS_READY);
    if !checked.ok || !positions_ready(d, r.positions)
        || (r.steps & 1u) != parity || !valid_goal(goal)
        || (goal.mode != RESIDUAL && r.steps >= goal.max_steps)
        || !attribute_rows_fit(d.vertex_base, d.vertex_count, arrayLength(current))
        || !attribute_rows_fit(d.vertex_base, d.vertex_count, arrayLength(trial))
        || !attribute_rows_fit(d.vertex_base, d.vertex_count, arrayLength(locks)) {
        step.status = VERTEX_REFUSED;
    }
    var failed = 0u;
    var residual = 0.0;
    var motion = 0.0;
    if step.status == POSITIONS_READY {
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            let i = d.vertex_base + v;
            let p = (*current)[i];
            if goal.mode != RESIDUAL && goal.rule.factor == 0.0 {
                (*trial)[i] = p;
                continue;
            }
            let row = smoothing_displacement(mesh, d, current, locks, goal.rule, v, limit);
            if !row.ok {
                failed += 1u;
                continue;
            }
            // Extrapolate only from the committed odd snapshot.
            let expand = goal.mode == TAUBIN && (r.steps & 1u) != 0u;
            let factor = select(goal.rule.factor, -0.53, expand);
            let q = displaced_position(p, row, factor);
            (*trial)[i] = q;
            if goal.mode == RESIDUAL {
                residual = max(residual, max_component(abs(row.delta)));
                motion = max(motion, max_component(abs(p.xyz - q.xyz)));
            }
        }
    }
    let worst = reduce_max_f32(residual, ctx);
    let moved = reduce_max_f32(motion, ctx);
    let result = vertex_result(step, failed, ctx);
    if ctx.index == 0u {
        (*state)[m] = decide(r, result, goal, worst, moved);
    }
}

/// Gather only committed odd snapshots. Publish exactly once on success.
/// A missing round, an earlier failure or counter exhaustion invalidates
/// the destination for this mesh, including when reusing a prepared pass.
public fn finish_relaxation(mesh: MeshWords, m: u32, odd: Positions, even: ValuesOut,
                            state: Progress, out: ReportsOut, ctx: WorkgroupContext) {
    let checked = mesh_desc_checked_rows(mesh, m);
    let d = checked.desc;
    var r = RelaxationReport();
    if m < arrayLength(state) { r = (*state)[m]; }
    var status = VERTEX_REFUSED;
    if r.reason == (PENDING | FAILED) {
        // Preserve only failures that start and advance can produce.
        switch r.positions.status {
            case VERTEX_STALE, VERTEX_NO_SCRATCH, VERTEX_STALE_FEATURES: {
                status = r.positions.status;
            }
            case VERTEX_INCOMPLETE: {
                if r.positions.failed != 0u { status = VERTEX_INCOMPLETE; }
            }
            default: {}
        }
    } else if r.reason >= (PENDING | FIXED) && r.reason <= (PENDING | STALLED)
        && m < arrayLength(out) && checked.ok && positions_ready(d, r.positions)
        && attribute_rows_fit(d.vertex_base, d.vertex_count, arrayLength(even))
        && attribute_rows_fit(d.vertex_base, d.vertex_count, arrayLength(odd)) {
        status = POSITIONS_READY;
        if (r.steps & 1u) != 0u {
            for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
                (*even)[d.vertex_base + v] = (*odd)[d.vertex_base + v];
            }
        }
    }
    storageBarrier();
    if ctx.index == 0u {
        var old = VertexReport();
        if m < arrayLength(out) { old = (*out)[m]; }
        let failed = select(0u, r.positions.failed, status == VERTEX_INCOMPLETE);
        r.positions = position_result(old, d, status, failed);
        if m < arrayLength(out) { (*out)[m] = r.positions; }
        if r.positions.status == POSITIONS_READY {
            r.reason &= ~PENDING;
        } else {
            r.reason = FAILED;
            r.residual = 0.0;
        }
        if m < arrayLength(state) { (*state)[m] = r; }
    }
}
